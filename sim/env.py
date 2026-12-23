"""Batched locomotion environment on CPU MuJoCo (mujoco.rollout, multi-threaded).

Observation (all available on the real robot):
    gravity direction in the body frame (3, from the IMU filter), gyro (3),
    joint angle - nominal (12) and joint speed (12) from servo feedback,
    previous action (12), velocity command vx, vy, yaw rate (3)                      -> 45 numbers
    with scan=True also 16 ranges from a forward-looking 4 x 4 zone time-of-flight sensor
    (a VL53L7CX-class part: 60 x 60 deg field of view, I2C, no image processing)      -> 61 numbers
Action (12): joint target = nominal pose + ACTION_SCALE * action, sent to the servos at 50 Hz.

Robots start at a tile centre; progress is the largest square-distance max(|dx|, |dy|) from
that centre, which on these square-pyramid tiles means the same climb whatever the heading.
"""
import copy
import sys
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spiderbot_design import KNEE_RANGE, PITCH_RANGE, YAW_RANGE, Design, mjcf  # noqa: E402
from terrain import Terrain  # noqa: E402

DECIMATION = 5            # physics steps (4 ms) per control step -> 50 Hz
ACTION_SCALE = 0.5        # rad
EPISODE_S = 12.0
OBS_DIM, PRIV_DIM, ACT_DIM = 45, 4, 12
EVAL_SPEED = 0.15         # m/s, forward command used by the benchmark (top speed with this servo is ~0.2)
EVAL_S = 20.0             # s allowed per benchmark episode
EVAL_DISTANCE = 1.2       # m from the tile centre counts as "traversed"
TILE_EDGE = 1.4           # m: beyond this a robot is leaving its tile

REW = dict(track=3.0, lin_z=-2.0, ang_xy=-0.05, tilt=-0.5, torque=-0.02,
           action_rate=-0.01, air_time=0.25, alive=0.2, clearance=-1.0, belly=-0.5)
SIGMA_LIN, SIGMA_ANG = 0.008, 0.10
YAW_FILTER = 0.1          # the turn-rate reward uses a ~0.2 s average, so the gait's own wobble is not punished
BACKWARD = (20.0, 2.0)    # penalty per m/s and per rad/s of moving against the command: surging the body forward
                          # and snapping it back matched the commanded speed most of the time without going anywhere
CLEARANCE = 0.045         # m: a foot moving sideways lower than this is penalised (blind robots must step high)
BELLY = 0.03              # m: hip height above the ground below which the chassis is dragging
NOISE = dict(gravity=0.03, gyro=0.1, qpos=0.01, qvel=0.3)
# Multi-zone time-of-flight ranger on a short mast at the front of the top plate, looking forward
# and down. One ray per zone centre; the real zones are ~15 deg wide cones.
SCAN_N = 4                # zones per side (the sensor does 4 x 4 at up to 60 Hz, 8 x 8 at 15 Hz)
SCAN_DIM = SCAN_N * SCAN_N
SCAN_FOV = 60.0           # deg, both ways
SCAN_PITCH = 30.0         # deg below horizontal, centre of the field of view
SCAN_UP = 0.035           # m above the body centre; mounted at the front edge of the top plate
SCAN_MAX = 0.75           # m: anything farther reads as this
SCAN_EVERY = 5            # control steps between readings -> 10 Hz
SCAN_STEP = 0.025         # m, ray-march step
SCAN_NOISE = (0.005, 0.03, 0.02)   # m, fraction of range, probability of a dropped zone (reads max)
SCAN_SCALE = 0.15         # m: the policy sees (range - range on flat ground) / this
# Not a real sensor: a perfect, noise-free map of terrain height under and around the robot. Training with
# it shows the most that any sight could add, to tell "the sensor is too weak" from "the legs cannot do it".
MAP_X, MAP_Y = np.arange(-0.20, 0.351, 0.05), np.arange(-0.15, 0.151, 0.075)
MAP_DIM = len(MAP_X) * len(MAP_Y)


def scan_mode(obs_dim):
    """Which sight a policy with this many inputs was trained with."""
    return {OBS_DIM: None, OBS_DIM + SCAN_DIM: "tof", OBS_DIM + MAP_DIM: "map"}[obs_dim]


def quat_matrix(q):
    """Rotation matrices (n, 3, 3), body -> world, for quaternions q (w, x, y, z)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def quat_rotate_inv(q, v):
    """Rotate world vectors v into the body frame of quaternions q (w, x, y, z)."""
    w, u = q[:, :1], -q[:, 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Env:
    def __init__(self, design: Design, n_envs: int, terrain: Terrain, nthread=16, seed=0,
                 n_variants=16, train=True, scan=False):
        self.d, self.n, self.terrain, self.train = design, n_envs, terrain, train
        self.mode = "tof" if scan is True else (scan or None)       # None, "tof" or "map"
        self.use_scan = self.mode is not None
        self.obs_dim = OBS_DIM + {None: 0, "tof": SCAN_DIM, "map": MAP_DIM}[self.mode]
        gx, gy = np.meshgrid(MAP_X, MAP_Y, indexing="ij")
        self.map_xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
        half = np.radians(SCAN_FOV) / 2
        ang = (np.arange(SCAN_N) + 0.5) / SCAN_N * 2 * half - half        # zone centres
        el, az = np.meshgrid(np.radians(SCAN_PITCH) + ang, ang, indexing="ij")
        self.scan_dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)], axis=-1).reshape(-1, 3)
        self.scan_pos = np.array([design.body_size[0] / 2, 0.0, SCAN_UP])
        self.scan_t = np.arange(SCAN_STEP, SCAN_MAX + 1e-9, SCAN_STEP).astype(np.float32)
        self.scan = np.full((n_envs, MAP_DIM if self.mode == 'map' else SCAN_DIM), SCAN_MAX, np.float32)
        # what each zone reads standing level on flat ground: the policy is given the difference
        self.scan_flat = np.minimum((design.stand_height + SCAN_UP) / np.maximum(-self.scan_dirs[:, 2], 1e-6), SCAN_MAX)
        self.fixed_cmd = None     # benchmark: per-robot command instead of straight ahead
        self.rng = np.random.default_rng(seed)
        base = mujoco.MjModel.from_xml_string(mjcf(design, terrain.spec()))
        terrain.fill(base)
        self.dt = base.opt.timestep * DECIMATION
        self.max_steps = int(round((EPISODE_S if train else EVAL_S) / self.dt))
        self.nq, self.nv = base.nq, base.nv
        s = design.servo
        self.stall, self.rated = s.stall, s.rated
        self.max_step = s.max_speed * self.dt     # firmware slew limit on the target
        # A handful of randomised copies of the model stand in for everything we cannot know
        # before the robot exists: friction, payload and the servo parameters.
        variants, scratch = [], mujoco.MjData(base)
        for _ in range(n_variants):
            m = copy.copy(base)
            r = self.rng.uniform
            m.geom_friction[:, 0] = r(0.5, 1.1)
            k = r(0.9, 1.25)
            m.body_mass[1] *= k
            m.body_inertia[1] *= k
            kp, kv = s.kp * r(0.8, 1.2), s.kv * r(0.85, 1.2)
            m.actuator_gainprm[:ACT_DIM, 0] = kp                      # position actuators
            m.actuator_biasprm[:ACT_DIM, 1] = -kp
            m.actuator_forcerange[:ACT_DIM] = np.array([-1, 1]) * s.pwm_torque * r(0.9, 1.1)
            m.actuator_gainprm[ACT_DIM:, 0] = kv                      # back-EMF (velocity actuators)
            m.actuator_biasprm[ACT_DIM:, 2] = -kv
            m.jnt_actfrcrange[1:] = np.array([-1, 1]) * s.stall * r(0.8, 1.1)
            m.dof_damping[6:] *= r(0.5, 2.0)
            m.dof_armature[6:] *= r(0.7, 1.4)
            m.dof_frictionloss[6:] *= r(0.6, 1.5)
            mujoco.mj_setConst(m, scratch)
            variants.append(m)
        cells = len(terrain.types) * terrain.levels
        if train:   # independent of the terrain assignment
            which = self.rng.permutation(n_envs) % n_variants
        else:       # benchmark: every cell sees every variant equally often
            which = (np.arange(n_envs) // cells) % n_variants
        self.models = [variants[i] for i in which]
        self.pool = rollout.Rollout(nthread=nthread)
        self.datas = [mujoco.MjData(base) for _ in range(nthread)]
        nstate = mujoco.mj_stateSize(base, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.zeros((n_envs, nstate))
        self._state_out = np.zeros((n_envs, DECIMATION, nstate))
        self._sens_out = np.zeros((n_envs, DECIMATION, base.nsensordata))
        self._ctrl = np.zeros((n_envs, DECIMATION, base.nu))          # velocity-actuator controls stay 0

        self.default = np.array(design.default_qpos())
        self.lo = np.array([YAW_RANGE[0], PITCH_RANGE[0], KNEE_RANGE[0]] * 4)
        self.hi = np.array([YAW_RANGE[1], PITCH_RANGE[1], KNEE_RANGE[1]] * 4)
        self.zlim = (terrain.zmin - 0.5, terrain.zmax + 1.0)
        self.kind = np.arange(n_envs) % len(terrain.types)
        if train:
            self.level = self.rng.integers(0, max(terrain.levels // 3, 1), n_envs)
        else:   # benchmark: every (type, level) cell gets the same number of robots
            self.level = (np.arange(n_envs) // len(terrain.types)) % terrain.levels
        z = np.zeros
        self.t = z(n_envs, dtype=int)
        self.cmd = z((n_envs, 3))
        self.turning = z(n_envs, dtype=bool)
        self.last_action = z((n_envs, ACT_DIM))
        self.target = np.tile(self.default, (n_envs, 1))
        self.air = z((n_envs, 4))
        self.wz = z(n_envs)
        self.centre = z((n_envs, 2))
        self.far = z(n_envs)
        self.delay = z(n_envs, dtype=int)
        self.diverged = 0
        self._reset(np.arange(n_envs))
        if train:   # stagger episodes so resets do not arrive in one burst
            self.t = self.rng.integers(0, self.max_steps, n_envs)

    # ------------------------------------------------------------------ helpers
    def _sample_cmd(self, idx):
        k = len(idx)
        if not self.train:
            self.cmd[idx] = (EVAL_SPEED, 0.0, 0.0) if self.fixed_cmd is None else self.fixed_cmd[idx]
            return
        r = self.rng.uniform
        # "walk" episodes go roughly straight ahead (where the sensor looks) and drive the terrain curriculum
        cmd = np.stack([r(0.05, 0.25, k), r(-0.05, 0.05, k), r(-0.15, 0.15, k)], axis=1)
        # the others practise everything else: spin on the spot, sidestep, reverse, any mix, stand
        mode = self.rng.choice(5, k, p=[0.25, 0.15, 0.15, 0.30, 0.15])
        z = np.zeros(k)
        free = np.select([(mode == m)[:, None] for m in range(5)], [
            np.stack([z, z, r(-0.8, 0.8, k)], axis=1),
            np.stack([r(-0.03, 0.03, k), r(-0.12, 0.12, k), r(-0.15, 0.15, k)], axis=1),
            np.stack([r(-0.15, -0.03, k), r(-0.03, 0.03, k), r(-0.15, 0.15, k)], axis=1),
            np.stack([r(-0.10, 0.25, k), r(-0.10, 0.10, k), r(-0.8, 0.8, k)], axis=1),
            np.zeros((k, 3))])
        self.cmd[idx] = np.where(self.turning[idx][:, None], free, cmd)

    def _reset(self, idx):
        k = len(idx)
        if k == 0:
            return
        cx, cy = self.terrain.centre(self.level[idx], self.kind[idx])
        x = cx + self.rng.uniform(-0.1, 0.1, k)
        y = cy + self.rng.uniform(-0.1, 0.1, k)
        yaw = self.rng.uniform(-np.pi, np.pi, k)
        s = self.state[idx]
        s[:] = 0.0
        s[:, 1], s[:, 2] = x, y
        s[:, 3] = self.terrain.height_max(x, y) + self.d.stand_height + 0.02
        s[:, 4], s[:, 7] = np.cos(yaw / 2), np.sin(yaw / 2)
        s[:, 8:8 + ACT_DIM] = np.clip(self.default + self.rng.uniform(-0.1, 0.1, (k, ACT_DIM)), self.lo, self.hi)
        self.state[idx] = s
        self.centre[idx] = np.stack([cx, cy], axis=1)
        self.far[idx] = 0.0
        self.t[idx] = 0
        self.last_action[idx] = 0.0
        self.target[idx] = self.default
        self.air[idx] = 0.0
        self.wz[idx] = 0.0
        self.delay[idx] = self.rng.integers(0, DECIMATION + 1, k) if self.train else 2
        # 40% of training episodes practise manoeuvres; the rest walk fairly straight and are the
        # ones that drive the terrain curriculum
        self.turning[idx] = (self.rng.random(k) < 0.4) if self.train else False
        self._sample_cmd(idx)
        if self.use_scan:
            self._scan(idx)

    def _scan(self, idx):
        """Refresh the range readings of robots idx by marching each zone's centre ray over the height map."""
        if len(idx) == 0:
            return
        qpos = self.state[idx, 1:1 + self.nq]
        rot = quat_matrix(qpos[:, 3:7])
        if self.mode == "map":   # height of the body above each map point, less the standing height
            yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
            c, s_ = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
            x = qpos[:, :1] + c * self.map_xy[:, 0] - s_ * self.map_xy[:, 1]
            y = qpos[:, 1:2] + s_ * self.map_xy[:, 0] + c * self.map_xy[:, 1]
            self.scan[idx] = np.clip((qpos[:, 2:3] - self.terrain.height(x, y) - self.d.stand_height) / 0.1, -3, 3)
            return
        origin = qpos[:, :3] + rot @ self.scan_pos
        dirs = np.einsum("nij,kj->nki", rot, self.scan_dirs)                       # (k, zones, 3), world
        t = self.scan_t
        p = (origin[:, None, None, :] + dirs[:, :, None, :] * t[None, None, :, None]).astype(np.float32)
        gap = p[..., 2] - self.terrain.height(p[..., 0], p[..., 1])                # > 0 above the ground
        below = gap < 0
        hit = below.any(axis=2)
        i = np.clip(below.argmax(axis=2), 1, len(t) - 1)[..., None]
        g0, g1 = np.take_along_axis(gap, i - 1, 2)[..., 0], np.take_along_axis(gap, i, 2)[..., 0]
        frac = np.clip(g0 / np.maximum(g0 - g1, 1e-6), 0.0, 1.0)                   # where between the two samples
        rng_m = np.where(hit, t[i[..., 0] - 1] + frac * SCAN_STEP, SCAN_MAX)
        if self.train:
            a, b, drop = SCAN_NOISE
            rng_m = rng_m + (a + b * rng_m) * self.rng.standard_normal(rng_m.shape)
            rng_m = np.where(self.rng.random(rng_m.shape) < drop, SCAN_MAX, rng_m)
        self.scan[idx] = np.clip(rng_m, 0.0, SCAN_MAX)

    def _split(self):
        qpos = self.state[:, 1:1 + self.nq]
        qvel = self.state[:, 1 + self.nq:1 + self.nq + self.nv]
        return qpos, qvel

    def observe(self):
        qpos, qvel = self._split()
        grav = quat_rotate_inv(qpos[:, 3:7], np.array([[0.0, 0.0, -1.0]]))
        gyro, jp, jv = qvel[:, 3:6], qpos[:, 7:] - self.default, qvel[:, 6:]
        if self.train:
            n = self.rng.standard_normal
            grav = grav + NOISE["gravity"] * n(grav.shape)
            gyro = gyro + NOISE["gyro"] * n(gyro.shape)
            jp = jp + NOISE["qpos"] * n(jp.shape)
            jv = jv + NOISE["qvel"] * n(jv.shape)
        obs = np.concatenate([grav, gyro, jp, jv, self.last_action, self.cmd]
                             + ([self.scan if self.mode == 'map' else (self.scan - self.scan_flat) / SCAN_SCALE] if self.use_scan else []), axis=1)
        v_body = quat_rotate_inv(qpos[:, 3:7], qvel[:, :3])
        height = qpos[:, 2] - self.terrain.height(qpos[:, 0], qpos[:, 1])
        priv = np.concatenate([v_body, height[:, None]], axis=1)   # critic only
        return obs.astype(np.float32), priv.astype(np.float32)

    # --------------------------------------------------------------------- step
    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        new_target = np.clip(self.default + ACTION_SCALE * action, self.lo, self.hi)
        new_target = self.target + np.clip(new_target - self.target, -self.max_step, self.max_step)
        # bus latency: the previous target stays active for the first `delay` physics steps
        late = np.arange(DECIMATION)[None, :, None] < self.delay[:, None, None]
        self._ctrl[:, :, :ACT_DIM] = np.where(late, self.target[:, None, :], new_target[:, None, :])
        xy_before = self.state[:, 1:3].copy()
        self.pool.rollout(self.models, self.datas, self.state, self._ctrl,
                          state=self._state_out, sensordata=self._sens_out)
        self.state = self._state_out[:, -1].copy()
        self.target = new_target
        self.t += 1

        qpos, qvel = self._split()
        # MuJoCo silently resets a diverged simulation, so also catch teleports
        bad = (~np.isfinite(self.state).all(axis=1) | (np.abs(qpos[:, :2] - xy_before).max(axis=1) > 0.2)
               | (qpos[:, 2] < self.zlim[0]) | (qpos[:, 2] > self.zlim[1]))
        self.diverged += int(bad.sum())
        touch = self._sens_out[:, :, :4].max(axis=1) > 0.01
        torque = self._sens_out[:, :, 4:16]                       # motor torque, (n, substeps, 12)
        feet = self._sens_out[:, -2:, 16:28].reshape(self.n, 2, 4, 3)
        foot_speed = np.linalg.norm(feet[:, 1, :, :2] - feet[:, 0, :, :2], axis=2) / (self.dt / DECIMATION)
        foot_h = feet[:, 1, :, 2] - self.d.foot_r - self.terrain.height(feet[:, 1, :, 0], feet[:, 1, :, 1])
        low = np.clip(1.0 - foot_h / CLEARANCE, 0.0, 1.0) ** 2 * foot_speed
        grav = quat_rotate_inv(qpos[:, 3:7], np.array([[0.0, 0.0, -1.0]]))
        v_body = quat_rotate_inv(qpos[:, 3:7], qvel[:, :3])
        height = qpos[:, 2] - self.terrain.height(qpos[:, 0], qpos[:, 1])
        moving = (np.linalg.norm(self.cmd[:, :2], axis=1) > 0.05) | (np.abs(self.cmd[:, 2]) > 0.2)

        landed = touch & (self.air > 0)                           # reward a swing once, when it ends
        air_rew = (np.clip(self.air - 0.1, -0.1, 0.2) * landed).sum(axis=1) * moving   # per landing, at most +0.05
        self.air = np.where(touch, 0.0, self.air + self.dt)
        # penalise the share of each servo's capacity in use (scaled so the STS3215 weight is unchanged)
        self.wz += YAW_FILTER * (qvel[:, 5] - self.wz)
        speed = np.linalg.norm(self.cmd[:, :2], axis=1)
        along = (v_body[:, :2] * self.cmd[:, :2]).sum(axis=1) / np.maximum(speed, 1e-6)
        against = (BACKWARD[0] * np.maximum(-along, 0.0) * (speed > 0.03)
                   + BACKWARD[1] * np.maximum(-qvel[:, 5] * np.sign(self.cmd[:, 2]), 0.0) * (np.abs(self.cmd[:, 2]) > 0.2))
        tq2 = ((torque * (2.942 / self.d.servo.stall)) ** 2).mean(axis=1).sum(axis=1)
        r = REW
        # one tracking term, the product of the linear and the turning match: standing still only
        # pays when standing is what was asked (as a sum, "never move" was a comfortable optimum)
        rew = (r["track"] * np.exp(-((self.cmd[:, :2] - v_body[:, :2]) ** 2).sum(axis=1) / SIGMA_LIN
                                   - (self.cmd[:, 2] - self.wz) ** 2 / SIGMA_ANG)
               - against
               + r["lin_z"] * v_body[:, 2] ** 2
               + r["ang_xy"] * (qvel[:, 3:5] ** 2).sum(axis=1)
               + r["tilt"] * (grav[:, :2] ** 2).sum(axis=1)
               + r["torque"] * tq2
               + r["action_rate"] * ((action - self.last_action) ** 2).sum(axis=1)
               + r["air_time"] * air_rew / self.dt
               + r["clearance"] * low.sum(axis=1)
               + r["belly"] * (height < BELLY)
               + r["alive"]) * self.dt
        self.last_action = action

        dist = np.where(bad, 0.0, np.abs(qpos[:, :2] - self.centre).max(axis=1))
        self.far = np.maximum(self.far, dist)
        fallen = (grav[:, 2] > -0.4) | bad
        leaving = (dist > TILE_EDGE) if self.train else np.zeros(self.n, bool)
        timeout = ((self.t >= self.max_steps) | leaving) & ~fallen
        done = fallen | timeout
        rew = np.where(bad, 0.0, rew)
        info = dict(dist=dist, far=self.far.copy(), fallen=fallen, torque=torque, qvel=qvel[:, 6:].copy(),
                    level=self.level.copy(), belly=height < BELLY)

        if self.train:
            half = (self.t == self.max_steps // 2) & ~done & self.turning
            self._sample_cmd(np.flatnonzero(half))
            idx = np.flatnonzero(done & ~self.turning)
            if len(idx):   # curriculum: got well away from the start -> harder tile, barely moved -> easier
                goal = np.minimum(0.5 * np.linalg.norm(self.cmd[idx, :2], axis=1) * EPISODE_S, 1.0)
                up = self.far[idx] > goal
                down = (self.far[idx] < 0.5 * goal) & ~up
                lvl = self.level[idx] + up.astype(int) - down.astype(int)
                top = lvl >= self.terrain.levels
                lvl[top] = self.rng.integers(0, self.terrain.levels, top.sum())
                self.level[idx] = np.clip(lvl, 0, self.terrain.levels - 1)
        self._reset(np.flatnonzero(done))
        if self.use_scan:   # each robot reads its sensor every SCAN_EVERY steps, staggered across robots
            every = 1 if self.mode == 'map' else SCAN_EVERY
            self._scan(np.flatnonzero(((self.t + np.arange(self.n)) % every == 0) & ~done))
        obs, priv = self.observe()
        return obs, priv, rew.astype(np.float32), done, timeout, info
