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
from terrain import PLATFORM, Terrain  # noqa: E402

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

# ---- lab/sight: configurable sensing. Every option has a default that reproduces the original modes.
SENSE = dict(
    mode=None,                      # None | "tof" | "map" | "mem"
    hist=1,                         # sensor frames stacked into the observation (newest first)
    lag=0,                          # the policy sees sensor frames this many readings late (latency)
    phist=0, phist_stride=2,        # past proprioceptive frames (gravity, gyro, joints, speeds, action: 42 each)
                                    # appended, at lags phist_stride, 2 * phist_stride, ... control steps
    # perfect map (upper bound) and its ablations
    map_x0=-0.20, map_x1=0.35, map_dx=0.05, map_y=0.15, map_ny=5,
    map_noise=0.0,                  # m, independent per point and reading
    map_bias=0.0,                   # m, one offset per reading shared by all points (body-height error)
    map_every=1,                    # control steps between readings
    map_rel=0,                      # 1: heights relative to the terrain under the body (no body-height info)
    # time-of-flight sensor(s)
    tof_n=SCAN_N, tof_fov=SCAN_FOV, tof_pitch=SCAN_PITCH, tof_x=-1.0, tof_z=SCAN_UP, tof_max=SCAN_MAX,
    tof_every=SCAN_EVERY, tof_noise=1, tof_sub=1,   # tof_x < 0: front edge of the body; tof_sub: rays/side per zone, min
    tof_drop="max",                 # a lost zone (2 % of readings): "max" reads max range (original), "hold" keeps the last
    tof_out="range",                # "range": (r - r_flat) / SCAN_SCALE ; "hz": hit point x, y, z (gravity frame) + hit flag
    tof2_n=0, tof2_fov=SCAN_FOV, tof2_pitch=90.0, tof2_x=0.0, tof2_z=-0.02,  # optional second sensor (tof2_n=0: none)
    # egocentric height memory built from the ToF hits and odometry (mode="mem")
    mem_cell=0.02, mem_size=96, mem_age=4.0, mem_splat=2,   # mem_splat: each hit also fills cells this many away  # raster cell (m), cells per side (ring buffer), forget after s
    odo_scale=0.1, odo_walk=0.03, odo_yaw=0.02, odo_z=0.02,   # odometry error: per-episode scale (frac),
                                    # xy random walk (m per sqrt(m) travelled), yaw drift (rad/s bias std),
                                    # z random walk (m per sqrt(m) travelled)
)


def sense_cfg(scan=False, sense=None):
    cfg = dict(SENSE)
    cfg["mode"] = "tof" if scan is True else (scan or None)
    if sense:
        for k, v in sense.items():
            if k not in cfg:
                raise KeyError(k)
            d = cfg[k]
            if isinstance(v, str) and isinstance(d, (int, float)) and not isinstance(d, bool):
                v = float(v) if isinstance(d, float) else int(float(v))
            cfg[k] = v
    if cfg["mode"] in ("none", "None", ""):
        cfg["mode"] = None
    return cfg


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
                 n_variants=16, train=True, scan=False, sense=None):
        self.d, self.n, self.terrain, self.train = design, n_envs, terrain, train
        self.rng = np.random.default_rng(seed)
        self.cfg = cfg = sense_cfg(scan, sense)
        self.mode = cfg["mode"]
        self.use_scan = self.mode is not None
        self._setup_sense(design, n_envs)
        self.fixed_cmd = None     # benchmark: per-robot command instead of straight ahead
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

    # ------------------------------------------------------------------ sensing (lab/sight)
    def _setup_sense(self, design, n):
        cfg = self.cfg
        xs = np.arange(cfg["map_x0"], cfg["map_x1"] + 1e-9, cfg["map_dx"]) if cfg["map_dx"] > 0 else np.array([cfg["map_x0"]])
        ys = np.linspace(-cfg["map_y"], cfg["map_y"], cfg["map_ny"]) if cfg["map_ny"] > 1 else np.zeros(1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self.map_xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self.sensors = []
        for p in ("tof", "tof2"):
            if cfg[f"{p}_n"] <= 0 or self.mode not in ("tof", "mem"):
                continue
            nz, sub = cfg[f"{p}_n"], cfg["tof_sub"]
            half = np.radians(cfg[f"{p}_fov"]) / 2
            ang = (np.arange(nz) + 0.5) / nz * 2 * half - half                       # zone centres
            w = 2 * half / nz
            off = ((np.arange(sub) + 0.5) / sub - 0.5) * w if sub > 1 else np.zeros(1)
            el = np.radians(cfg[f"{p}_pitch"]) + ang[:, None, None, None] + off[None, None, :, None]
            az = ang[None, :, None, None] + off[None, None, None, :]
            el, az = np.broadcast_arrays(el, az)
            dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)], axis=-1).reshape(nz * nz, sub * sub, 3)
            elc, azc = np.meshgrid(np.radians(cfg[f"{p}_pitch"]) + ang, ang, indexing="ij")
            cdir = np.stack([np.cos(elc) * np.cos(azc), np.cos(elc) * np.sin(azc), -np.sin(elc)], axis=-1).reshape(-1, 3)
            x = design.body_size[0] / 2 if (p == "tof" and cfg["tof_x"] < 0) else cfg[f"{p}_x"]
            pos = np.array([x, 0.0, cfg[f"{p}_z"]])
            rmax = cfg["tof_max"]
            # what each zone reads standing level on flat ground (centre ray, as the original model)
            down = np.maximum(-cdir[:, 2], 1e-6)
            flat = np.minimum((design.stand_height + pos[2]) / down, rmax)
            self.sensors.append(dict(dirs=dirs, cdir=cdir, pos=pos, flat=flat, zones=nz * nz,
                                     last=np.tile(flat, (n, 1)).astype(np.float32)))
        self.scan_t = np.arange(SCAN_STEP, cfg["tof_max"] + 1e-9, SCAN_STEP).astype(np.float32)
        zones = sum(s["zones"] for s in self.sensors)
        if self.mode == "map":
            frame = len(self.map_xy)
        elif self.mode == "tof":
            frame = zones * (1 if cfg["tof_out"] == "range" else 4)
        elif self.mode == "mem":
            frame = 2 * len(self.map_xy)
        else:
            frame = 0
        self.frame_dim = frame
        self.every = cfg["map_every"] if self.mode == "map" else cfg["tof_every"]
        self.hist = np.zeros((n, cfg["hist"] + cfg["lag"], frame), np.float32)
        self.fixed_from = OBS_DIM + 42 * cfg["phist"]      # inputs from here on are pre-scaled (not normalised)
        self.obs_dim = self.fixed_from + (frame * cfg["hist"] if self.mode else 0)
        self.pbuf = np.zeros((n, max(cfg["phist"] * cfg["phist_stride"], 1), 42), np.float32)
        self.pfresh = np.ones(n, bool)                  # history not started yet (episode start)
        if self.mode == "mem":
            M = cfg["mem_size"]
            self.mem_h = np.zeros((n, M, M), np.float32)
            self.mem_t = np.full((n, M, M), -10 ** 6, np.int32)
            self.odo = np.zeros((n, 4))            # x, y, yaw, z in the odometry frame
            self.odo_err = np.zeros((n, 2))        # scale error, yaw-rate bias
            self.prev_pose = np.zeros((n, 4))      # true x, y, yaw, z at the previous step
            r = cfg["mem_splat"]
            o = np.array([(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1)])
            self.mem_off = o[np.argsort((o ** 2).sum(1), kind="stable")]   # neighbours, nearest first

    @staticmethod
    def _pose(qpos):
        rot = quat_matrix(qpos[:, 3:7])
        return np.stack([qpos[:, 0], qpos[:, 1], np.arctan2(rot[:, 1, 0], rot[:, 0, 0]), qpos[:, 2]], axis=1), rot

    def _tof(self, qpos, rot, s, idx=None):
        """Range per zone (k, zones): closest of the zone's sub-rays, marched over the height map."""
        origin = qpos[:, :3] + rot @ s["pos"]
        nz, ns, _ = s["dirs"].shape
        dirs = np.einsum("nij,kj->nki", rot, s["dirs"].reshape(-1, 3))           # (k, zones*sub, 3), world
        t = self.scan_t
        p = (origin[:, None, None, :] + dirs[:, :, None, :] * t[None, None, :, None]).astype(np.float32)
        gap = p[..., 2] - self.terrain.height(p[..., 0], p[..., 1])               # > 0 above the ground
        below = gap < 0
        hit = below.any(axis=2)
        i = np.clip(below.argmax(axis=2), 1, len(t) - 1)[..., None]
        g0, g1 = np.take_along_axis(gap, i - 1, 2)[..., 0], np.take_along_axis(gap, i, 2)[..., 0]
        frac = np.clip(g0 / np.maximum(g0 - g1, 1e-6), 0.0, 1.0)
        rmax = self.cfg["tof_max"]
        rng_m = np.where(hit, t[i[..., 0] - 1] + frac * SCAN_STEP, rmax)
        rng_m = rng_m.reshape(len(qpos), nz, ns).min(axis=2)
        if self.train and self.cfg["tof_noise"]:
            a, b, drop = SCAN_NOISE
            rng_m = rng_m + (a + b * rng_m) * self.rng.standard_normal(rng_m.shape)
            lost = self.rng.random(rng_m.shape) < drop
            if self.cfg["tof_drop"] == "hold" and idx is not None:     # firmware keeps the zone's last valid range
                rng_m = np.where(lost, s["last"][idx], rng_m)
            else:                                                     # original model: a lost zone reads max range
                rng_m = np.where(lost, rmax, rng_m)
        rng_m = np.clip(rng_m, 0.0, rmax)
        if idx is not None:
            s["last"][idx] = rng_m
        return rng_m

    def _tof_points(self, qpos, rot, idx):
        """All zones of all sensors as points in the gravity-aligned body-yaw frame, relative to the body
        centre, using the IMU attitude (with its error): (k, zones, 3) and a hit flag (k, zones)."""
        yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
        c, s_ = np.cos(yaw), np.sin(yaw)
        ryaw_t = np.zeros_like(rot)
        ryaw_t[:, 0, 0], ryaw_t[:, 0, 1], ryaw_t[:, 1, 0], ryaw_t[:, 1, 1], ryaw_t[:, 2, 2] = c, s_, -s_, c, 1
        tilt = ryaw_t @ rot                          # roll/pitch only
        if self.train:                               # attitude-estimate error, ~1 deg
            e = 0.02 * self.rng.standard_normal((len(idx), 2))
            ex = np.zeros_like(rot)
            ex[:, 0, 0] = ex[:, 1, 1] = ex[:, 2, 2] = 1
            ex[:, 0, 2], ex[:, 2, 0], ex[:, 1, 2], ex[:, 2, 1] = e[:, 0], -e[:, 0], -e[:, 1], e[:, 1]
            tilt = ex @ tilt
        pts, hits = [], []
        for s in self.sensors:
            r = self._tof(qpos, rot, s, idx)
            local = s["pos"][None, None, :] + s["cdir"][None] * r[..., None]          # body frame
            pts.append(np.einsum("nij,nkj->nki", tilt, local))
            hits.append(r < self.cfg["tof_max"] - 1e-6)
        return np.concatenate(pts, 1), np.concatenate(hits, 1)

    def _frame(self, idx):
        """A new sensor reading for robots idx, scaled for the policy."""
        cfg = self.cfg
        qpos = self.state[idx, 1:1 + self.nq]
        pose, rot = self._pose(qpos)
        if self.mode == "map":   # height of the body above each map point, less the standing height
            c, s_ = np.cos(pose[:, 2])[:, None], np.sin(pose[:, 2])[:, None]
            x = qpos[:, :1] + c * self.map_xy[:, 0] - s_ * self.map_xy[:, 1]
            y = qpos[:, 1:2] + s_ * self.map_xy[:, 0] + c * self.map_xy[:, 1]
            h = self.terrain.height(x, y)
            ref = self.terrain.height(qpos[:, 0], qpos[:, 1])[:, None] + self.d.stand_height if cfg["map_rel"] else qpos[:, 2:3]
            v = ref - h - self.d.stand_height
            if self.train and cfg["map_noise"] > 0:
                v = v + cfg["map_noise"] * self.rng.standard_normal(v.shape)
            if self.train and cfg["map_bias"] > 0:
                v = v + cfg["map_bias"] * self.rng.standard_normal((len(idx), 1))
            return np.clip(v / 0.1, -3, 3)
        if self.mode == "tof" and cfg["tof_out"] == "range":
            return np.concatenate([(self._tof(qpos, rot, s, idx) - s["flat"]) / SCAN_SCALE for s in self.sensors], 1)
        pts, hit = self._tof_points(qpos, rot, idx)
        if self.mode == "tof":   # "hz"
            z = (pts[..., 2] + self.d.stand_height) / 0.1
            return np.concatenate([pts[..., 0] / 0.3, pts[..., 1] / 0.3, np.clip(z, -3, 3), hit], 1)
        self._mem_write(idx, pts, hit)
        return None

    def _odo_reset(self, idx):
        qpos = self.state[idx, 1:1 + self.nq]
        self.prev_pose[idx] = self._pose(qpos)[0]
        self.odo[idx] = 0.0
        cfg = self.cfg
        self.odo_err[idx, 0] = cfg["odo_scale"] * self.rng.standard_normal(len(idx))   # also in the benchmark
        self.odo_err[idx, 1] = cfg["odo_yaw"] * self.rng.standard_normal(len(idx))
        self.mem_t[idx] = -10 ** 6

    def _odo_step(self):
        """Dead reckoning: the true body motion with a per-episode scale error, a random walk and a yaw-rate bias."""
        cfg = self.cfg
        pose = self._pose(self.state[:, 1:1 + self.nq])[0]
        d = pose - self.prev_pose
        d[:, 2] = (d[:, 2] + np.pi) % (2 * np.pi) - np.pi
        c, s_ = np.cos(self.prev_pose[:, 2]), np.sin(self.prev_pose[:, 2])
        bx, by = c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1]            # body-yaw frame
        dist = np.hypot(bx, by)
        n = self.rng.standard_normal
        k = 1 + self.odo_err[:, 0]
        bx = bx * k + cfg["odo_walk"] * np.sqrt(dist) * n(self.n)
        by = by * k + cfg["odo_walk"] * np.sqrt(dist) * n(self.n)
        self.odo[:, 2] += d[:, 2] + self.odo_err[:, 1] * self.dt
        c, s_ = np.cos(self.odo[:, 2]), np.sin(self.odo[:, 2])
        self.odo[:, 0] += c * bx - s_ * by
        self.odo[:, 1] += s_ * bx + c * by
        self.odo[:, 3] += d[:, 3] + cfg["odo_z"] * np.sqrt(dist) * n(self.n)
        self.prev_pose = pose

    def _mem_write(self, idx, pts, hit):
        cfg, M, cell = self.cfg, self.cfg["mem_size"], self.cfg["mem_cell"]
        o = self.odo[idx]
        c, s_ = np.cos(o[:, 2])[:, None], np.sin(o[:, 2])[:, None]
        wx = o[:, :1] + c * pts[..., 0] - s_ * pts[..., 1]
        wy = o[:, 1:2] + s_ * pts[..., 0] + c * pts[..., 1]
        wz = o[:, 3:4] + pts[..., 2]
        ix, iy = np.floor(wx / cell).astype(int), np.floor(wy / cell).astype(int)
        h = hit.astype(bool)
        e, ix, iy, wz = np.broadcast_to(idx[:, None], ix.shape)[h], ix[h], iy[h], wz[h]
        tt = self.t[e]
        flat_h, flat_t = self.mem_h.reshape(-1), self.mem_t.reshape(-1)
        for dx, dy in self.mem_off[::-1]:          # splat each hit over its neighbourhood, nearest cell written last
            k = e * M * M + ((ix + dx) % M) * M + (iy + dy) % M
            flat_h[k] = wz
            flat_t[k] = tt

    def _mem_read(self):
        """The memory sampled at the map grid around the body: (body height above the stored terrain - stand height)
        / 0.1 and a known flag; unknown points read 0. Hits were splatted over +-mem_splat cells when written."""
        cfg, M, cell = self.cfg, self.cfg["mem_size"], self.cfg["mem_cell"]
        o = self.odo
        c, s_ = np.cos(o[:, 2])[:, None], np.sin(o[:, 2])[:, None]
        wx = o[:, :1] + c * self.map_xy[:, 0] - s_ * self.map_xy[:, 1]
        wy = o[:, 1:2] + s_ * self.map_xy[:, 0] + c * self.map_xy[:, 1]
        ix, iy = np.floor(wx / cell).astype(int) % M, np.floor(wy / cell).astype(int) % M
        k = np.arange(self.n)[:, None] * M * M + ix * M + iy
        val = self.mem_h.reshape(-1)[k]
        known = self.t[:, None] - self.mem_t.reshape(-1)[k] <= int(cfg["mem_age"] / self.dt)
        v = np.where(known, np.clip((o[:, 3:4] - val - self.d.stand_height) / 0.1, -3, 3), 0.0)
        return np.concatenate([v, known], 1).astype(np.float32)

    def _scan(self, idx):
        """New sensor frame for robots idx, pushed into their history."""
        if len(idx) == 0:
            return
        f = self._frame(idx)
        if f is None:
            return
        self.hist[idx, 1:] = self.hist[idx, :-1]
        self.hist[idx, 0] = f

    def _sense_reset(self, idx):
        if self.mode == "mem":
            self._odo_reset(idx)
        self.hist[idx] = 0.0
        self._scan(idx)
        if self.mode != "mem":
            self.hist[idx] = self.hist[idx, :1]        # fill the history with the first frame

    def _sense_obs(self):
        if self.mode == "mem":
            return self._mem_read()
        return self.hist[:, self.cfg["lag"]:].reshape(self.n, -1)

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
        s[:, 3] = self.terrain.height_max(x, y, 0.25 if self.train else 0.15) + self.d.stand_height + 0.02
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
        if hasattr(self, "pfresh"):
            self.pfresh[idx] = True
        if self.use_scan:
            self._sense_reset(idx)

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
        cur = np.concatenate([grav, gyro, jp, jv, self.last_action], axis=1).astype(np.float32)
        past = []
        k = self.cfg["phist"]
        if k:
            st = self.cfg["phist_stride"]
            self.pbuf[self.pfresh] = cur[self.pfresh][:, None]
            self.pfresh[:] = False
            past = [self.pbuf[:, st * j - 1].copy() for j in range(1, k + 1)]     # pbuf[:, 0] = previous step
            self.pbuf[:, 1:] = self.pbuf[:, :-1]
            self.pbuf[:, 0] = cur
        obs = np.concatenate([cur, self.cmd] + past
                             + ([self._sense_obs()] if self.use_scan else []), axis=1)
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
        tq2 = ((torque * (2.942 / self.d.servo.stall)) ** 2).mean(axis=1).sum(axis=1)
        r = REW
        # one tracking term, the product of the linear and the turning match: standing still only
        # pays when standing is what was asked (as a sum, "never move" was a comfortable optimum)
        rew = (r["track"] * np.exp(-((self.cmd[:, :2] - v_body[:, :2]) ** 2).sum(axis=1) / SIGMA_LIN
                                   - (self.cmd[:, 2] - self.wz) ** 2 / SIGMA_ANG)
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
                # only distance covered beyond the flat start platform counts, so a robot that
                # cannot leave it is moved down instead of staying parked on a level it cannot do
                far, goal = self.far[idx] - PLATFORM, np.minimum(goal, 0.8)
                up = far > goal
                down = (far < 0.5 * goal) & ~up
                lvl = self.level[idx] + up.astype(int) - down.astype(int)
                top = lvl >= self.terrain.levels
                lvl[top] = self.rng.integers(0, self.terrain.levels, top.sum())
                self.level[idx] = np.clip(lvl, 0, self.terrain.levels - 1)
        if self.mode == "mem":
            self._odo_step()              # before the resets, which restart the odometry of their robots
        self._reset(np.flatnonzero(done))
        if self.use_scan:   # each robot reads its sensor every `every` steps, staggered across robots
            self._scan(np.flatnonzero(((self.t + np.arange(self.n)) % self.every == 0) & ~done))
        obs, priv = self.observe()
        return obs, priv, rew.astype(np.float32), done, timeout, info
