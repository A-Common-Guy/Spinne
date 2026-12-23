#!/usr/bin/env python3
"""Train a blind walking policy for one design (PPO, CPU) and benchmark it on the terrain grid.

    ../.venv/bin/python train.py --name baseline --steps 60e6
    ../.venv/bin/python train.py --name long_tibia --steps 60e6 --set tibia=0.13 stand_knee_deg=105

Writes runs/<name>/policy.pt, train.csv and eval.json.
"""
import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from env import ACT_DIM, EVAL_DISTANCE, OBS_DIM, PRIV_DIM, Env, scan_mode, sense_cfg
from spiderbot_design import DEG, G, JOINTS, SERVOS, Design
from symmetry import act_map, obs_map
from terrain import Terrain, describe

RUNS = Path(__file__).resolve().parent / "runs"
HEAT = 3.5   # W per (N*m)^2 of motor torque: winding resistance 4.06 ohm / (torque constant 1.08 N*m/A)^2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # network on the GPU if there is one; physics is always CPU
N_ENVS, HORIZON = 4096, 24
GAMMA, LAM, CLIP, ENT, EPOCHS, MINIBATCHES, KL_TARGET = 0.99, 0.95, 0.2, 0.003, 5, 4, 0.01
MIN_STD = 0.15   # keep some exploration: the first recipe collapsed to 0.07 and stopped improving on steps


def sense_of(net):
    """The sensing configuration a policy was trained with."""
    return getattr(net, "sense", None) or sense_cfg(scan_mode(net.obs_dim))


def make_design(overrides: dict) -> Design:
    kw = {}
    for k, v in overrides.items():
        if k == "servo":
            kw[k] = SERVOS[v]
        elif k == "layout":
            kw[k] = v
        elif k.endswith("_deg"):
            kw[k[:-4]] = float(v) * DEG
        else:
            kw[k] = float(v)
    return Design().replace(**kw)


class Normalizer:
    """Running mean/variance. Entries listed in `fixed` (the range sensor, already scaled in the
    environment) are passed through unchanged: on flat ground they barely vary, and dividing by
    that tiny spread would turn sensor noise into the largest inputs the policy sees."""

    def __init__(self, dim, fixed=slice(0, 0)):
        self.mean, self.var, self.count = np.zeros(dim, np.float32), np.ones(dim, np.float32), 1e-4
        self.fixed = fixed

    def update(self, x):
        b_mean, b_var, n = x.mean(0), x.var(0), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + n
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / tot) / tot
        self.mean = self.mean + delta * n / tot
        self.count = tot
        self.mean[self.fixed], self.var[self.fixed] = 0.0, 1.0

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -5, 5).astype(np.float32)


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ELU()]
    return nn.Sequential(*layers[:-1])


class ActorCritic(nn.Module):
    """The actor (45 -> 128 -> 64 -> 12, ~15k weights) is what runs on the microcontroller.
    The critic also sees true body velocity and height; it is only used in training."""

    def __init__(self, obs_dim=OBS_DIM):
        super().__init__()
        self.obs_dim = obs_dim
        self.actor = mlp([obs_dim, 128, 64, ACT_DIM])
        self.critic = mlp([obs_dim + PRIV_DIM, 256, 128, 1])
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), math.log(0.5)))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp().clamp(min=MIN_STD))


def design_of(run_dir) -> Design:
    """The design a finished run was trained on, independent of the current defaults."""
    r = json.loads((Path(run_dir) / "eval.json").read_text())
    servo = {k: v for k, v in r.get("overrides", {}).items() if k == "servo"}
    geometry = r["design"]
    if "hip_dz" not in geometry:   # trained before the bracket layout existed
        geometry = dict(geometry, hip_dz=0.0, layout="printed")
    return make_design(servo).replace(**geometry)


def mirror_norm(x, norm, perm, sign):
    """Mirror a batch of normalised inputs: undo the normalisation, mirror, normalise again."""
    m = torch.as_tensor(norm.mean, device=x.device)[:x.shape[1]]
    s = torch.sqrt(torch.as_tensor(norm.var, device=x.device)[:x.shape[1]] + 1e-8)
    return (((x * s + m)[:, perm] * sign - m) / s).clamp(-5, 5)


def train(design: Design, steps: float, out: Path, nthread=20, seed=0, log_every=10, scan=True, sense=None, mirror=1.0):
    """mirror: weight of a loss pulling actor(mirror(obs)) towards mirror(actor(obs)) for the left/right
    and front/back reflections of the robot. Without it a gait is learned for one direction only:
    reverse and one sidestep direction never appear. Blind policies only (the sensor looks forward)."""
    torch.manual_seed(seed)
    torch.set_num_threads(nthread)
    env = Env(design, N_ENVS, Terrain(seed=seed), nthread=nthread, seed=seed, scan=scan, sense=sense)
    OBS_DIM = env.obs_dim
    net = ActorCritic(OBS_DIM).to(DEVICE)
    net.sense = env.cfg
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    scan_part = slice(env.fixed_from, OBS_DIM)
    norm_o, norm_c = Normalizer(OBS_DIM, scan_part), Normalizer(OBS_DIM + PRIV_DIM, scan_part)
    maps, np_maps = [], []
    for g in (("lr", "fb") if mirror > 0 and OBS_DIM == 45 else ()):
        (po, so), (pa, sa) = obs_map(g, OBS_DIM, critic=True), act_map(g)
        np_maps.append((po[:OBS_DIM], so[:OBS_DIM], po, so))
        maps.append(tuple(torch.as_tensor(x, device=DEVICE) for x in (po[:OBS_DIM], so[:OBS_DIM], pa, sa)))
    obs, priv = env.observe()
    iters = int(steps / (N_ENVS * HORIZON))
    T, N = HORIZON, N_ENVS
    buf = dict(o=np.zeros((T, N, OBS_DIM), np.float32), c=np.zeros((T, N, OBS_DIM + PRIV_DIM), np.float32),
               a=np.zeros((T, N, ACT_DIM), np.float32), logp=np.zeros((T, N), np.float32),
               v=np.zeros((T + 1, N), np.float32), r=np.zeros((T, N), np.float32), d=np.zeros((T, N), np.float32))
    lr, t0, rows = 3e-4, time.time(), []
    for it in range(iters):
        falls = 0
        for t in range(T):
            cobs = np.concatenate([obs, priv], axis=1)
            # mirrored copies keep the input statistics symmetric
            norm_o.update(np.concatenate([obs] + [obs[:, p[0]] * p[1] for p in np_maps]))
            norm_c.update(np.concatenate([cobs] + [cobs[:, p[2]] * p[3] for p in np_maps]))
            o, c = norm_o(obs), norm_c(cobs)
            with torch.no_grad():
                dist = net.dist(torch.from_numpy(o).to(DEVICE))
                a = dist.sample()
                logp = dist.log_prob(a).sum(-1).cpu()
                v = net.critic(torch.from_numpy(c).to(DEVICE)).squeeze(-1).cpu()
                a = a.cpu()
            obs, priv, rew, done, timeout, info = env.step(a.numpy().astype(np.float64))
            rew = rew + GAMMA * v.numpy() * timeout           # a time limit is not a failure
            buf["o"][t], buf["c"][t], buf["a"][t] = o, c, a.numpy()
            buf["logp"][t], buf["v"][t], buf["r"][t], buf["d"][t] = logp.numpy(), v.numpy(), rew, done
            falls += info["fallen"].sum()
        with torch.no_grad():
            buf["v"][T] = net.critic(torch.from_numpy(norm_c(np.concatenate([obs, priv], axis=1))).to(DEVICE)).squeeze(-1).cpu().numpy()
        adv, last = np.zeros((T, N), np.float32), 0.0
        for t in reversed(range(T)):
            nd = 1.0 - buf["d"][t]
            delta = buf["r"][t] + GAMMA * buf["v"][t + 1] * nd - buf["v"][t]
            adv[t] = last = delta + GAMMA * LAM * nd * last
        ret = adv + buf["v"][:T]
        flat = lambda x: torch.from_numpy(x.reshape(T * N, *x.shape[2:])).to(DEVICE)
        o_t, c_t, a_t, lp_t, adv_t, ret_t, v_t = (flat(buf["o"]), flat(buf["c"]), flat(buf["a"]), flat(buf["logp"]),
                                                   flat(adv), flat(ret), flat(buf["v"][:T]))
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        for _ in range(EPOCHS):
            for idx in torch.randperm(T * N, device=DEVICE).chunk(MINIBATCHES):
                dist = net.dist(o_t[idx])
                logp = dist.log_prob(a_t[idx]).sum(-1)
                ratio = (logp - lp_t[idx]).exp()
                pi_loss = -torch.min(ratio * adv_t[idx], ratio.clamp(1 - CLIP, 1 + CLIP) * adv_t[idx]).mean()
                v = net.critic(c_t[idx]).squeeze(-1)
                v_clip = v_t[idx] + (v - v_t[idx]).clamp(-CLIP, CLIP)
                v_loss = torch.max((v - ret_t[idx]) ** 2, (v_clip - ret_t[idx]) ** 2).mean()
                loss = pi_loss + 1.0 * v_loss - ENT * dist.entropy().sum(-1).mean()
                if maps:
                    mu = net.actor(o_t[idx]).detach()
                    for po, so, pa, sa in maps:
                        mu_m = net.actor(mirror_norm(o_t[idx], norm_o, po, so))
                        loss = loss + mirror * ((mu_m - mu[:, pa] * sa) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = (lp_t[idx] - logp).mean().item()
                lr = max(1e-5, lr / 1.5) if kl > 2 * KL_TARGET else min(1e-3, lr * 1.5) if kl < KL_TARGET / 2 else lr
                for g in opt.param_groups:
                    g["lr"] = lr
        if it % log_every == 0 or it == iters - 1:
            done_steps = (it + 1) * T * N
            row = dict(steps=done_steps, minutes=(time.time() - t0) / 60, reward_per_s=float(buf["r"].mean() / env.dt),
                       level=float(env.level.mean()), falls_per_1k_steps=1000 * falls / (T * N),
                       std=float(net.log_std.detach().exp().mean()))
            rows.append(row)
            print(f"  {done_steps / 1e6:6.1f}M steps  {row['minutes']:5.1f} min  reward/s {row['reward_per_s']:6.3f}  "
                  f"terrain level {row['level']:4.2f}  falls/1k {row['falls_per_1k_steps']:5.2f}  std {row['std']:.2f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    net = net.cpu()
    torch.save(dict(net=net.state_dict(), obs_mean=norm_o.mean, obs_var=norm_o.var, sense=env.cfg), out / "policy.pt")
    with open(out / "train.csv", "w") as f:
        f.write(",".join(rows[0]) + "\n" + "\n".join(",".join(f"{v:.5g}" for v in r.values()) for r in rows) + "\n")
    return net, norm_o


def evaluate(design: Design, net, norm_o, reps=48, nthread=20, seed=1):
    """Every (terrain type, level) cell gets `reps` robots commanded straight ahead at 0.2 m/s
    for one episode. Success = getting EVAL_DISTANCE away from the tile centre without falling."""
    ter = Terrain(seed=1000 + seed)   # different random rough/blocks tiles than in training
    n = len(ter.types) * ter.levels * reps
    env = Env(design, n, ter, nthread=nthread, seed=seed, train=False, sense=sense_of(net))
    obs, _ = env.observe()
    active = np.ones(n, bool)
    success, far, t_reach = np.zeros(n, bool), np.zeros(n), np.full(n, np.nan)
    energy, tq2, sat, count, belly = np.zeros(n), np.zeros((n, 12)), np.zeros((n, 12)), np.zeros(n), np.zeros(n)
    for step in range(env.max_steps):
        with torch.no_grad():
            a = net.actor(torch.from_numpy(norm_o(obs))).numpy().astype(np.float64)
        obs, _, _, done, _, info = env.step(a)
        tq = info["torque"]                                  # (n, substeps, 12)
        far = np.where(active, info["far"], far)
        tm = tq.mean(axis=1)   # electrical energy: mechanical work out + winding heat (R / kt^2 = 3.5 W per (N*m)^2)
        energy += active * (np.maximum(tm * info["qvel"], 0.0) + HEAT * tm ** 2).sum(axis=1) * env.dt
        belly += active * info["belly"]
        tq2 += active[:, None] * (tq ** 2).mean(axis=1)
        sat += active[:, None] * (np.abs(tq) > design.servo.rated).mean(axis=1)
        count += active
        reached = active & (info["far"] >= EVAL_DISTANCE) & ~info["fallen"]
        success |= reached
        t_reach[reached] = (step + 1) * env.dt
        active &= ~(done | reached)
    shape = (reps, ter.levels, len(ter.types))               # env i: kind = i % types, level = (i // types) % levels
    grid = lambda x: x.reshape(shape + x.shape[1:])
    rms = np.sqrt(grid(tq2 / np.maximum(count, 1)[:, None]).mean(axis=0)) / env.stall     # (levels, types, 12)
    res = dict(design={k: v for k, v in dataclasses.asdict(design).items() if isinstance(v, float)},
               mass=design.total_mass, cells={}, capability={}, cap_level={}, types=list(ter.types))
    succ, prog = grid(success).mean(axis=0), grid(np.minimum(far, EVAL_DISTANCE) / EVAL_DISTANCE).mean(axis=0)
    n_ok = np.maximum(grid(success).sum(axis=0), 1)
    speed = np.where(succ > 0, EVAL_DISTANCE / (np.nansum(np.where(grid(success), grid(t_reach), 0.0), axis=0) / n_ok + 1e-9), np.nan)
    cot = grid(energy / (design.total_mass * G * np.maximum(far, 1e-3)))
    for j, kind in enumerate(ter.types):
        best = -1
        for i in range(ter.levels):
            ok = succ[i, j] >= 0.8
            res["cells"][f"{kind}/{i}"] = dict(
                what=describe(kind, ter.frac(i)), success=float(succ[i, j]), progress=float(prog[i, j]),
                speed=None if np.isnan(speed[i, j]) else float(speed[i, j]),
                cot=float(np.median(cot[:, i, j])),
                rms_torque={jn: float(rms[i, j, k::3].mean()) for k, jn in enumerate(JOINTS)},
                saturated=float(grid(sat / np.maximum(count, 1)[:, None]).mean(axis=0)[i, j].mean()))
            if ok and best == i - 1:
                best = i
        res["capability"][kind] = None if best < 0 else describe(kind, ter.frac(best))
        res["cap_level"][kind] = best
    res["score"] = float(prog.mean())                        # mean progress over all 48 cells, 0..1
    res["success"] = float(succ.mean())
    flat = res["cells"]["rough/0"]
    res["flat_speed"], res["flat_cot"] = flat["speed"], flat["cot"]
    res["rms_torque_hard"] = {jn: float(rms[ter.levels // 2:, :, k::3].mean()) for k, jn in enumerate(JOINTS)}
    over = grid(sat / np.maximum(count, 1)[:, None]).mean(axis=0)             # share of time above rated torque
    res["over_rated"] = {jn: float(over[:, :, k::3].mean()) for k, jn in enumerate(JOINTS)}
    res["belly_drag"] = float((belly / np.maximum(count, 1)).mean())
    res["mean_cot"] = float(np.median(cot[grid(success)])) if success.any() else None
    res["diverged"] = env.diverged
    return res


MANOEUVRES = {"forward": (0.15, 0, 0), "reverse": (-0.10, 0, 0), "sidestep left": (0, 0.08, 0),
              "sidestep right": (0, -0.08, 0), "spin left": (0, 0, 0.6), "spin right": (0, 0, -0.6),
              "forward + turn": (0.12, 0, 0.4), "stand": (0, 0, 0)}


def manoeuvres(design: Design, net, norm_o, reps=32, nthread=20, seed=2, seconds=10.0):
    """How well each command is followed on gentle rough ground (levels 0-2): mean body velocity
    over the last 8 s of each robot, averaged, next to what was asked."""
    ter = Terrain(levels=3, types=("rough",), seed=2000 + seed)
    ter.h *= 2 / 7    # 3 levels would span the whole range; keep these to the first three of the usual eight
    cmds = np.repeat(np.array(list(MANOEUVRES.values()), float), reps, axis=0)
    env = Env(design, len(cmds), ter, nthread=nthread, seed=seed, train=False, sense=sense_of(net))
    env.fixed_cmd = cmds
    env.cmd[:] = cmds
    obs, _ = env.observe()
    steps, skip = int(seconds / env.dt), int(2.0 / env.dt)
    vel, fell = np.zeros((len(cmds), 3)), np.zeros(len(cmds), bool)
    for t in range(steps):
        with torch.no_grad():
            a = net.actor(torch.from_numpy(norm_o(obs))).numpy().astype(np.float64)
        obs, priv, _, done, _, info = env.step(a)
        fell |= info["fallen"]
        if t >= skip:
            q, v = env._split()
            vel += np.concatenate([priv[:, :2], v[:, 5:6]], axis=1)
    vel /= steps - skip
    out = {}
    for i, (name, cmd) in enumerate(MANOEUVRES.items()):
        sl = slice(i * reps, (i + 1) * reps)
        out[name] = dict(command=list(cmd), achieved=[float(x) for x in vel[sl].mean(axis=0)], fell=float(fell[sl].mean()))
    return out


def load(path: Path):
    ck = torch.load(path / "policy.pt", weights_only=False, map_location="cpu")
    dim = len(ck["obs_mean"])   # 45 = blind policy, 61 = with the range sensor
    net, norm = ActorCritic(dim), Normalizer(dim)
    net.load_state_dict(ck["net"])
    net.sense = ck.get("sense") or sense_cfg(scan_mode(dim))
    norm.mean, norm.var = ck["obs_mean"], ck["obs_var"]
    return net, norm


def run(name: str, overrides: dict, steps: float, nthread=20, seed=0, scan=True, sense=None, mirror=1.0):
    out = RUNS / name
    if (out / "eval.json").exists():
        return json.loads((out / "eval.json").read_text())
    design = make_design(overrides)
    print(f"[{name}] {overrides or 'baseline'}  mass {design.total_mass * 1000:.0f} g, "
          f"hip height {design.stand_height * 1000:.0f} mm", flush=True)
    net, norm = train(design, steps, out, nthread=nthread, seed=seed, scan=scan, sense=sense, mirror=mirror)
    res = evaluate(design, net, norm, nthread=nthread)
    res["manoeuvres"] = manoeuvres(design, net, norm, nthread=nthread)
    res["overrides"], res["steps"], res["scan"], res["sense"], res["seed"] = overrides, steps, scan, net.sense, seed
    res["mirror"] = mirror
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    print(f"[{name}] score {res['score']:.3f}  success {res['success']:.2f}  capability {res['capability']}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=float, default=60e6)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="design overrides, e.g. tibia=0.12 stand_knee_deg=100")
    ap.add_argument("--blind", action="store_true", help="train without the range sensor")
    ap.add_argument("--map", action="store_true", help="train with a perfect height map (upper bound, not a real sensor)")
    ap.add_argument("--mirror", type=float, default=1.0, help="mirror loss weight (blind policies), 0 = off")
    ap.add_argument("--sense", nargs="*", default=[], help="sensing options, e.g. mode=tof tof_out=hz tof_every=1 (see env.SENSE)")
    args = ap.parse_args()
    sense = dict(kv.split("=") for kv in args.sense)
    run(args.name, dict(kv.split("=") for kv in args.set), args.steps, args.threads, args.seed,
        scan="map" if args.map else not args.blind, sense=sense, mirror=args.mirror)
