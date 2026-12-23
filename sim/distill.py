#!/usr/bin/env python3
"""Teacher-student distillation (DAgger): a student that sees only realisable inputs imitates a policy trained
with the perfect height map. The student drives the robots (after a short warm-up mixed with the teacher), the
teacher labels every visited state; loss = MSE between the student's and the teacher's mean actions.

    python distill.py --name dist_mem --teacher ../../../sim/runs/omni_map --steps 20e6 --threads 8 --sense mode=mem
Writes runs/<name>/policy.pt (loadable by train.load) and eval.json from train.evaluate.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from env import Env, OBS_DIM
from terrain import Terrain
from train import ActorCritic, Normalizer, load, design_of, evaluate, manoeuvres, RUNS, DEVICE, N_ENVS

def teacher_map(env, tnet):
    """The teacher's map frame for every robot (noise-free map as it was trained with)."""
    cfg = tnet.sense
    qpos = env.state[:, 1:1 + env.nq]
    pose, _ = env._pose(qpos)
    xs = np.arange(cfg["map_x0"], cfg["map_x1"] + 1e-9, cfg["map_dx"])
    ys = np.linspace(-cfg["map_y"], cfg["map_y"], cfg["map_ny"])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    mx, my = gx.ravel(), gy.ravel()
    c, s = np.cos(pose[:, 2])[:, None], np.sin(pose[:, 2])[:, None]
    x = qpos[:, :1] + c * mx - s * my
    y = qpos[:, 1:2] + s * mx + c * my
    return np.clip((qpos[:, 2:3] - env.terrain.height(x, y) - env.d.stand_height) / 0.1, -3, 3).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--teacher", required=True)
    ap.add_argument("--steps", type=float, default=20e6); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sense", nargs="*", default=[])
    ap.add_argument("--warm", type=float, default=0.1, help="fraction of steps with teacher actions mixed in")
    a = ap.parse_args()
    out = RUNS / a.name
    if (out / "eval.json").exists():
        return
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    tnet, tnorm = load(Path(a.teacher)); tnet = tnet.to(DEVICE)
    design = design_of(a.teacher)
    sense = dict(kv.split("=") for kv in a.sense)
    env = Env(design, N_ENVS, Terrain(seed=a.seed), nthread=a.threads, seed=a.seed, sense=sense)
    net = ActorCritic(env.obs_dim).to(DEVICE); net.sense = env.cfg
    norm = Normalizer(env.obs_dim, slice(env.fixed_from, env.obs_dim))
    opt = torch.optim.Adam(net.actor.parameters(), lr=1e-3)
    obs, _ = env.observe()
    iters = int(a.steps / N_ENVS)
    buf_o, buf_t, rows, t0 = [], [], [], time.time()
    falls = 0
    for it in range(iters):
        tobs = np.concatenate([obs[:, :OBS_DIM], teacher_map(env, tnet)], 1)
        norm.update(obs)
        o = norm(obs)
        with torch.no_grad():
            ta = tnet.actor(torch.from_numpy(tnorm(tobs)).to(DEVICE))
            sa = net.actor(torch.from_numpy(o).to(DEVICE))
        beta = max(0.0, 1 - it / max(a.warm * iters, 1))
        mix = torch.rand(N_ENVS, 1, device=DEVICE) < beta
        act = torch.where(mix, ta, sa) + 0.05 * torch.randn_like(sa)       # a little exploration noise
        buf_o.append(o); buf_t.append(ta.cpu().numpy())
        obs, _, _, done, _, info = env.step(act.cpu().numpy().astype(np.float64))
        falls += info["fallen"].sum()
        if len(buf_o) == 24:      # one update per 24 steps, like PPO's horizon
            X = torch.from_numpy(np.concatenate(buf_o)).to(DEVICE); Y = torch.from_numpy(np.concatenate(buf_t)).to(DEVICE)
            for _ in range(4):
                for idx in torch.randperm(len(X), device=DEVICE).chunk(4):
                    loss = ((net.actor(X[idx]) - Y[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            buf_o, buf_t = [], []
            if (it // 24) % 10 == 0:
                row = dict(steps=(it + 1) * N_ENVS, minutes=(time.time() - t0) / 60, loss=float(loss), beta=beta,
                           level=float(env.level.mean()), falls_per_1k=1000 * falls / (240 * N_ENVS))
                falls = 0
                rows.append(row)
                print(f"  {row['steps'] / 1e6:6.1f}M  {row['minutes']:5.1f} min  loss {row['loss']:.4f}  beta {beta:.2f}  "
                      f"level {row['level']:.2f}  falls/1k {row['falls_per_1k']:.2f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    net = net.cpu()
    torch.save(dict(net=net.state_dict(), obs_mean=norm.mean, obs_var=norm.var, sense=env.cfg), out / "policy.pt")
    with open(out / "train.csv", "w") as f:
        f.write(",".join(rows[0]) + "\n" + "\n".join(",".join(f"{v:.5g}" for v in r.values()) for r in rows) + "\n")
    res = evaluate(design, net, norm, nthread=a.threads)
    res["manoeuvres"] = manoeuvres(design, net, norm, nthread=a.threads)
    res.update(steps=a.steps, seed=a.seed, sense=env.cfg, teacher=str(a.teacher), method="dagger")
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    print(f"[{a.name}] score {res['score']:.3f}  capability {res['capability']}", flush=True)

if __name__ == "__main__":
    main()
