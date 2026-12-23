#!/usr/bin/env python3
"""Look at one policy on one terrain cell: summary numbers and a contact sheet of frames.
    ../.venv-gpu/bin/python diagnose.py baseline hill_up 3
"""
import json, sys
import mujoco, numpy as np, torch
from env import Env, scan_mode, quat_rotate_inv
from terrain import TYPES, Terrain
from train import RUNS, design_of, load

name, kind, level = sys.argv[1], sys.argv[2], int(sys.argv[3])
run = RUNS / name
design = design_of(run)
net, norm = load(run)
n = 64
env = Env(design, n, Terrain(seed=1000), nthread=8, train=False, scan=scan_mode(net.obs_dim))
env.kind[:] = TYPES.index(kind); env.level[:] = level
env._reset(np.arange(n))
m = env.models[0]; d = mujoco.MjData(m)
frames = []
try:
    ren = mujoco.Renderer(m, 240, 320)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = 1
    cam.distance, cam.elevation, cam.azimuth = 0.7, -15, 90
except Exception as e:
    ren = None; print("no renderer:", e)
alive = np.ones(n, bool); rows = []
obs, _ = env.observe()
for t in range(env.max_steps):
    with torch.no_grad():
        a = net.actor(torch.from_numpy(norm(obs))).numpy().astype(np.float64)
    obs, _, _, done, _, info = env.step(a)
    q, v = env._split()
    vb = quat_rotate_inv(q[:, 3:7], v[:, :3])
    g = quat_rotate_inv(q[:, 3:7], np.array([[0, 0, -1.0]]))
    tq = np.abs(info["torque"]).mean(axis=1)
    rows.append([vb[alive, 0].mean(), info["far"][alive].mean(), np.degrees(np.arcsin(np.clip(g[alive, 0], -1, 1))).mean(),
                 (tq[alive] > 0.9 * env.stall).mean(), np.abs(a[alive]).mean(), (np.abs(a[alive]) > 0.98).mean(), alive.mean()])
    if ren and t % 40 == 0 and alive[0]:
        mujoco.mj_setState(m, d, env.state[0], mujoco.mjtState.mjSTATE_FULLPHYSICS); mujoco.mj_forward(m, d)
        ren.update_scene(d, cam); frames.append(ren.render().copy())
    alive &= ~done
r = np.array(rows)
print("  t    vx    far  pitch  at-stall |action| act-clipped alive")
for t in range(0, len(r), 60):
    s = r[t:t + 60].mean(axis=0)
    print(f"{t * env.dt:4.1f} {s[0]:5.2f} {s[1]:5.2f} {s[2]:6.1f} {s[3]:8.2f} {s[4]:8.2f} {s[5]:8.2f} {s[6]:6.2f}")
if frames:
    import struct, zlib
    sheet = np.concatenate([np.concatenate(frames[i:i + 5], axis=1) for i in range(0, len(frames) - len(frames) % 5, 5)], axis=0)
    h, w, _ = sheet.shape
    raw = b"".join(b"\x00" + sheet[y].tobytes() for y in range(h))
    chunk = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b))
    out = run / f"frames_{kind}_{level}.png"
    out.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    print("wrote", out)
