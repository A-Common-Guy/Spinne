#!/usr/bin/env python3
"""Render a trained policy walking over a list of terrain cells into one real-time MP4.

    MUJOCO_GL=egl ../.venv-gpu/bin/python video.py femur105_long_body_150M
    MUJOCO_GL=egl ../.venv-gpu/bin/python video.py baseline --cells stairs_up/2 hill_up/3 --seconds 15

Each cell is "<terrain>/<level>"; the robot is commanded straight ahead at --vx.
"""
import argparse

import imageio
import mujoco
import numpy as np
import torch

from env import Env, scan_mode
from terrain import TYPES, Terrain, describe
from train import RUNS, design_of, load

DEFAULT = ["rough/5", "hill_up/3", "hill_down/6", "stairs_up/2", "stairs_down/5", "blocks/2"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--cells", nargs="+", default=DEFAULT)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--vx", type=float, default=0.15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_dir = RUNS / args.name
    net, norm = load(run_dir)
    env = Env(design_of(run_dir), 1, Terrain(seed=1000), nthread=1, train=False, n_variants=1, scan=scan_mode(net.obs_dim))
    model = env.models[0]
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 540
    data = mujoco.MjData(model)
    ren = mujoco.Renderer(model, 540, 960)
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, model.body("base").id
    cam.distance, cam.elevation, cam.azimuth = 0.75, -20, 125
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        Image = None

    out = args.out or str(run_dir / "walk.mp4")
    fps = round(1 / env.dt)
    with imageio.get_writer(out, fps=fps, quality=7, macro_block_size=4) as w:
        for cell in args.cells:
            kind, level = cell.split("/")
            env.kind[:], env.level[:] = TYPES.index(kind), int(level)
            env._reset(np.array([0]))
            label = f"{kind.replace('_', ' ')}  {describe(kind, int(level) / max(env.terrain.levels - 1, 1))}   command {args.vx} m/s"
            start = env.state[0].copy()
            for t in range(int(args.seconds * fps)):
                env.cmd[:] = (args.vx, 0.0, 0.0)
                obs, _ = env.observe()
                with torch.no_grad():
                    action = net.actor(torch.from_numpy(norm(obs))).numpy().astype(np.float64)
                env.step(action)
                mujoco.mj_setState(model, data, env.state[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
                mujoco.mj_forward(model, data)
                ren.update_scene(data, cam)
                frame = ren.render()
                if Image is not None:
                    im = Image.fromarray(frame)
                    ImageDraw.Draw(im).text((16, 12), label, fill=(255, 255, 255))
                    frame = np.asarray(im)
                w.append_data(frame)
            print(f"{cell}: done")
    print("wrote", out)
