#!/usr/bin/env python3
"""Drive a trained policy around the terrain in the MuJoCo viewer, in real time.

    ../.venv-gpu/bin/python play.py femur105_long_body_150M
    ../.venv-gpu/bin/python play.py femur105_long_body_150M --terrain stairs_up --level 2

Click the 3D view first so it has keyboard focus, then:

    Up / Down        forward speed  +/- 0.05 m/s   (-0.15 .. 0.25; runs trained before 'sight' cannot reverse)
    Left / Right     turn rate      +/- 0.2 rad/s  (-0.8 .. 0.8)
    , / .            sidestep       +/- 0.04 m/s   (-0.12 .. 0.12)
    Enter            stop
    PageUp / PageDn  harder / easier tile of the same terrain (restarts at the tile centre)
    Home / End       next / previous terrain type
    Delete           put the robot back at the tile centre

The robot is free to walk off its tile onto the neighbours (harder tiles are next to each other).
It restarts only if it falls. The current command and tile are printed in the terminal.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from env import Env, scan_mode
from terrain import TYPES, Terrain, describe
from train import RUNS, design_of, load

UP, DOWN, LEFT, RIGHT, ENTER, PGUP, PGDN, HOME, END, DELETE, COMMA, PERIOD = (
    265, 264, 263, 262, 257, 266, 267, 268, 269, 261, 44, 46)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--terrain", default="rough", choices=TYPES)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--vx", type=float, default=0.0)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--headless", type=int, default=0, help="run this many steps without a window (test)")
    args = ap.parse_args()

    run_dir = RUNS / args.name
    net, norm = load(run_dir)
    ter = Terrain(seed=1)
    env = Env(design_of(run_dir), 1, ter, nthread=1, train=False, n_variants=1, scan=scan_mode(net.obs_dim))
    model = env.models[0]
    data = mujoco.MjData(model)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    cmd = np.array([args.vx, args.vy, args.wz])
    tile = [TYPES.index(args.terrain), args.level]
    pending = []          # key presses arrive on the viewer thread; apply them in the main loop

    def place():
        env.kind[:], env.level[:] = tile
        env._reset(np.array([0]))

    def status():
        kind = TYPES[tile[0]]
        print(f"\r{kind} {describe(kind, tile[1] / max(ter.levels - 1, 1))} (level {tile[1]})   "
              f"forward {cmd[0]:.2f} m/s  side {cmd[1]:+.2f} m/s  turn {cmd[2]:+.1f} rad/s      ", end="", flush=True)

    def handle(key):
        if key == UP:
            cmd[0] = min(cmd[0] + 0.05, 0.25)
        elif key == DOWN:
            cmd[0] = max(cmd[0] - 0.05, -0.15)
        elif key == LEFT:
            cmd[2] = min(cmd[2] + 0.2, 0.8)
        elif key == RIGHT:
            cmd[2] = max(cmd[2] - 0.2, -0.8)
        elif key == COMMA:
            cmd[1] = min(cmd[1] + 0.04, 0.12)
        elif key == PERIOD:
            cmd[1] = max(cmd[1] - 0.04, -0.12)
        elif key == ENTER:
            cmd[:] = 0.0
        elif key in (PGUP, PGDN):
            tile[1] = int(np.clip(tile[1] + (1 if key == PGUP else -1), 0, ter.levels - 1))
            place()
        elif key in (HOME, END):
            tile[0] = (tile[0] + (1 if key == HOME else -1)) % len(TYPES)
            place()
        elif key == DELETE:
            place()
        else:
            return
        status()

    def tick():
        while pending:
            handle(pending.pop(0))
        env.cmd[:] = cmd
        env.t[:] = 0      # no episode timeout while driving
        obs, _ = env.observe()
        with torch.no_grad():
            action = net.actor(torch.from_numpy(norm(obs))).numpy().astype(np.float64)
        env.step(action)
        mujoco.mj_setState(model, data, env.state[0], spec)
        mujoco.mj_forward(model, data)

    place()
    if args.headless:
        pending += [UP, UP, UP, LEFT, PGUP, HOME]
        for _ in range(args.headless):
            tick()
        print("\nok, base at", np.round(data.qpos[:3], 3))
    else:
        print(__doc__)
        status()
        with mujoco.viewer.launch_passive(model, data, key_callback=pending.append) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("base").id
            viewer.cam.distance, viewer.cam.elevation = 0.9, -25
            while viewer.is_running():
                t0 = time.time()
                tick()
                viewer.sync()
                time.sleep(max(0.0, env.dt - (time.time() - t0)))
        print()
