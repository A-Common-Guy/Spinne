#!/usr/bin/env python3
"""Benchmark a trained policy with its sight input tampered with, to see how much it relies on it.
    python lesion.py --name lesion_map_zero --run <run dir> --how zero|shuffle|freeze [--threads 8]
zero: sensor inputs read 0 (= flat ground at standing height); shuffle: each robot gets another robot's
sensor inputs; freeze: inputs from the first step of the episode."""
import argparse, json
from pathlib import Path
import numpy as np, torch
import train
from train import load, design_of, evaluate, RUNS
from env import OBS_DIM

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--run", required=True); ap.add_argument("--how", default="zero")
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--steps", default=0); ap.add_argument("--seed", default=0)
a = ap.parse_args()
net, norm = load(Path(a.run))
design = design_of(a.run)
rng = np.random.default_rng(0)
first = {}

class Tampered:
    def __init__(self, norm):
        self.norm = norm
    def __call__(self, obs):
        obs = obs.copy()
        s = slice(OBS_DIM, obs.shape[1])
        if a.how == "zero":
            obs[:, s] = 0.0
        elif a.how == "shuffle":
            obs[:, s] = obs[rng.permutation(len(obs)), s]
        elif a.how == "freeze":
            if "v" not in first:
                first["v"] = obs[:, s].copy()
            obs[:, s] = first["v"]
        return self.norm(obs)

res = evaluate(design, net, Tampered(norm), nthread=a.threads)
res.update(steps=0, seed=0, sense=net.sense, lesion=a.how, run=a.run)
out = RUNS / a.name
out.mkdir(parents=True, exist_ok=True)
(out / "eval.json").write_text(json.dumps(res, indent=1))
print(f"[{a.name}] score {res['score']:.3f}  capability {res['capability']}", flush=True)
