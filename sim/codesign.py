#!/usr/bin/env python3
"""Train and benchmark a list of candidate designs, one after the other, and tabulate them.

    ../.venv/bin/python codesign.py stage1 --steps 40e6 --threads 8
    ../.venv/bin/python codesign.py --table            # just print the table of finished runs

Finished designs are skipped, so the sweep can be stopped and restarted.
"""
import argparse
import json

from train import RUNS, design_of, run

# Overrides on top of spiderbot_design.Design; *_deg values are degrees.
STAGES = {
    "stage1": {   # one change at a time around the CAD baseline, plus two combinations
        "baseline": {"femur": 0.072, "hip_x": 0.045},   # the first CAD geometry
        "tibia130": {"tibia": 0.13},
        "tibia160": {"tibia": 0.16},
        "femur090": {"femur": 0.09},
        "femur090_tibia130": {"femur": 0.09, "tibia": 0.13},
        "tall": {"stand_pitch_deg": 0, "stand_knee_deg": 90},
        "tibia130_tall": {"tibia": 0.13, "stand_pitch_deg": 0, "stand_knee_deg": 90},
        "long_body": {"hip_x": 0.065},
    },
    "repeat": {   # run with --seed N to measure training noise on the reference and the stage-1 leader
        "baseline": {},
        "femur090": {"femur": 0.09},
    },
    "stage2": {   # stage 1 favoured a longer femur and a lower, wider stance; probe further that way
        "femur105": {"femur": 0.105},
        "femur090_low": {"femur": 0.09, "stand_pitch_deg": -30, "stand_knee_deg": 120},
        "low": {"stand_pitch_deg": -30, "stand_knee_deg": 120},
        "tibia080": {"tibia": 0.08},
        "femur090_tibia080": {"femur": 0.09, "tibia": 0.08},
        "femur090_long_body": {"femur": 0.09, "hip_x": 0.065},
        "wide": {"hip_y": 0.05},
        "femur090_sts3250": {"femur": 0.09, "servo": "sts3250"},
    },
    "repeat3": {  # --seed 1 repeats of the stage-2 leaders
        "femur105": {"femur": 0.105},
        "femur090_long_body": {"femur": 0.09, "hip_x": 0.065},
    },
    "stage3": {   # longer femur kept winning: find where it stops, and combine with the longer body
        "femur120": {"femur": 0.12},
        "femur105_long_body": {"femur": 0.105, "hip_x": 0.065},
        "femur105_tibia080": {"femur": 0.105, "tibia": 0.08},
        "femur120_long_body": {"femur": 0.12, "hip_x": 0.065},
        "femur090_sts3250": {"femur": 0.09, "servo": "sts3250"},
    },
    "tibia": {    # tibia length on the adopted geometry (femur 105, hip_x 65); 100 mm is femur105_long_body
        "final_tibia070": {"tibia": 0.07},
        "final_tibia085": {"tibia": 0.085},
        "final_tibia115": {"tibia": 0.115},
        "final_tibia130": {"tibia": 0.13},
        "final_tibia092": {"tibia": 0.092},
        "final_tibia108": {"tibia": 0.108},
    },
}


def table(pattern="*"):
    """One row per finished run, best first. Capabilities are the hardest level passed by >= 80%
    of robots with every easier level passed too."""
    rows = []
    for f in sorted(RUNS.glob(f"{pattern}/eval.json")):
        r = json.loads(f.read_text())
        d = design_of(f.parent)   # the geometry as trained, whatever the defaults are now
        cap = r["capability"]
        rows.append((r["score"], f"| {f.parent.name} | {r["mass"] * 1000:.0f} | {d.stand_height * 1000:.0f} "
                     f"| {r['score']:.3f} | {r['success']:.2f} | {r['flat_speed'] or 0:.2f} | {r['mean_cot'] or 0:.1f} "
                     f"| {cap['stairs_up'] or '-'} | {cap['stairs_down'] or '-'} | {cap['hill_up'] or '-'} "
                     f"| {cap['hill_down'] or '-'} | {cap['rough'] or '-'} | {cap['blocks'] or '-'} "
                     f"| {100 * r['rms_torque_hard']['hip_pitch']:.0f} / {100 * r['rms_torque_hard']['knee']:.0f} "
                     f"| {100 * r['over_rated']['hip_pitch']:.0f} / {100 * r['over_rated']['knee']:.0f} "
                     f"| {100 * r['belly_drag']:.0f} |"))
    print("| design | mass g | hip mm | score | success | flat m/s | CoT | stairs up | stairs down | hill up "
          "| hill down | rough | blocks | RMS torque pitch/knee % stall | time over rated pitch/knee % | belly drag % |")
    print("|" + "---|" * 16)
    for _, line in sorted(rows, reverse=True):
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?")
    ap.add_argument("--steps", type=float, default=40e6)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    if args.stage:
        for name, overrides in STAGES[args.stage].items():
            run(name if args.seed == 0 else f"{name}_s{args.seed}", overrides, args.steps, args.threads, args.seed)
    table()
