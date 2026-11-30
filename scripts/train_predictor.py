"""Collect trajectory data, train the GRU predictor, and compare it with constant velocity.

Usage:
    python scripts/train_predictor.py --scenario intersection
    python scripts/train_predictor.py --scenario merge --recollect
"""

import argparse
from pathlib import Path

import numpy as np

from conformal_nav.config import load_config
from conformal_nav.predictor import constant_velocity, displacement_errors, save_predictor, train_gru
from conformal_nav.trajectories import SPLITS, load_split


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="intersection", choices=["intersection", "merge"])
    p.add_argument("--recollect", action="store_true", help="Ignore cached datasets")
    p.add_argument("--out", default="runs")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.scenario)
    pcfg = load_config("predictor")
    scenario = cfg["scenario"]
    dt = pcfg["sample_every"] / cfg["env_config"]["simulation_frequency"]
    times = np.array(pcfg["future"]) * dt

    data = {s: load_split(cfg, pcfg, s, Path(args.out) / "data", args.recollect) for s in SPLITS}

    model = train_gru(data["train"]["x"], data["train"]["y"], pcfg)
    model_path = Path(args.out) / "predictor" / f"{scenario}_gru.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_predictor(model, model_path)

    print(f"\n{scenario}: displacement error (m) over a {times[-1]:.1f} s horizon\n")
    print("| Split | Predictor | ADE | FDE | FDE 90th pct |")
    print("|---|---|---|---|---|")
    for split in [s for s in SPLITS if s.startswith("test")]:
        x, y = data[split]["x"], data[split]["y"]
        for label, pred in [("Constant velocity", constant_velocity(x, times)),
                            ("GRU", model.predict(x))]:
            err = displacement_errors(pred, y)
            print(f"| {split} | {label} | {err.mean():.2f} | {err[:, -1].mean():.2f} | "
                  f"{np.quantile(err[:, -1], 0.9):.2f} |")
    print(f"\nSaved model to {model_path}")


if __name__ == "__main__":
    main()
