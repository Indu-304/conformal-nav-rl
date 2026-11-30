"""Calibrate trajectory-prediction uncertainty with split conformal and ACI; report coverage.

Usage:
    python scripts/calibrate.py --scenario intersection
"""

import argparse
from pathlib import Path

import numpy as np

from conformal_nav.config import load_config
from conformal_nav.conformal import AdaptiveConformal, conformal_quantile, run_online, tube_scores
from conformal_nav.predictor import axis_errors, load_predictor
from conformal_nav.trajectories import SPLITS, load_split


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="intersection", choices=["intersection", "merge"])
    p.add_argument("--out", default="runs")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.scenario)
    pcfg = load_config("predictor")
    ccfg = pcfg["conformal"]
    scenario = cfg["scenario"]
    out = Path(args.out)

    model = load_predictor(out / "predictor" / f"{scenario}_gru.pt")
    data = {s: load_split(cfg, pcfg, s, out / "data") for s in SPLITS}
    errors = {s: axis_errors(model.predict(d["x"]), d["y"]) for s, d in data.items()}

    # Per-horizon, per-axis scale from training errors; calibration data is used only for q.
    scale = errors["train"].mean(axis=0)  # (F, 2): along-track, cross-track
    calib_scores = tube_scores(errors["calib"], scale)
    q = conformal_quantile(calib_scores, ccfg["alpha"])
    delay = max(pcfg["future"])

    def box(qv):
        along, cross = qv * scale[-1]
        return f"{along:.2f} x {cross:.2f}"

    print(f"\n{scenario}: target coverage {1 - ccfg['alpha']:.0%}; tube half-widths at 2 s "
          f"are along-track x cross-track (m)\n")
    print("| Traffic | Method | Coverage | Mean tube at 2 s (m) |")
    print("|---|---|---|---|")
    for split in [s for s in SPLITS if s.startswith("test")]:
        d, scores = data[split], tube_scores(errors[split], scale)
        aci = AdaptiveConformal(calib_scores, ccfg["alpha"], ccfg["gamma"])
        q_online = run_online(aci, scores, d["episode"], d["frame"], delay)
        traffic = split.removeprefix("test_")
        print(f"| {traffic} | Split conformal | {np.mean(scores <= q):.1%} | {box(q)} |")
        print(f"| {traffic} | ACI | {np.mean(scores <= q_online):.1%} | {box(np.mean(q_online))} |")

    path = out / "predictor" / f"{scenario}_conformal.npz"
    np.savez(path, scale=scale, calib_scores=calib_scores, q=q,
             alpha=ccfg["alpha"], gamma=ccfg["gamma"])
    print(f"\nSaved calibration to {path}")


if __name__ == "__main__":
    main()
