"""Conformal analysis: ACI step-size sweep and a coverage-over-time plot under a traffic shift.

The test stream is nominal traffic followed by severe traffic, replayed in time order. This
mimics a car driving into more aggressive traffic and shows how each method's coverage responds.

Usage:
    python scripts/conformal_analysis.py --scenario intersection
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from conformal_nav.config import load_config  # noqa: E402
from conformal_nav.conformal import AdaptiveConformal, conformal_quantile, run_online, tube_scores  # noqa: E402
from conformal_nav.predictor import axis_errors, load_predictor  # noqa: E402
from conformal_nav.trajectories import load_split  # noqa: E402

GAMMAS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
WINDOW = 1000  # samples; worst-window coverage exposes stretches that the average hides


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="intersection", choices=["intersection", "merge"])
    p.add_argument("--out", default="runs")
    p.add_argument("--fig-dir", default="docs/assets")
    return p.parse_args()


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    return np.convolve(x, np.ones(window) / window, mode="valid")


def main():
    args = parse_args()
    cfg, pcfg = load_config(args.scenario), load_config("predictor")
    alpha, delay = pcfg["conformal"]["alpha"], max(pcfg["future"])
    scenario, out = cfg["scenario"], Path(args.out)

    model = load_predictor(out / "predictor" / f"{scenario}_gru.pt")
    data = {s: load_split(cfg, pcfg, s, out / "data") for s in ["train", "calib", "test_nominal", "test_severe"]}
    errors = {s: axis_errors(model.predict(d["x"]), d["y"]) for s, d in data.items()}
    scale = errors["train"].mean(axis=0)
    calib = tube_scores(errors["calib"], scale)
    q_split = conformal_quantile(calib, alpha)

    # Nominal then severe, as one time-ordered stream.
    nom, sev = data["test_nominal"], data["test_severe"]
    episode = np.concatenate([nom["episode"], sev["episode"] + nom["episode"].max() + 1])
    frame = np.concatenate([nom["frame"], sev["frame"]])
    scores = np.concatenate([tube_scores(errors["test_nominal"], scale),
                             tube_scores(errors["test_severe"], scale)])
    order = np.lexsort((frame, episode))
    is_severe = (np.arange(len(scores)) >= len(nom["x"]))[order]

    print(f"\n{scenario}: nominal -> severe stream, target {1 - alpha:.0%}, window {WINDOW} samples\n")
    print("| Method | Coverage (severe part) | Worst-window coverage | Mean tube scale q |")
    print("|---|---|---|---|")
    covered_split = (scores <= q_split)[order]
    print(f"| Split conformal | {covered_split[is_severe].mean():.1%} | "
          f"{rolling_mean(covered_split, WINDOW).min():.1%} | {q_split:.2f} |")
    traces = {}
    for gamma in GAMMAS:
        q_t = run_online(AdaptiveConformal(calib, alpha, gamma), scores, episode, frame, delay)
        covered = (scores <= q_t)[order]
        traces[gamma] = (covered, q_t[order])
        print(f"| ACI, gamma={gamma} | {covered[is_severe].mean():.1%} | "
              f"{rolling_mean(covered, WINDOW).min():.1%} | {q_t.mean():.2f} |")

    gamma = pcfg["conformal"]["gamma"]
    covered_aci, q_aci = traces[gamma]
    t = np.arange(len(scores))
    t_roll = t[WINDOW - 1:]
    switch = np.argmax(is_severe)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    ax1.plot(t_roll, rolling_mean(covered_split, WINDOW), label="Split conformal", color="tab:gray")
    ax1.plot(t_roll, rolling_mean(covered_aci, WINDOW), label=f"ACI (γ={gamma})", color="tab:orange")
    ax1.axhline(1 - alpha, ls="--", color="k", lw=1, label="Target 90%")
    ax1.set_ylabel(f"Rolling coverage\n({WINDOW} predictions)")
    ax1.legend(loc="lower left", fontsize=8)
    ax2.plot(t, np.full(len(t), q_split * scale[-1, 0]), color="tab:gray", label="Split conformal")
    ax2.plot(t, q_aci * scale[-1, 0], color="tab:orange", lw=0.8, label="ACI")
    ax2.set_ylabel("Along-track tube\nhalf-width at 2 s (m)")
    ax2.set_xlabel("Prediction index (time-ordered)")
    for ax in (ax1, ax2):
        ax.axvline(switch, color="tab:red", lw=1)
    ax1.text(switch, ax1.get_ylim()[1], " traffic becomes severe", color="tab:red", va="top", fontsize=8)
    fig.suptitle(f"{scenario}: conformal coverage when traffic shifts")
    fig.tight_layout()
    path = Path(args.fig_dir) / f"coverage_{scenario}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
