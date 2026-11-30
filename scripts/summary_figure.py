"""Summary figure: collision vs completion for every policy, per scenario and traffic level.

Reads the JSON written by `scripts/benchmark.py --shifts nominal mild severe --shield`.

Usage:
    python scripts/summary_figure.py
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {  # policy -> (marker, color)
    "Rule-based": ("s", "tab:gray"),
    "PPO": ("o", "black"),
    "PPO + point shield": ("^", "tab:blue"),
    "PPO + split-CP shield": ("D", "tab:green"),
    "PPO + ACI shield": ("P", "tab:orange"),
    "PPO + normalized ACI shield": ("*", "tab:red"),
}
TRAFFIC = ["nominal", "severe"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--tag", default="_nominal-mild-severe_shield")
    p.add_argument("--out", default="docs/assets/summary.png")
    return p.parse_args()


def main():
    args = parse_args()
    scenarios = ["merge", "intersection"]
    fig, axes = plt.subplots(len(scenarios), len(TRAFFIC), figsize=(10, 8), sharex=True, sharey=True)
    for row, scenario in enumerate(scenarios):
        summary = json.loads((Path(args.runs) / scenario / f"benchmark{args.tag}.json").read_text())["summary"]
        for col, traffic in enumerate(TRAFFIC):
            ax = axes[row, col]
            for policy, (marker, color) in STYLE.items():
                s = summary.get(f"{traffic}/{policy}")
                if s is None:
                    continue
                (done, _, done_ci), (coll, _, coll_ci) = s["completion_rate"], s["collision_rate"]
                ax.errorbar(done, coll, xerr=done_ci, yerr=coll_ci, fmt=marker, color=color,
                            ms=11 if marker == "*" else 8, capsize=3, label=policy)
            ax.set_title(f"{scenario}, {traffic} traffic")
            ax.grid(alpha=0.3)
            if row == len(scenarios) - 1:
                ax.set_xlabel("completion rate (higher is better)")
            if col == 0:
                ax.set_ylabel("collision rate (lower is better)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Safety vs efficiency (mean ± 95% CI over seeds; bottom-right is best)")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
