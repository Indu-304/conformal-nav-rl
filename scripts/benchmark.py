"""Multi-seed benchmark: PPO vs rule-based vs reference policies, reported as mean ± std over seeds.

Policies are trained on nominal traffic and evaluated on every requested shift level.

Usage:
    python scripts/benchmark.py --scenario intersection --seeds 0 1 2
    python scripts/benchmark.py --scenario merge --reuse      # evaluate saved models, skip training
    python scripts/benchmark.py --reuse --shifts nominal mild severe
    python scripts/benchmark.py --reuse --shifts nominal severe --shield   # + shielded PPO
"""

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from conformal_nav.config import load_config
from conformal_nav.envs import make_env
from conformal_nav.evaluation import evaluate
from conformal_nav.policies import make_rule_policy
from conformal_nav.shield import SafetyShield
from conformal_nav.training import train_ppo
from conformal_nav.trajectories import TrajectoryRecorder

METRICS = ["collision_rate", "completion_rate", "timeout_rate", "avg_speed", "intervention_rate"]
# Constant reference policies: the two extremes of the safety/efficiency trade-off.
REFERENCE = {"intersection": ("always FASTER", 2), "merge": ("always IDLE", 1)}
SHIELDS = {"point": "PPO + point shield", "split": "PPO + split-CP shield", "aci": "PPO + ACI shield"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="intersection", choices=["intersection", "merge"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--reuse", action="store_true", help="Load saved PPO models when available")
    p.add_argument("--shifts", nargs="+", default=["nominal"], help="Levels from configs/shifts.yaml")
    p.add_argument("--shield", action="store_true", help="Also evaluate PPO with safety shields")
    p.add_argument("--model-tag", default="", help="Suffix for model files, e.g. _60k")
    p.add_argument("--out", default="runs")
    return p.parse_args()


def get_model(cfg: dict, seed: int, timesteps: int, path: Path, reuse: bool) -> PPO:
    if reuse and path.with_suffix(".zip").exists():
        return PPO.load(path, device="cpu")
    model = train_ppo(cfg, total_timesteps=timesteps, seed=seed, verbose=0)
    model.save(path)
    return model


def format_table(summary: dict) -> str:
    header = "| Traffic | Policy | Collision | Completion | Timeout | Avg speed (m/s) | Shield override |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for (shift, name), stats in summary.items():
        cells = []
        for k in METRICS:
            mean, std = stats[k]
            pct = k.endswith("_rate")
            cells.append(f"{mean:.0%} ± {std:.0%}" if pct else f"{mean:.2f} ± {std:.2f}")
        lines.append(f"| {shift} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    args = parse_args()
    cfg = load_config(args.scenario)
    scenario = cfg["scenario"]
    timesteps = args.timesteps or cfg["train"]["total_timesteps"]
    n_eval = args.eval_episodes or cfg["eval"]["n_episodes"]
    out_dir = Path(args.out) / scenario
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_every = load_config("predictor")["sample_every"]
    # The recorder only logs vehicle states; it doesn't change the dynamics of any policy.
    envs = {s: TrajectoryRecorder(make_env(cfg, shift=s), sample_every) for s in args.shifts}
    ref_name, ref_action = REFERENCE[scenario]
    per_seed: dict[tuple[str, str], list[dict]] = {}

    for seed in args.seeds:
        model = get_model(cfg, seed, timesteps, out_dir / f"ppo_seed{seed}{args.model_tag}", args.reuse)
        # Non-overlapping episode blocks per seed, so the std reflects different traffic.
        eval_seed = cfg["eval"]["seed_offset"] + seed * n_eval
        for shift, env in envs.items():
            ppo = lambda o, m=model: int(m.predict(o, deterministic=True)[0])  # noqa: E731
            policies = {
                ref_name: lambda o: ref_action,
                "Rule-based": make_rule_policy(env, scenario),
                "PPO": ppo,
            }
            if args.shield:
                policies |= {label: SafetyShield(ppo, env, scenario, mode, args.out)
                             for mode, label in SHIELDS.items()}
            for name, policy in policies.items():
                m = evaluate(policy, env, scenario, n_eval, eval_seed)
                m["intervention_rate"] = getattr(policy, "intervention_rate", 0.0)
                per_seed.setdefault((shift, name), []).append(m)
                print(f"seed {seed} | {shift:<8} | {name:<22} collision {m['collision_rate']:.0%}  "
                      f"completion {m['completion_rate']:.0%}  timeout {m['timeout_rate']:.0%}  "
                      f"override {m['intervention_rate']:.0%}", flush=True)

    summary = {
        key: {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
              for k in METRICS}
        for key, runs in per_seed.items()
    }
    trained = "reused saved PPO models" if args.reuse else f"PPO {timesteps} steps"
    print(f"\n{cfg['env_id']} | {len(args.seeds)} seeds x {n_eval} episodes | {trained}\n")
    print(format_table(summary))

    suffix = "_" + "-".join(args.shifts) + ("_shield" if args.shield else "") + args.model_tag
    with open(out_dir / f"benchmark{suffix}.json", "w") as f:
        json.dump({"seeds": args.seeds, "timesteps": timesteps, "eval_episodes": n_eval,
                   "summary": {f"{s}/{n}": v for (s, n), v in summary.items()},
                   "per_seed": {f"{s}/{n}": v for (s, n), v in per_seed.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
