"""Multi-seed benchmark: PPO vs rule-based vs reference policies.

Reports mean ± 95% confidence half-width over training seeds (t-distribution). Policies are
trained on nominal traffic and evaluated on every requested shift level.

Usage:
    python scripts/benchmark.py --scenario intersection --seeds 0 1 2 3 4
    python scripts/benchmark.py --scenario merge --reuse      # evaluate saved models, skip training
    python scripts/benchmark.py --reuse --shifts nominal mild severe
    python scripts/benchmark.py --reuse --shifts nominal severe --shield   # + shielded PPO
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats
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
SHIELDS = {  # label -> (mode, normalized tubes)
    "PPO + point shield": ("point", False),
    "PPO + split-CP shield": ("split", False),
    "PPO + ACI shield": ("aci", False),
    "PPO + normalized ACI shield": ("aci", True),
}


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
    p.add_argument("--config", default=None, help="Scenario YAML override (default: --scenario)")
    p.add_argument("--resume", action="store_true",
                   help="Reuse per-seed results cached by earlier runs (lets seeds run in parallel)")
    p.add_argument("--out", default="runs")
    return p.parse_args()


def get_model(cfg: dict, seed: int, timesteps: int, path: Path, reuse: bool) -> PPO:
    if reuse and path.with_suffix(".zip").exists():
        return PPO.load(path, device="cpu")
    model = train_ppo(cfg, total_timesteps=timesteps, seed=seed, verbose=0)
    model.save(path)
    return model


def mean_ci(values) -> tuple[float, float, float]:
    """Mean, sample std, and 95% confidence half-width (t-distribution over seeds)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0, 0.0
    std = float(v.std(ddof=1))
    return float(v.mean()), std, float(stats.t.ppf(0.975, len(v) - 1) * std / np.sqrt(len(v)))


def format_table(summary: dict) -> str:
    header = "| Traffic | Policy | Collision | Completion | Timeout | Avg speed (m/s) | Shield override |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for (shift, name), s in summary.items():
        cells = []
        for k in METRICS:
            mean, _, ci = s[k]
            pct = k.endswith("_rate")
            cells.append(f"{mean:.0%} ± {ci:.0%}" if pct else f"{mean:.2f} ± {ci:.2f}")
        lines.append(f"| {shift} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    args = parse_args()
    cfg = load_config(args.config or args.scenario)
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
    suffix = "_" + "-".join(args.shifts) + ("_shield" if args.shield else "") + args.model_tag

    for seed in args.seeds:
        cache = out_dir / "seeds" / f"benchmark{suffix}_seed{seed}.json"
        if args.resume and cache.exists():
            for key, m in json.loads(cache.read_text()).items():
                per_seed.setdefault(tuple(key.split("/", 1)), []).append(m)
            print(f"seed {seed}: loaded cached results", flush=True)
            continue
        seed_results = {}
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
                policies |= {label: SafetyShield(ppo, env, scenario, mode, args.out, normalized=norm)
                             for label, (mode, norm) in SHIELDS.items()}
            for name, policy in policies.items():
                m = evaluate(policy, env, scenario, n_eval, eval_seed)
                m["intervention_rate"] = getattr(policy, "intervention_rate", 0.0)
                per_seed.setdefault((shift, name), []).append(m)
                seed_results[f"{shift}/{name}"] = m
                print(f"seed {seed} | {shift:<8} | {name:<28} collision {m['collision_rate']:.0%}  "
                      f"completion {m['completion_rate']:.0%}  timeout {m['timeout_rate']:.0%}  "
                      f"override {m['intervention_rate']:.0%}", flush=True)
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(seed_results, indent=2))  # survives a crash in a later seed

    summary = {key: {k: mean_ci([r[k] for r in runs]) for k in METRICS}
               for key, runs in per_seed.items()}
    trained = "reused saved PPO models" if args.reuse else f"PPO {timesteps} steps"
    print(f"\n{cfg['env_id']} | {len(args.seeds)} seeds x {n_eval} episodes | {trained} | "
          f"mean ± 95% CI over seeds\n")
    print(format_table(summary))

    with open(out_dir / f"benchmark{suffix}.json", "w") as f:
        json.dump({"seeds": args.seeds, "timesteps": timesteps, "eval_episodes": n_eval,
                   "summary": {f"{s}/{n}": v for (s, n), v in summary.items()},
                   "per_seed": {f"{s}/{n}": v for (s, n), v in per_seed.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
