"""Render a side-by-side replay GIF: PPO alone (top) vs PPO + safety shield (bottom).

Picks a traffic seed where plain PPO crashes and the shielded policy does not, so the GIF shows
the shield at work. The ACI shield is warmed up on a few episodes first, so its tube has already
adapted to the traffic level, as it would be after driving in that traffic for a while.

Usage:
    python scripts/make_replay.py --scenario merge --shift severe --mode aci
"""

import argparse
import copy
from pathlib import Path

from stable_baselines3 import PPO

from conformal_nav.config import load_config
from conformal_nav.envs import make_env
from conformal_nav.evaluation import evaluate, run_episode
from conformal_nav.shield import SafetyShield
from conformal_nav.trajectories import TrajectoryRecorder
from conformal_nav.viz import ShieldOverlay, add_label, outcome_label, record_episode, save_gif, stack_frames

# Wider/shorter viewport for the highway so the merge zone and the car ahead are both visible.
VIEW = {
    "merge": {"screen_width": 900, "screen_height": 220, "centering_position": [0.3, 0.5]},
    "intersection": {"screen_width": 520, "screen_height": 520},
}
LABELS = {"point": "point shield", "split": "split-CP shield", "aci": "ACI shield"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="merge", choices=["intersection", "merge"])
    p.add_argument("--shift", default="severe")
    p.add_argument("--mode", default="aci", choices=list(LABELS))
    p.add_argument("--normalized", action="store_true", help="Per-vehicle (normalized) conformal tubes")
    p.add_argument("--policy-seed", type=int, default=0)
    p.add_argument("--search-from", type=int, default=50_000)
    p.add_argument("--max-search", type=int, default=60)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--out", default="docs/assets")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.scenario)
    scenario, sample_every = cfg["scenario"], load_config("predictor")["sample_every"]
    model = PPO.load(f"runs/{scenario}/ppo_seed{args.policy_seed}", device="cpu")
    ppo = lambda o: int(model.predict(o, deterministic=True)[0])  # noqa: E731

    def recorder_env(render: bool) -> TrajectoryRecorder:
        c = copy.deepcopy(cfg)
        if render:
            c["env_config"].update(VIEW[scenario])
        env = make_env(c, render_mode="rgb_array" if render else None, shift=args.shift)
        return TrajectoryRecorder(env, sample_every)

    label = ("normalized " if args.normalized else "") + LABELS[args.mode]
    env = recorder_env(render=False)
    shield = SafetyShield(ppo, env, scenario, args.mode, normalized=args.normalized)
    evaluate(shield, env, scenario, args.warmup, seed=args.search_from - 1000)

    chosen = None
    for seed in range(args.search_from, args.search_from + args.max_search):
        alpha_t = shield.aci.alpha_t
        base = run_episode(ppo, env, scenario, seed)
        shielded = run_episode(shield, env, scenario, seed)
        shield.aci.alpha_t = alpha_t  # replay below must start from the same ACI state
        if base.collided and shielded.success:
            chosen = seed
            break
    if chosen is None:
        raise SystemExit("No contrasting seed found; try --max-search or another --shift.")
    print(f"seed {chosen}: PPO crashes, PPO + {label} completes")

    title = "PPO (no shield)"
    plain = record_episode(ppo, recorder_env(render=True), chosen,
                           overlay=lambda f, e: add_label(f, f"{title} | {outcome_label(e) or 'driving'}",
                                                          (230, 230, 230)))
    render_env = recorder_env(render=True)
    replay_shield = SafetyShield(ppo, render_env, scenario, args.mode, normalized=args.normalized)
    replay_shield.aci.alpha_t = shield.aci.alpha_t
    shielded = record_episode(replay_shield, render_env, chosen,
                              overlay=ShieldOverlay(replay_shield, f"PPO + {label}"))

    frames = stack_frames(plain, shielded)[::2]  # 15 Hz -> 7.5 Hz keeps the GIF small
    name = f"{scenario}_{args.shift}_{'n' if args.normalized else ''}{args.mode}.gif"
    path = save_gif(frames, Path(args.out) / name, fps=10)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
