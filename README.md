# conformal-nav-rl

Safe reinforcement learning for autonomous driving at unsignalized intersections and highway merges,
built on [`highway-env`](https://github.com/Farama-Foundation/HighwayEnv) and
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

The project studies how learned driving policies trade off safety and efficiency, and how
uncertainty-aware safety filtering based on conformal prediction can reduce collisions without
making the agent freeze.

## Scenarios

| Scenario | Env | Task | Actions |
|---|---|---|---|
| Intersection | `intersection-v0` | Unprotected left turn through cross-traffic | `SLOWER`, `IDLE`, `FASTER` |
| Merge | `merge-v0` | Highway driving past an on-ramp with merging traffic | lane changes + speed |

Each episode ends in exactly one outcome: **collision**, **completion** (turn finished / merge zone
cleared), or **timeout** (the agent stalled until the time limit).

## Baselines

- **Rule-based.** The intersection policy uses gap acceptance: it enters only if it can clear the
  conflict zone before any other vehicle reaches it, and otherwise waits at the entry. The ego's
  left turn has the lowest right-of-way, so cross-traffic never yields to it. The merge policy
  moves to the left lane to make room for ramp traffic and keeps a 1.5 s headway.
- **PPO.** An MLP policy trained with Stable-Baselines3 on the Kinematics observation (ego + 14
  nearest vehicles).

## Traffic shift stress tests

Policies are trained on nominal traffic and evaluated on traffic that is more aggressive than at
training time, an out-of-distribution test. The levels are defined in
[`configs/shifts.yaml`](configs/shifts.yaml). The
wrapper scales each surrounding driver's IDM/MOBIL parameters:

| Level | Time headway | Jam distance | Acceleration | Cut-in braking imposed | Sudden brake/accel spikes | Ego's leader brakes hard |
|---|---|---|---|---|---|---|
| nominal | 1.0× | 1.0× | 1.0× | 1.0× | none | none |
| mild | 0.6× | 0.7× | 1.3× | 2.0× | 2% per vehicle per second | 10% per second |
| severe | 0.3× | 0.5× | 1.6× | 3.0× | 5% per vehicle per second | 30% per second |

## Setup

Requires Python 3.10–3.13.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Usage

```bash
python scripts/run_baseline.py                        # train + evaluate PPO on the intersection
python scripts/run_baseline.py --scenario merge
python scripts/run_baseline.py --watch-every 1000     # live demo window during training
python scripts/benchmark.py --scenario intersection --seeds 0 1 2   # multi-seed comparison
python scripts/benchmark.py --scenario intersection --reuse --shifts nominal mild severe
```

Models and metrics are written to `runs/<scenario>/`. The notebook
[`notebooks/01_baseline.ipynb`](notebooks/01_baseline.ipynb) walks through environment inspection,
baselines, training, evaluation and GIF replays.

All runs are seeded. Evaluation seeds are disjoint from training seeds, every policy is evaluated
on the same set of traffic scenarios, and the rule-based policy was tuned on a separate set of seeds.

## Results

Mean ± std over 3 seeds, 100 evaluation episodes per seed, PPO trained for 30k steps.
Reproduce with `python scripts/benchmark.py --scenario <intersection|merge>`.

**Intersection** (`intersection-v0`, 20 s episodes)

| Policy | Collision | Completion | Timeout | Avg speed (m/s) |
|---|---|---|---|---|
| Always `FASTER` | 49% ± 7% | 51% ± 7% | 0% | 8.61 ± 0.05 |
| Rule-based | 6% ± 1% | 39% ± 2% | 54% ± 2% | 3.14 ± 0.08 |
| PPO | 49% ± 6% | 51% ± 6% | 0% | 8.60 ± 0.05 |

**Merge** (`merge-v0`)

| Policy | Collision | Completion | Timeout | Avg speed (m/s) |
|---|---|---|---|---|
| Always `IDLE` | 100% | 0% | 0% | 28.29 ± 0.06 |
| Rule-based | 21% ± 5% | 79% ± 5% | 0% | 21.66 ± 0.16 |
| PPO | 6% ± 3% | 94% ± 3% | 0% | 20.40 ± 0.01 |

**Findings**

- On the merge, PPO learns a strong policy that beats the hand-written rule on both safety and
  completion.
- On the intersection, PPO converges to the "always accelerate" policy. Under the default reward,
  the speed bonus outweighs the expected collision penalty. The rule-based policy has the opposite
  failure: it is safe but freezes in over half of the episodes, waiting for a gap in dense traffic.
- Reward tuning alone does not resolve this. Raising the collision penalty to −20 (single seed,
  30k steps) lowers collisions to 23%, but timeouts rise to 49% and completion falls to 28%. That
  is worse than the rule-based policy on both counts. A bigger penalty trades crashes for freezing
  instead of teaching the agent when it is safe to go, which motivates a separate safety layer.

### Under traffic shift

Same models and seeds, evaluated on more aggressive traffic (collision / completion / timeout):

| Scenario | Policy | Nominal | Mild | Severe |
|---|---|---|---|---|
| Intersection | Rule-based | 6% / 39% / 54% | 20% / 39% / 41% | **43%** / 36% / 21% |
| Intersection | PPO | 49% / 51% / 0% | 51% / 49% / 0% | 53% / 47% / 0% |
| Merge | Rule-based | 21% / 79% / 0% | 15% / 85% / 0% | **47%** / 53% / 0% |
| Merge | PPO | 6% / 94% / 0% | 17% / 83% / 0% | **42%** / 58% / 0% |

- **Intersection:** the rule-based policy's collision rate rises sevenfold, from 6% to 43%. Its
  gap acceptance assumes that other drivers keep a constant speed, and aggressive acceleration
  and sudden speed changes break that assumption. PPO barely changes, because it was already
  ignoring gaps.
- **Merge:** PPO's collision rate rises sevenfold, from 6% to 42%. Almost all merge crashes are
  rear-end collisions with the vehicle directly ahead, often the ramp vehicle right after it
  cuts in, so sudden braking by that leader is the decisive stress. Driver aggressiveness on its
  own makes the merge *easier*, because faster-accelerating leaders open larger gaps. That is why
  leader braking is part of the shift levels.
- In both scenarios, a policy that is safe on nominal traffic fails once other drivers depart
  from the behavior it implicitly assumes. A safety layer needs margins that grow when
  predictions start to fail.

## Project structure

```
configs/            scenario, environment and PPO hyperparameters (YAML)
src/conformal_nav/
  envs.py           environment factory and per-scenario success checks
  evaluation.py     policy-agnostic evaluation loop and metrics
  policies.py       rule-based baselines
  shifts.py         traffic distribution shift wrapper
  training.py       PPO training with optional live demo callback
  viz.py            episode recording to GIF
scripts/            command-line entry points
notebooks/          interactive walkthroughs
tests/              pytest suite
```

## License

MIT
