# conformal-nav-rl

[![tests](https://github.com/Indu-304/conformal-nav-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/Indu-304/conformal-nav-rl/actions/workflows/tests.yml)

Safe reinforcement learning for autonomous driving at unsignalized intersections and highway merges,
built on [`highway-env`](https://github.com/Farama-Foundation/HighwayEnv) and
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

The project studies how learned driving policies trade off safety and efficiency, and how
uncertainty-aware safety filtering based on conformal prediction can reduce collisions without
making the agent freeze.

**Key results** (3 seeds × 100 episodes per setting):

- **Shifted traffic breaks learned and hand-written policies.** When surrounding drivers become
  aggressive, PPO's merge collision rate rises from 6% to 42%, and the rule-based intersection
  policy's from 6% to 43%.
- **Adaptive conformal prediction keeps its guarantee under shift.** A fixed split-conformal
  margin drops to 84% coverage on severe traffic. Adaptive Conformal Inference (ACI) holds the
  90% target by widening the margin online.
- **A conformal safety shield fixes the merge.** Under severe shift, collisions fall from 42%
  (PPO) to 30% (point forecasts), 20% (split conformal) and **13% (ACI)**, while completed
  merges *rise* from 58% to 83%.
- **A one-step shield is not enough at intersections.** Conformal margins cut collisions but
  freeze the car in dense crossing traffic. A forecast-only shield is the best trade-off there,
  and multi-step planning is the open problem.

![PPO vs PPO + ACI shield on the merge under severe traffic shift](docs/assets/merge_severe_aci.gif)

*Merge under severe traffic shift, same traffic in both panels. **Top:** plain PPO rear-ends a
braking leader. **Bottom:** PPO with the adaptive conformal shield. Orange boxes are the
conformal tubes around each vehicle's GRU forecast at 0.4 s, 1.2 s and 2.0 s. Blue dots are the
ego's planned path. The banner shows when the shield overrides the policy.*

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
python scripts/train_predictor.py --scenario intersection          # trajectory dataset + GRU
python scripts/calibrate.py --scenario intersection                # conformal calibration
python scripts/conformal_analysis.py --scenario intersection       # gamma sweep + coverage plot
python scripts/benchmark.py --scenario merge --reuse --shifts nominal severe --shield
python scripts/make_replay.py --scenario merge --shift severe --mode aci   # side-by-side GIF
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

## Trajectory prediction

A small GRU forecasts each nearby vehicle's position 0.4–2.0 s ahead from its last 0.8 s of
motion. Trajectories are sampled at 5 Hz inside the 15 Hz physics loop. Each sample is
expressed in the vehicle's own frame (origin at the vehicle, heading along +x), so one model
covers every approach direction. The predictor is trained on nominal traffic only. Data comes
from rule-based rollouts with 20% random ego actions, restricted to vehicles within 60 m of the
ego.

Displacement error in metres on held-out episodes. ADE is the average over all horizons; FDE is
the error at 2.0 s.

| Scenario | Traffic | Constant velocity FDE | GRU ADE | GRU FDE | GRU FDE 90th pct |
|---|---|---|---|---|---|
| Intersection | nominal | 1.68 | 0.61 | 1.29 | 3.67 |
| Intersection | mild | 1.79 | 0.68 | 1.41 | 4.27 |
| Intersection | severe | 2.12 | 0.82 | 1.69 | 5.31 |
| Merge | nominal | 1.88 | 0.82 | 1.58 | 5.30 |
| Merge | mild | 1.90 | 0.85 | 1.64 | 5.07 |
| Merge | severe | 2.21 | 0.99 | 1.93 | 5.44 |

The GRU beats constant-velocity extrapolation everywhere. At the intersection it cuts the
90th-percentile error from 6.04 m to 3.67 m, because it learns that vehicles slow down and turn
through the junction. Under shifted traffic, errors grow: the intersection's 90th-percentile
error rises by 45%. A safety margin calibrated on nominal traffic will therefore be too small
exactly when traffic becomes aggressive.

## Conformal calibration

Each forecast is wrapped in a box-shaped tube aligned with the vehicle's heading. The
half-widths at horizon *k* are *q* times the typical along-track and cross-track GRU error at *k*,
measured on training data. Speed uncertainty and steering uncertainty differ, so they are sized
separately. A prediction counts as covered only if the vehicle's entire 2 s future stays inside
the tube.

- **Split conformal.** *q* is the finite-sample (1 − α) quantile of tube scores on a held-out
  nominal calibration set. If test data looks like calibration data (exchangeability), coverage
  is at least 1 − α, whatever the quality of the predictor.
- **Adaptive Conformal Inference** ([Gibbs & Candès, 2021](https://arxiv.org/abs/2106.00170)).
  Exchangeability breaks under traffic shift. ACI adjusts its working level online: after each
  outcome, $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{miss}_t)$, so misses widen the tube and
  hits slowly tighten it. Outcomes are only revealed 2 s after the prediction, as they would be
  online.

Coverage of the true 2 s trajectory, with α = 0.1 (target 90%) and γ = 0.005. Tube sizes are
along-track × cross-track half-widths at 2 s:

| Scenario | Traffic | Split conformal coverage | Split tube at 2 s | ACI coverage | ACI mean tube at 2 s |
|---|---|---|---|---|---|
| Intersection | nominal | 90.7% | 5.9 × 4.6 m | 90.0% | 6.0 × 4.7 m |
| Intersection | mild | 87.8% | 5.9 × 4.6 m | 90.0% | 7.4 × 5.8 m |
| Intersection | severe | **83.9%** | 5.9 × 4.6 m | **90.0%** | 8.4 × 6.7 m |
| Merge | nominal | 89.8% | 6.8 × 5.0 m | 90.0% | 7.2 × 5.3 m |
| Merge | mild | 89.1% | 6.8 × 5.0 m | 90.0% | 7.4 × 5.4 m |
| Merge | severe | **86.3%** | 6.8 × 5.0 m | **89.9%** | 8.6 × 6.2 m |

Split conformal is well calibrated on nominal traffic but under-covers once drivers become
aggressive. At the severe intersection, misses rise from 10% to 16%. ACI keeps coverage at 90%
under every shift by widening the tube, by 44% along-track at the severe intersection. That
widened tube is the safety margin the shield uses.

![Rolling coverage when traffic shifts from nominal to severe](docs/assets/coverage_intersection.png)

The test stream above is nominal episodes followed by severe ones, replayed in time order. When
traffic turns severe, the fixed tube's rolling coverage falls to 75–85%. ACI widens its tube
(bottom panel) and returns to the target. The spikes in the lower panel are a known ACI
behaviour: after a burst of misses, α<sub>t</sub> drops below 0 and the tube jumps to the
largest calibration score until hits bring it back.

**Step size γ** (`scripts/conformal_analysis.py`). Worst-window coverage is the minimum over any
1,000 consecutive predictions; it exposes stretches that the average hides.

| γ | Intersection: severe coverage / worst window / mean q | Merge: severe coverage / worst window / mean q |
|---|---|---|
| split CP | 83.9% / 75.1% / 6.15 | 86.3% / 79.1% / 6.18 |
| 0.001 | 89.9% / 83.5% / 6.90 | 89.8% / 84.4% / 6.86 |
| **0.005** | 90.0% / 85.4% / 7.44 | 90.0% / 86.3% / 7.13 |
| 0.02 | 90.0% / 85.5% / 12.97 | 90.0% / 87.3% / 9.96 |

Smaller γ adapts too slowly, so its worst windows are lower. Larger γ barely improves the
worst window but inflates the tube by up to 75%. γ = 0.005 is the knee of that trade-off.

## Safety shield

The shield wraps the PPO policy. At every decision (1 Hz) it does the following:

1. **Forecast.** For each vehicle within 60 m, the GRU forecasts the next 2 s from the vehicle's
   live 5 Hz history. Each forecast is wrapped in a box tube aligned with the vehicle's heading.
   The tube is calibrated separately along-track and cross-track, because cross-track
   uncertainty is much smaller and a round tube would flag every car in the adjacent lane.
2. **Check.** The ego's path under the proposed action is rolled out with highway-env's own
   speed controller along the ego's route. The action is unsafe if the ego footprint overlaps
   any tube at any horizon.
3. **Fall back.** If the proposed action is unsafe, the shield tries `IDLE`, then `SLOWER`,
   then `BRAKE`. `BRAKE` is an emergency action outside the policy's action set that cuts the
   target speed by 6 m/s per decision (about 5 m/s²). This matters on the merge, where the
   policy's slowest discrete speed is still 20 m/s. If no candidate is fully safe, the shield
   takes the one that stays clear longest.

Three shield variants differ only in the tube size:

| Variant | Tube |
|---|---|
| Point shield | none: the GRU forecast plus the vehicle footprint |
| Split-CP shield | fixed split-conformal tube from nominal calibration |
| ACI shield | adaptive tube, updated online as each forecast's 2 s outcome is observed |

Results: mean ± std over 3 seeds × 100 episodes, same PPO models as above. Override is the
fraction of decisions where the shield replaced the policy's action.

**Merge**

| Traffic | Policy | Collision | Completion | Timeout | Avg speed (m/s) | Override |
|---|---|---|---|---|---|---|
| nominal | Rule-based | 21% ± 5% | 79% ± 5% | 0% | 21.66 | – |
| nominal | PPO | 6% ± 3% | 94% ± 3% | 0% | 20.40 | – |
| nominal | PPO + point shield | 1% ± 0% | 99% ± 0% | 0% | 20.18 | 2% |
| nominal | PPO + split-CP shield | **0%** | **100%** | 0% | 19.41 | 13% |
| nominal | PPO + ACI shield | **0%** | **100%** | 0% | 19.34 | 19% |
| mild | Rule-based | 15% ± 3% | 85% ± 3% | 0% | 21.56 | – |
| mild | PPO | 17% ± 1% | 83% ± 1% | 0% | 20.34 | – |
| mild | PPO + point shield | 6% ± 1% | 94% ± 1% | 0% | 20.22 | 2% |
| mild | PPO + split-CP shield | **2% ± 2%** | 97% ± 2% | 0% | 19.64 | 8% |
| mild | PPO + ACI shield | **2% ± 2%** | **98% ± 1%** | 1% | 19.42 | 19% |
| severe | Rule-based | 47% ± 1% | 53% ± 1% | 0% | 21.48 | – |
| severe | PPO | 42% ± 2% | 58% ± 2% | 0% | 20.27 | – |
| severe | PPO + point shield | 30% ± 1% | 70% ± 1% | 0% | 19.77 | 7% |
| severe | PPO + split-CP shield | 20% ± 2% | 78% ± 1% | 2% | 19.10 | 13% |
| severe | PPO + ACI shield | **13% ± 1%** | **83% ± 3%** | 3% | 18.70 | 32% |

**Intersection**

| Traffic | Policy | Collision | Completion | Timeout | Avg speed (m/s) | Override |
|---|---|---|---|---|---|---|
| nominal | Rule-based | 6% ± 1% | 39% ± 2% | 54% ± 2% | 3.14 | – |
| nominal | PPO | 49% ± 6% | 51% ± 6% | 0% | 8.60 | – |
| nominal | PPO + point shield | 25% ± 1% | **61% ± 2%** | 14% | 6.49 | 23% |
| nominal | PPO + split-CP shield | 18% ± 3% | 28% ± 1% | 54% | 3.46 | 59% |
| nominal | PPO + ACI shield | 20% ± 4% | 29% ± 3% | 51% | 3.59 | 59% |
| mild | Rule-based | 20% ± 3% | 39% ± 1% | 41% | 3.13 | – |
| mild | PPO | 51% ± 5% | 49% ± 5% | 0% | 8.58 | – |
| mild | PPO + point shield | 37% ± 2% | **58% ± 3%** | 6% | 6.56 | 24% |
| mild | PPO + split-CP shield | 33% ± 4% | 28% ± 1% | 40% | 3.54 | 59% |
| mild | PPO + ACI shield | 34% ± 1% | 22% ± 4% | 44% | 3.36 | 62% |
| severe | Rule-based | 43% ± 1% | 36% ± 0% | 21% | 3.21 | – |
| severe | PPO | 53% ± 4% | 47% ± 4% | 0% | 8.59 | – |
| severe | PPO + point shield | 46% ± 4% | 49% ± 1% | 5% | 6.40 | 27% |
| severe | PPO + split-CP shield | 52% ± 3% | 25% ± 5% | 22% | 3.75 | 53% |
| severe | PPO + ACI shield | 55% ± 2% | 18% ± 2% | 27% | 3.13 | 63% |

**Findings**

- **Merge: uncertainty-aware margins pay off, and adaptive ones most of all.** Under severe
  traffic, collisions fall monotonically from 42% (PPO) to 30% (point), 20% (split) and 13% (ACI),
  while completion *rises* from 58% to 83% at a cost of about 1.5 m/s average speed. On nominal
  traffic, both conformal shields eliminate collisions entirely. ACI earns its advantage under
  shift by overriding more often (32% vs 13%) as its tube widens.
- **Intersection: a point-forecast shield is the best trade-off; conformal tubes freeze.** The
  point shield halves nominal collisions (49% → 25%) and raises completion to 61%, beating both
  PPO and the rule-based policy on completion. Conformal tubes cut collisions a little further
  (18–20%) but override 59% of decisions and time out in over half of the episodes. Dense,
  crossing, non-yielding traffic leaves almost no gap that clears a 2 s tube with metres of
  margin. Under severe shift, no shield helps: wider tubes make the ego hesitate at the entry
  and get caught in the junction.
- **Limitation.** The shield checks one 2 s step ahead with a fixed fallback order. It cannot
  plan multi-step maneuvers such as committing to clear the junction. At intersections, a
  conformal margin needs a planner that reasons about gaps over time, not just a per-step action
  filter. This is the main open direction.
- **Ablation: a planning backup controller (Simplex architecture).** Handing control to the
  rule-based gap-acceptance policy, which stops *before* the junction, does not escape the
  trade-off. This was tested on the intersection with a single PPO seed and 60 episodes. If the
  backup's action must still pass the tube check, ACI-shield collisions fall slightly (20% →
  17%) and completion rises (30% → 37%). If the backup is trusted outright, freezing drops
  (completion 52%) but collisions rise (25%), because the rule itself fails under aggressive
  traffic. The option is available as `SafetyShield(..., backup=..., trust_backup=...)` and
  shown in notebook 05.

**Robustness: 2\u00d7 longer PPO training.** The full shield benchmark was repeated with PPO trained
for 60k steps instead of 30k (3 seeds \u00d7 100 episodes, `--model-tag _60k`). Collision /
completion:

| Scenario, traffic | PPO | + point | + split-CP | + ACI |
|---|---|---|---|---|
| Merge, nominal | 5% / 95% | 1% / 99% | 0% / 100% | 0% / 99% |
| Merge, severe | 38% / 62% | 26% / 74% | 18% / 78% | **12% / 84%** |
| Intersection, nominal | 49% / 51% | 28% / 56% | 22% / 24% | 22% / 26% |
| Intersection, severe | 54% / 46% | 47% / 46% | 53% / 25% | 56% / 16% |

Every conclusion holds. On the merge, the ordering point > split > ACI is unchanged. At the
intersection, PPO still converges to always accelerating, which confirms that its reckless
policy comes from the reward and not from undertraining.

## Project structure

```
configs/            scenario, environment and PPO hyperparameters (YAML)
src/conformal_nav/
  conformal.py      split conformal and Adaptive Conformal Inference
  envs.py           environment factory and per-scenario success checks
  evaluation.py     policy-agnostic evaluation loop and metrics
  policies.py       rule-based baselines
  predictor.py      GRU trajectory predictor and constant-velocity baseline
  shield.py         prediction-based safety shield (point / split conformal / ACI margins)
  shifts.py         traffic distribution shift wrapper
  training.py       PPO training with optional live demo callback
  trajectories.py   sub-step trajectory recording and prediction samples
  viz.py            episode recording to GIF
scripts/            command-line entry points
notebooks/          walkthroughs: 01 baselines, 02 traffic shift, 03 trajectory prediction,
                    04 conformal calibration, 05 shielded driving
tests/              pytest suite
.github/workflows/  CI: pytest on every push
```

## License

MIT
