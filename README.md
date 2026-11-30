# conformal-nav-rl

[![tests](https://github.com/Indu-304/conformal-nav-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/Indu-304/conformal-nav-rl/actions/workflows/tests.yml)

Safe reinforcement learning for autonomous driving at unsignalized intersections and highway merges,
built on [`highway-env`](https://github.com/Farama-Foundation/HighwayEnv) and
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

The project studies how learned driving policies trade off safety and efficiency, and how
uncertainty-aware safety filtering based on conformal prediction can reduce collisions without
making the agent freeze.

## Key results

Mean ± 95% confidence interval over 5 training seeds × 100 evaluation episodes:

- **Shifted traffic breaks learned and hand-written policies.** When surrounding drivers become
  aggressive, PPO's merge collision rate rises from 6% to 41%, and the rule-based intersection
  policy's from 6% to 41%.
- **Adaptive conformal prediction keeps its guarantee under shift.** A fixed split-conformal
  margin drops to 84% coverage on severe traffic. Adaptive Conformal Inference (ACI) holds the
  90% target by widening the margin online.
- **Per-vehicle (normalized) conformal margins make the shield both safer and less
  conservative.** On the merge under severe shift, collisions fall from **41% ± 3%** (PPO) to
  28% (point forecasts), 20% (split conformal), 15% (ACI) and **5% ± 3% (normalized ACI)**.
  Completed merges *rise* from 59% to **91% ± 2%**.
- **At the intersection, one-step shielding has limits.** On nominal traffic, normalized ACI
  gives the lowest collision rate of any shield (15% ± 3%, vs 49% for PPO) at 45% completion.
  Under severe shift no shield helps: dense, non-yielding crossing traffic needs multi-step
  planning, which is the open problem.

![Collision vs completion for every setup](docs/assets/summary.png)

![PPO vs PPO + ACI shield on the merge under severe traffic shift](docs/assets/merge_severe_aci.gif)

*Merge under severe traffic shift, same traffic in both panels. **Top:** plain PPO rear-ends a
braking leader. **Bottom:** PPO with the adaptive conformal shield. Orange boxes are the
conformal tubes around each vehicle's GRU forecast at 0.4 s, 1.2 s and 2.0 s. Blue dots are the
ego's planned path. The banner shows when the shield overrides the policy.*

## How it works

1. **Policies.** PPO (Stable-Baselines3) and a hand-written rule-based policy drive in
   `highway-env`. Both are trained or tuned on nominal traffic.
2. **Stress tests.** A wrapper makes surrounding drivers more aggressive: shorter headways,
   harder acceleration and cut-ins, sudden braking.
3. **Trajectory prediction.** A GRU forecasts every nearby vehicle 0.4–2.0 s ahead. A second
   GRU predicts how wrong each forecast is likely to be.
4. **Conformal calibration.** Held-out forecast errors set a box-shaped tube around each
   forecast that contains the true trajectory 90% of the time. ACI widens or tightens it online
   as outcomes arrive.
5. **Safety shield.** Every second, the ego's path under the policy's action is checked against
   all tubes. If it overlaps one, the shield falls back to `IDLE`, `SLOWER` or an emergency
   `BRAKE`.

The notebooks in [`notebooks/`](notebooks/) walk through each step with plots.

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
python scripts/run_baseline.py                        # train + evaluate one PPO model
python scripts/run_baseline.py --scenario merge --watch-every 5000   # with live demo windows
python scripts/train_predictor.py --scenario merge    # trajectory dataset + GRU
python scripts/calibrate.py --scenario merge          # conformal + normalized conformal calibration
python scripts/conformal_analysis.py --scenario merge # gamma sweep + coverage plot
python scripts/benchmark.py --scenario merge --seeds 0 1 2 3 4 --shifts nominal mild severe --shield
python scripts/summary_figure.py                      # docs/assets/summary.png
python scripts/make_replay.py --scenario merge --shift severe --mode aci   # side-by-side GIF
```

`benchmark.py` caches each seed's results in `runs/<scenario>/seeds/`. With `--resume`, seeds
can run as parallel processes (`--seeds 3`) and a final call with all seeds combines them.
Models, datasets and metrics are written to `runs/`.

All runs are seeded. Evaluation seeds are disjoint from training seeds, every policy is evaluated
on the same set of traffic scenarios, and the rule-based policy was tuned on a separate set of seeds.

## Results

Mean ± 95% confidence interval over 5 training seeds (t-distribution), 100 evaluation episodes
per seed, PPO trained for 30k steps. Reproduce with
`python scripts/benchmark.py --scenario <intersection|merge> --seeds 0 1 2 3 4`.

**Intersection** (`intersection-v0`, 20 s episodes)

| Policy | Collision | Completion | Timeout | Avg speed (m/s) |
|---|---|---|---|---|
| Always `FASTER` | 49% ± 10% | 51% ± 10% | 0% | 8.62 |
| Rule-based | 6% ± 1% | 40% ± 6% | 54% ± 5% | 3.16 |
| PPO | 49% ± 10% | 51% ± 10% | 0% | 8.56 |

**Merge** (`merge-v0`)

| Policy | Collision | Completion | Timeout | Avg speed (m/s) |
|---|---|---|---|---|
| Always `IDLE` | 100% | 0% | 0% | 28.29 |
| Rule-based | 22% ± 7% | 78% ± 7% | 0% | 21.62 |
| PPO | 6% ± 4% | 94% ± 4% | 0% | 20.40 |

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
- Reward shaping and better observations did not change this either (single seed, 30k steps,
  evaluated on separate tuning seeds). Relative observations, a dense proximity penalty, and a
  proximity penalty plus a −10 collision penalty all converged to the same always-accelerate
  policy (61% collisions). Rushing ends episodes quickly, so per-step penalties accumulate over
  only a few steps. In this dense, non-yielding intersection, always accelerating is a robust
  attractor for PPO.

### Under traffic shift

Same models and seeds, evaluated on more aggressive traffic (collision / completion / timeout):

| Scenario | Policy | Nominal | Mild | Severe |
|---|---|---|---|---|
| Intersection | Rule-based | 6% / 40% / 54% | 20% / 40% / 40% | **41%** / 36% / 23% |
| Intersection | PPO | 49% / 51% / 0% | 50% / 50% / 0% | 54% / 46% / 0% |
| Merge | Rule-based | 22% / 78% / 0% | 15% / 85% / 0% | **47%** / 53% / 0% |
| Merge | PPO | 6% / 94% / 0% | 16% / 84% / 0% | **41%** / 59% / 0% |

- **Intersection:** the rule-based policy's collision rate rises sevenfold, from 6% to 41%. Its
  gap acceptance assumes that other drivers keep a constant speed, and aggressive acceleration
  and sudden speed changes break that assumption. PPO barely changes, because it was already
  ignoring gaps.
- **Merge:** PPO's collision rate rises sevenfold, from 6% to 41%. Almost all merge crashes are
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

### Normalized conformal: one tube size per vehicle

A single tube size for every vehicle is wasteful. Turning and lane-changing vehicles cause most
large errors, so straight-driving vehicles get tubes far wider than they need. A second GRU
predicts each forecast's expected absolute error σ̂ per horizon and axis. It is trained on the
mean model's training errors with a Laplace likelihood, whose optimum is b = E|e|. The score
becomes max |e| / σ̂ and the tube becomes q × σ̂. The coverage guarantee is unchanged, because
conformal prediction holds for any score function.

| Scenario | Traffic | Global split CP coverage / tube | Normalized split CP coverage / median tube | Normalized ACI coverage |
|---|---|---|---|---|
| Intersection | nominal | 90.7% / 5.9 × 4.6 m | 90.3% / ~4.0 × 3.2 m (mean) | 90.0% |
| Intersection | severe | 83.9% / 5.9 × 4.6 m | 84.8% | 90.0% |
| Merge | nominal | 89.8% / 6.8 × 5.0 m | 89.7% / ~4.2 × 2.8 m (mean) | 90.0% |
| Merge | severe | 86.3% / 6.8 × 5.0 m | **80.4%** | 89.9% |

On nominal traffic, normalized tubes are 30–40% smaller at the same coverage. Under shift, the
error model (trained on nominal traffic) underestimates errors, so the fixed normalized tube
under-covers the most (80.4% on the severe merge). Pairing it with ACI restores 90%, and that
combination is the best shield below.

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

The shield variants differ only in the tube size:

| Variant | Tube |
|---|---|
| Point shield | none: the GRU forecast plus the vehicle footprint |
| Split-CP shield | fixed split-conformal tube from nominal calibration, same for every vehicle |
| ACI shield | adaptive tube, updated online as each forecast's 2 s outcome is observed |
| Normalized ACI shield | adaptive tube scaled per vehicle by its predicted forecast error |

Results: mean ± 95% CI over 5 seeds × 100 episodes, same PPO models as above. Override is the
fraction of decisions where the shield replaced the policy's action.

**Merge**

| Traffic | Policy | Collision | Completion | Timeout | Avg speed (m/s) | Override |
|---|---|---|---|---|---|---|
| nominal | Rule-based | 22% ± 7% | 78% ± 7% | 0% | 21.62 | – |
| nominal | PPO | 6% ± 4% | 94% ± 4% | 0% | 20.40 | – |
| nominal | PPO + point shield | 1% ± 1% | 99% ± 1% | 0% | 20.21 | 2% |
| nominal | PPO + split-CP shield | **0%** | **100%** | 0% | 19.33 | 14% |
| nominal | PPO + ACI shield | **0%** | 99% ± 2% | 1% | 19.18 | 20% |
| nominal | PPO + normalized ACI shield | **0%** | 99% ± 2% | 1% | 18.41 | 18% |
| mild | Rule-based | 15% ± 4% | 85% ± 4% | 0% | 21.52 | – |
| mild | PPO | 16% ± 2% | 84% ± 2% | 0% | 20.34 | – |
| mild | PPO + point shield | 5% ± 1% | 95% ± 1% | 0% | 20.19 | 2% |
| mild | PPO + split-CP shield | 2% ± 2% | 98% ± 2% | 0% | 19.64 | 8% |
| mild | PPO + ACI shield | 2% ± 2% | 98% ± 1% | 1% | 19.33 | 19% |
| mild | PPO + normalized ACI shield | **0% ± 1%** | **99% ± 1%** | 1% | 18.41 | 19% |
| severe | Rule-based | 47% ± 1% | 53% ± 1% | 0% | 21.45 | – |
| severe | PPO | 41% ± 3% | 59% ± 3% | 0% | 20.28 | – |
| severe | PPO + point shield | 28% ± 3% | 72% ± 3% | 0% | 19.72 | 6% |
| severe | PPO + split-CP shield | 20% ± 2% | 79% ± 2% | 1% | 19.11 | 12% |
| severe | PPO + ACI shield | 15% ± 3% | 83% ± 3% | 2% | 18.75 | 31% |
| severe | PPO + normalized ACI shield | **5% ± 3%** | **91% ± 2%** | 4% | 16.97 | 31% |

**Intersection**

| Traffic | Policy | Collision | Completion | Timeout | Avg speed (m/s) | Override |
|---|---|---|---|---|---|---|
| nominal | Rule-based | 6% ± 1% | 40% ± 6% | 54% ± 5% | 3.16 | – |
| nominal | PPO | 49% ± 10% | 51% ± 10% | 0% | 8.56 | – |
| nominal | PPO + point shield | 25% ± 3% | **60% ± 4%** | 15% | 6.48 | 23% |
| nominal | PPO + split-CP shield | 16% ± 5% | 29% ± 7% | 55% | 3.46 | 58% |
| nominal | PPO + ACI shield | 19% ± 5% | 30% ± 7% | 51% | 3.55 | 58% |
| nominal | PPO + normalized ACI shield | **15% ± 3%** | 45% ± 7% | 40% | 4.28 | 49% |
| mild | Rule-based | 20% ± 5% | 40% ± 4% | 40% | 3.16 | – |
| mild | PPO | 50% ± 6% | 50% ± 6% | 0% | 8.55 | – |
| mild | PPO + point shield | 35% ± 6% | **57% ± 4%** | 8% | 6.49 | 25% |
| mild | PPO + split-CP shield | 31% ± 6% | 30% ± 6% | 40% | 3.58 | 57% |
| mild | PPO + ACI shield | 32% ± 3% | 24% ± 6% | 44% | 3.40 | 60% |
| mild | PPO + normalized ACI shield | 32% ± 4% | 35% ± 5% | 33% | 3.85 | 56% |
| severe | Rule-based | 41% ± 3% | 36% ± 5% | 23% | 3.21 | – |
| severe | PPO | 54% ± 5% | 46% ± 5% | 0% | 8.55 | – |
| severe | PPO + point shield | 44% ± 5% | **50% ± 4%** | 6% | 6.37 | 26% |
| severe | PPO + split-CP shield | 51% ± 5% | 27% ± 6% | 23% | 3.70 | 53% |
| severe | PPO + ACI shield | 54% ± 4% | 17% ± 2% | 29% | 3.11 | 62% |
| severe | PPO + normalized ACI shield | 53% ± 4% | 23% ± 5% | 24% | 3.39 | 60% |

**Findings**

- **Merge: the more uncertainty-aware the margin, the better on both axes.** Under severe
  traffic, collisions fall from 41% (PPO) to 28% (point), 20% (split), 15% (ACI) and **5%
  (normalized ACI)**. The 95% confidence intervals don't overlap. Completion *rises* from 59% to
  91%. The cost is about 3.3 m/s of average speed. Per-vehicle tubes help because they are tight
  around predictable vehicles (fewer false alarms) and wide around unpredictable ones (earlier
  real alarms).
- **Intersection: per-vehicle tubes reduce freezing, but a one-step shield stays limited.** On
  nominal traffic, normalized ACI has the lowest collision rate of any shield (15% vs 49% for PPO)
  and lifts completion from about 30% (global conformal tubes) to 45%. The point shield still has
  the highest completion (60%) at 25% collisions. Under severe shift no shield helps: the ego
  hesitates at the entry and gets caught in the junction.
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

**Robustness: 2× longer PPO training.** The full shield benchmark was repeated with PPO trained
for 60k steps instead of 30k (3 seeds × 100 episodes, `--model-tag _60k`). Collision /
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

**Other shield options tried** (`configs/shield.yaml`, merge severe, ACI shield):

- *Ignore followers* (`ignore_followers`): skipping vehicles behind the ego in its own lane
  gave mixed results (collisions 13% → 17% in one run), because rear vehicles matter during
  lane changes. It is off by default.
- *Harder emergency brake* (`brake_delta` 10 instead of 6 m/s per decision): collisions fall to
  about 2%, but timeouts rise. The default stays at 6.
- *Caveat:* after a burst of misses, the ACI level can saturate (α<sub>t</sub> ≤ 0). The tube
  then jumps to the largest calibration score, which for normalized scores can be very wide
  around individual vehicles until hits bring it back.

## Project structure

```
configs/            scenario, environment and PPO hyperparameters (YAML)
src/conformal_nav/
  conformal.py      split conformal, normalized scores and Adaptive Conformal Inference
  envs.py           environment factory, reward shaping and per-scenario success checks
  evaluation.py     policy-agnostic evaluation loop and metrics
  policies.py       rule-based baselines
  predictor.py      GRU trajectory predictor, per-vehicle error-scale GRU, constant-velocity baseline
  shield.py         prediction-based safety shield (point / split / ACI / normalized ACI margins)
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
