# Temporal Evasion Under Memory-Based Exclusion

**Reproducible research release | Version 1.0.0 | 20 December 2026**

This package accompanies the 15-page research manuscript:

> **Temporal Evasion Under Memory-Based Exclusion: Greedy Scheduling Benchmarks and Independent Q-Learning in the Diner's Dilemma**

The study examines a repeated cost-sharing social dilemma in which active agents receive noisy individual monitoring flags, accumulate leaky suspicion scores, and are temporarily excluded when a score crosses a threshold. It separates four related investigations: (A) stationary stochastic defection, (B) single-agent Q-learning against a deterministic memory constraint, (C) independent Q-learners sharing a bill, and (S) a temporal-order replay control.

## Main contribution and scope

The bounded contribution is a model-specific computational study combining:

1. A repeated N-person equal-cost game with noisy individual monitoring, leaky memory and fixed-duration exclusion.
2. A finite-horizon proposition showing that an earliest-feasible schedule maximises the number of defections that remain below a deterministic leaky threshold.
3. Multi-seed tests of whether tabular Q-learning rediscovers that scheduling benchmark.
4. A same-action-count shuffle replay testing whether temporal ordering changes noisy detector-crossing incidence.

The paper does **not** claim to have invented social exclusion, on-off evasion, EWMA monitoring, greedy scheduling, or reinforcement learning. The current agents do not lie about their actions: they choose when to take genuine high-cost actions. The multi-agent monitor is individual and automatic, not a group vote. The proposition is specific to the deterministic no-crossing problem; no optimality is claimed under noisy detection or the full multi-agent reward process.

## Repository layout

```text
paper/       PDF manuscript
src/         Original supplied pilot, reproducible experiment runner,
             analytical benchmark, figure generator
data/        Replicate-level CSV outputs and experiment configuration
figures/     Figures used in the manuscript and supplementary diagrams
tests/       Exhaustive checks of the deterministic benchmark
docs/        Data dictionary, scope
```

## Reproduce the experiments

Python 3.10+ is recommended. The package was assembled and tested in Python 3.13.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Re-run the full paper experiment suite
python src/run_experiments.py

# Check the finite-horizon scheduling benchmark
python -m pytest -q tests

```

The full run regenerates the CSV outputs and figures. The supplied pilot is preserved unchanged as `src/diner_pilot.py`; the experiment runner imports it and adds multi-seed replication, a holdout selection procedure for Experiment A, all-cooperator false-exclusion calibration, and seed-level aggregation for the shuffle control.

For a short pipeline smoke test (not for reporting research results):

```bash
python src/run_experiments.py \\
  --a-seeds 4 --b-seeds 1 --c-seeds 1 --cal-seeds 2 \\
  --a-steps 1000 --b-steps 5000 --c-steps 3000 \\
  --c-eval 1000 --cal-steps 1000 --shuffle-reps 2
```

Short smoke tests may not generate sufficiently long non-constant action sequences for the shuffle replay. The runner warns and writes empty shuffle outputs instead of failing.

## Experiments and replication settings

| Experiment | Purpose | Default replication |
|---|---|---|
| A | Fixed stochastic defection probabilities under noisy monitoring and exclusion | 10 seeds; first 5 select a frequency, last 5 evaluate; 20,000 rounds per candidate |
| B | Single-agent Q-learning against a noiseless leaky threshold | 5 seeds for each of 5 parameter pairs; 250,000 training steps; 50,000 evaluation periods |
| C | Five independent learners sharing a cost pool | 5 seeds for each of 7 thresholds; 80,000 training and 20,000 evaluation rounds |
| Calibration | All-cooperator false-exclusion incidence | 10 seeds per threshold; 50,000 rounds |
| Shuffle | Learned order versus random permutation with the same action count | 5 training seeds; agents averaged within seed; 20 paired noisy replays per sequence |

Confidence intervals are two-sided 95% Student-t intervals across independent random seeds. In the shuffle experiment, five agents within a training run are averaged first; they are not treated as five independent training replicates.

## Important interpretation cautions

- Experiment A searches a finite grid of fixed stochastic defection probabilities; it is not a learning experiment.
- Experiment B is one learner, not MARL. Its last-ten-actions state is a truncated observation of the full leaky score.
- Experiment C uses independent Q-learning in a shared payoff environment. Other agents' changing policies make each learner's environment non-stationary; no general convergence guarantee is claimed.
- `f_c = ((1-lambda)*theta-alpha)/(beta-alpha)` is a stationary-mean calibration that ignores threshold resets and first-passage behaviour. It is not an optimal policy.
- The prototype's action-reference-discordant exclusion counter is not a conventional false-positive rate. The paper reports a separate all-cooperator calibration for false-exclusion incidence.
- Shuffle replay reports threshold crossings per presented decision without exclusion censoring or group-payoff feedback. It is a temporal-order diagnostic, not realised exclusion probability or a counterfactual reward estimate.
- The paper does not establish a phase transition, a globally optimal noisy evasion strategy, or a unique welfare-maximising exclusion threshold.

## Files to inspect first

1. `paper/Temporal_Evasion_Memory_Based_Exclusion.pdf`
2. `docs/DATA_DICTIONARY.md`
3. `data/experiment_config.json`
4. `src/run_experiments.py`
