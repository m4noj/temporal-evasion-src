# Data dictionary

All CSV files are UTF-8 with a header row. Decimal values are stored as floating-point numbers. Random seeds are included wherever a replicate-level simulation is recorded.

## Experiment A

### `A_stationary_frequency_grid.csv`

| Field | Meaning |
|---|---|
| `seed` | Simulation random seed |
| `K` | Number of subsequent rounds excluded after a threshold crossing |
| `f` | Fixed probability of choosing the high-cost action while present |
| `reward` | Mean reward per offered dinner period, including exclusion penalties |
| `exclusion_rate` | Exclusion-trigger incidence per offered period |

### `A_holdout_summary.csv`

| Field | Meaning |
|---|---|
| `K` | Exclusion duration |
| `f_star_train` | Frequency selected using the first five seeds |
| `holdout_reward_mean` | Holdout mean reward at selected frequency |
| `holdout_reward_ci_low/high` | 95% t interval across five holdout seeds |
| `holdout_always_defect_reward` | Holdout reward for `f=1`, evaluated in the same noisy detector |
| `always_ci_low/high` | 95% t interval for always-defect reward |
| `holdout_exclusion_rate` | Selected-policy exclusion incidence |
| `exclusion_ci_low/high` | 95% t interval |
| `train_seeds`, `test_seeds` | Seed counts in selection and holdout partitions |

## Experiment B

### `B_q_learning_replicates.csv`

One row per (λ, θ, seed) training run. Includes configuration index, greedy benchmark rate, Q-learning defection rate, average reward, exclusion incidence and lag-1 action correlation.

### `B_q_learning_summary.csv`

Mean and 95% t interval for each Experiment B metric, grouped by (λ, θ). `n` is the number of independent learner-training seeds (default 5). `abs_rate_gap` is the absolute difference between mean Q-learning defection rate and the deterministic greedy benchmark rate.

## Experiment C

### `C_multiagent_replicates.csv`

One row per (θ, seed) group simulation:

- `mean_defection`: mean high-cost action rate across agents while present.
- `welfare`: aggregate reward divided by N × calendar evaluation rounds.
- `exclusions_per_dinner`: total exclusion triggers per group dinner round.
- `action_reference_discordant_exclusions`: prototype diagnostic based on comparison with a latent action-derived score; **not a conventional false-positive rate**.
- `mean_group_size`: mean number of present agents.
- `lag1`: mean within-agent lag-1 action correlation, where defined.

### `C_multiagent_summary.csv`

Mean and 95% t interval for the Experiment C variables, grouped by θ. `n` is the independent seed count.

### `C_action_sequences.csv`

One row per selected (θ, seed, agent) sequence, with the action sequence stored as a string of `0` and `1` characters. These sequences feed the shuffle replay.

## Honest-agent calibration

### `C_all_cooperate_calibration.csv`

One row per (θ, seed) simulation in which every agent always chooses the low-cost action. `false_exclusions` is the number of exclusion events and `active_agent_rounds` is the number of agent-periods in which the agent could act. `false_exclusion_incidence` is the ratio of these values.

### `C_all_cooperate_calibration_summary.csv`

Mean and 95% t interval for false-exclusion incidence, grouped by θ. An observed zero is not proof that the underlying rate is exactly zero.

## Temporal shuffle

### `S_shuffle_replicates.csv`

One row per (θ, training seed, agent) action-sequence replay. `learned_crossing_rate` and `shuffled_crossing_rate` count detector threshold crossings per presented decision. The shuffled sequence preserves the exact action count. Replay uses common random numbers, resets suspicion after a crossing, and does not apply exclusion censoring.

### `S_shuffle_seed_means.csv`

Five agents are averaged within each training seed. Each row is one independent training-seed mean. This file is the correct unit for confidence intervals.

### `S_shuffle_summary.csv`

Mean and 95% t interval across the independent training-seed means. `n_independent_training_seeds` is five in the full experiment.

## Configuration

`experiment_config.json` records the parameter settings, horizon, seed policy, software versions, and confidence interval unit.
