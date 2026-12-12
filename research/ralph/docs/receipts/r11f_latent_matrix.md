# R11F latent controller foundations (evaluation seeds 2200-2219)

Trainless and hand-designed: A hand-designed representation is not a learned latent reasoning model. The exact reference is the K = 1 Bayes problem under the declared model; it ignores the adaptivity allocation.

Tasks: 120 (120 analysed; exhausted: none). Wall time 700 s.

## Hypotheses

| | result |
|---|---|
| LF1 | PASS |
| LF2 | PASS |
| LF3 | PASS |
| LF4 | PASS |
| LF5 | FAIL |
| LF6 | PASS |
| LF7 | PASS |
| LF8 | PASS |
| LF9 | PASS |

## Information loss V* - V_obs (tasks with loss > 0 / tasks with a known value)

| encoder | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| ESTIMATE | 20/20 | 0/20 | 8/20 | 0/20 | 19/20 | 20/20 |
| ESTIMATE_INTERVAL | 19/20 | 0/20 | 0/20 | 0/20 | 19/20 | 11/20 |
| ESTIMATE_INTERVAL_BUDGET | 19/20 | 0/20 | 0/20 | 0/20 | 19/20 | 11/20 |
| SUFFICIENT_STATISTICS | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| CONTRACT_SUMMARY | 1/20 | 0/20 | 0/20 | 0/20 | 19/20 | 0/20 |
| DESIGN_FEATURES | 2/20 | 0/20 | 20/20 | 0/20 | 0/20 | 9/20 |
| FIXED_FEATURES | 1/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| EXACT | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |

## Tasks with a decision collision (all reachable states / on-policy)

| encoder | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| ESTIMATE | 20/20 | 20/19 | 20/9 | 20/1 | 20/0 | 20/20 |
| ESTIMATE_INTERVAL | 20/19 | 12/0 | 20/6 | 14/1 | 20/0 | 20/11 |
| ESTIMATE_INTERVAL_BUDGET | 20/19 | 12/0 | 20/6 | 11/0 | 20/0 | 20/11 |
| SUFFICIENT_STATISTICS | 8/0 | 12/0 | 20/5 | 0/0 | 20/0 | 0/0 |
| CONTRACT_SUMMARY | 9/1 | 12/0 | 20/6 | 0/0 | 20/0 | 16/4 |
| DESIGN_FEATURES | 15/2 | 20/0 | 20/20 | 20/0 | 20/0 | 20/9 |
| FIXED_FEATURES | 8/1 | 12/0 | 20/6 | 0/0 | 20/0 | 15/0 |
| EXACT | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

## Constructed decision pairs: tasks with pairs, and tasks where each encoder collapses one

* TASK_TARGET: pairs on A 20, B 20, C 20, D 20, E 20, F 20; collapsed by ESTIMATE 120, ESTIMATE_INTERVAL 120, ESTIMATE_INTERVAL_BUDGET 120, SUFFICIENT_STATISTICS 120, DESIGN_FEATURES 120, FIXED_FEATURES 120
* REMAINING_UNCERTAINTY: pairs on A 15, B 20, C 20, D 20, E 20, F 20; collapsed by ESTIMATE 84, ESTIMATE_INTERVAL 75, ESTIMATE_INTERVAL_BUDGET 75, SUFFICIENT_STATISTICS 60, CONTRACT_SUMMARY 77, DESIGN_FEATURES 115, FIXED_FEATURES 75
* MODEL_ALTERNATIVES: pairs on A 20, B 0, C 0, D 0, E 20, F 20; collapsed by ESTIMATE 60, ESTIMATE_INTERVAL 40, ESTIMATE_INTERVAL_BUDGET 40, CONTRACT_SUMMARY 20
* IDENTIFIABILITY: pairs on A 20, B 0, C 0, D 0, E 0, F 0; collapsed by ESTIMATE 18
* VERIFICATION_OBLIGATIONS: pairs on A 20, B 0, C 0, D 0, E 20, F 20; collapsed by none
* EVIDENCE_PROVENANCE: pairs on A 19, B 0, C 20, D 20, E 0, F 20; collapsed by ESTIMATE 50, ESTIMATE_INTERVAL 44, ESTIMATE_INTERVAL_BUDGET 44
* REMAINING_RESOURCES: pairs on A 0, B 0, C 0, D 20, E 0, F 0; collapsed by ESTIMATE 3, ESTIMATE_INTERVAL 3
* AVAILABLE_ACTIONS: pairs on A 0, B 0, C 0, D 6, E 0, F 0; collapsed by none
* RECENT_OUTCOMES: pairs on A 20, B 20, C 20, D 20, E 20, F 20; collapsed by ESTIMATE 104, ESTIMATE_INTERVAL 67, ESTIMATE_INTERVAL_BUDGET 67, CONTRACT_SUMMARY 62, DESIGN_FEATURES 115, FIXED_FEATURES 39
* TERMINATION: pairs on A 20, B 20, C 20, D 20, E 20, F 20; collapsed by ESTIMATE 110, ESTIMATE_INTERVAL 79, ESTIMATE_INTERVAL_BUDGET 79, SUFFICIENT_STATISTICS 55, CONTRACT_SUMMARY 75, DESIGN_FEATURES 115, FIXED_FEATURES 74

## Prototype loop

| family | ref. invalid | class-optimal | oc_exact net (CI95) | feature net (CI95) | feature - oc_exact (CI95) | replay | parity |
|---|---|---|---|---|---|---|---|
| A_diagnostic | 20/20 | 18/20 | 5.900 [5.200, 6.550] | 4.600 [3.740, 5.420] | -1.300 [-1.570, -1.060] | 1200/1200 | 400/400 |
| B_complementary | 11/20 | 20/20 | 7.490 [7.200, 7.740] | 5.950 [5.775, 6.125] | -1.540 [-1.815, -1.275] | 1200/1200 | 400/400 |
| C_competing | 20/20 | 0/20 | 9.710 [8.510, 10.610] | 8.640 [7.320, 9.840] | -1.070 [-1.940, -0.290] | 1200/1200 | 400/400 |
| D_failure_aware | 12/20 | 20/20 | 7.720 [7.400, 8.040] | 6.170 [4.460, 7.460] | -1.550 [-3.040, -0.400] | 1200/1200 | 400/400 |
| E_irreversible | 0/20 | 20/20 | 6.450 [5.750, 7.150] | 0.700 [-2.200, 3.600] | -5.750 [-8.350, -3.300] | 1200/1200 | 400/400 |
| F_computational | 20/20 | 11/20 | 8.345 [8.125, 8.545] | 8.150 [7.915, 8.375] | -0.195 [-0.335, -0.095] | 1200/1200 | 400/400 |

Hypothesis details are in the JSON (``hypotheses``).
