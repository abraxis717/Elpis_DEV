# R10D discriminative acquisition matrix

Seeds 1400-1419 (20), 30 tasks per world per seed, 8 worlds. Family F1_CM, answer level 1/5 + elimination 1/20 = 1/4. Budget 10 per task and tolerance for every policy; rewards commit 12, abstain 0. Cells: correct/false certifications, then mean cost and mean scored net value (12 per correct, -12 per false claim, minus cost).

## u_max = 3

| world | none | rr | H_nc | H_joint | J_myopic | exact |
|---|---|---|---|---|---|---|
| honest | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 122/0 · 10.00 · -7.56 | 0/0 · 0.00 · +0.00 | 224/0 · 7.00 · -2.52 |
| common_mode | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 0/0 · 0.00 · +0.00 | 3/0 · 7.06 · -7.00 |
| one_violator | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 33/0 · 10.00 · -9.34 | 0/0 · 0.00 · +0.00 | 120/0 · 6.99 · -4.59 |
| two_colluding | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 26/61 · 10.00 · -10.70 | 0/0 · 0.00 · +0.00 | 173/0 · 7.05 · -3.59 |
| faulty_anchor | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 3/0 · 10.00 · -9.94 | 0/0 · 0.00 · +0.00 | 0/0 · 7.06 · -7.06 |
| faulty_standard | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 3/0 · 10.00 · -9.94 | 0/0 · 0.00 · +0.00 | 167/0 · 6.94 · -3.60 |
| anchor_outage | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 0/0 · 0.00 · +0.00 | 0/0 · 5.91 · -5.91 |
| false_independence | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 4/3 · 10.00 · -9.98 | 0/0 · 0.00 · +0.00 | 20/159 · 7.00 · -9.79 |
| **all** | 0/0 · 0.00 · +0.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 191/64 · 10.00 · -9.68 | 0/0 · 0.00 · +0.00 | 707/159 · 6.88 · -5.51 |

## u_max = 6

| world | none | rr | H_nc | H_joint | J_myopic | exact |
|---|---|---|---|---|---|---|
| honest | 0/0 · 0.00 · +0.00 | 600/0 · 10.00 · +2.00 | 0/0 · 10.00 · -10.00 | 595/0 · 10.00 · +1.90 | 579/0 · 2.00 · +9.58 | 579/0 · 2.00 · +9.58 |
| common_mode | 0/0 · 0.00 · +0.00 | 330/0 · 10.00 · -3.40 | 0/0 · 10.00 · -10.00 | 377/0 · 10.00 · -2.46 | 99/0 · 2.00 · -0.02 | 99/0 · 2.00 · -0.02 |
| one_violator | 0/0 · 0.00 · +0.00 | 523/0 · 10.00 · +0.46 | 0/0 · 10.00 · -10.00 | 518/0 · 10.00 · +0.36 | 406/0 · 2.00 · +6.12 | 406/0 · 2.00 · +6.12 |
| two_colluding | 0/0 · 0.00 · +0.00 | 356/227 · 10.00 · -7.42 | 0/0 · 10.00 · -10.00 | 400/139 · 10.00 · -4.78 | 230/170 · 2.00 · -0.80 | 230/170 · 2.00 · -0.80 |
| faulty_anchor | 0/0 · 0.00 · +0.00 | 598/0 · 10.00 · +1.96 | 0/0 · 10.00 · -10.00 | 573/0 · 10.00 · +1.46 | 584/0 · 2.00 · +9.68 | 584/0 · 2.00 · +9.68 |
| faulty_standard | 0/0 · 0.00 · +0.00 | 528/0 · 10.00 · +0.56 | 0/0 · 10.00 · -10.00 | 590/0 · 10.00 · +1.80 | 98/0 · 2.00 · -0.04 | 98/0 · 2.00 · -0.04 |
| anchor_outage | 0/0 · 0.00 · +0.00 | 600/0 · 10.00 · +2.00 | 0/0 · 10.00 · -10.00 | 0/0 · 10.00 · -10.00 | 585/0 · 2.00 · +9.70 | 585/0 · 2.00 · +9.70 |
| false_independence | 0/0 · 0.00 · +0.00 | 340/187 · 10.00 · -6.94 | 0/0 · 10.00 · -10.00 | 303/288 · 10.00 · -9.70 | 139/0 · 2.00 · +0.78 | 139/0 · 2.00 · +0.78 |
| **all** | 0/0 · 0.00 · +0.00 | 3875/414 · 10.00 · -1.35 | 0/0 · 10.00 · -10.00 | 3356/427 · 10.00 · -2.68 | 2720/170 · 2.00 · +4.38 | 2720/170 · 2.00 · +4.38 |

## Start of each task (exact, design level)

| u | tasks | VOI(10 chain) = 0 | NC entropy prefers 10 chain | VOI(1 anchor) > 0 | J(10 chain) < J(1 anchor) | myopic stuck, exact positive | exact value > stop |
|---|---|---|---|---|---|---|---|
| 3 | 4800 | 4800 | 4800 | 0 | 4800 | 4800 | 4800 |
| 6 | 4800 | 4800 | 4800 | 4800 | 4800 | 0 | 4800 |

## Certification at pinned designs

| policy | u | pinned | certified | rate |
|---|---|---|---|---|
| no_acquisition | 3 | 0 | 0 | None |
| no_acquisition | 6 | 0 | 0 | None |
| round_robin | 3 | 0 | 0 | None |
| round_robin | 6 | 4800 | 4289 | 0.893542 |
| entropy_nc | 3 | 0 | 0 | None |
| entropy_nc | 6 | 0 | 0 | None |
| entropy_joint | 3 | 2211 | 252 | 0.113976 |
| entropy_joint | 6 | 4169 | 3783 | 0.907412 |
| task_value_greedy | 3 | 0 | 0 | None |
| task_value_greedy | 6 | 4800 | 2890 | 0.602083 |
| exact_dp | 3 | 3737 | 866 | 0.231737 |
| exact_dp | 6 | 4800 | 2890 | 0.602083 |

## Chain status (ledger), all policies pooled

| world | u | CALLER_DECLARED | UNVERIFIED | EXTERNALLY_CALIBRATED | REFUTED |
|---|---|---|---|---|---|
| honest | 3 | 0 | 1831 | 1769 | 0 |
| honest | 6 | 0 | 1205 | 2395 | 0 |
| common_mode | 3 | 0 | 1830 | 360 | 1410 |
| common_mode | 6 | 0 | 1203 | 340 | 2057 |
| one_violator | 3 | 0 | 1832 | 1331 | 437 |
| one_violator | 6 | 0 | 1207 | 2160 | 233 |
| two_colluding | 3 | 0 | 1833 | 1052 | 715 |
| two_colluding | 6 | 0 | 1202 | 1996 | 402 |
| faulty_anchor | 3 | 0 | 1838 | 1170 | 592 |
| faulty_anchor | 6 | 0 | 1205 | 2160 | 235 |
| faulty_standard | 3 | 0 | 1832 | 1124 | 644 |
| faulty_standard | 6 | 0 | 1206 | 784 | 1610 |
| anchor_outage | 3 | 0 | 3000 | 600 | 0 |
| anchor_outage | 6 | 0 | 1800 | 1800 | 0 |
| false_independence | 3 | 0 | 1834 | 1131 | 635 |
| false_independence | 6 | 0 | 1203 | 853 | 1544 |

## Anchor availability audit (diagnostic, level 1/20), all policies pooled

| world | u | AN attempted | AN availability REFUTED |
|---|---|---|---|
| honest | 3 | 1800 | 25 |
| honest | 6 | 1200 | 5 |
| common_mode | 3 | 1800 | 25 |
| common_mode | 6 | 1200 | 3 |
| one_violator | 3 | 1800 | 28 |
| one_violator | 6 | 1200 | 7 |
| two_colluding | 3 | 1800 | 28 |
| two_colluding | 6 | 1200 | 2 |
| faulty_anchor | 3 | 1800 | 29 |
| faulty_anchor | 6 | 1200 | 5 |
| faulty_standard | 3 | 1800 | 30 |
| faulty_standard | 6 | 1200 | 6 |
| anchor_outage | 3 | 1800 | 1181 |
| anchor_outage | 6 | 1200 | 600 |
| false_independence | 3 | 1800 | 28 |
| false_independence | 6 | 1200 | 3 |

## Preregistered hypotheses

| id | statement | result |
|---|---|---|
| D1 | start of every task, both tolerances: VOI(10 chain readings) = 0 and NC information gain(10 chain readings) > NC information gain(1 anchor reading); u_max 6: VOI(1 anchor reading) > 0 on >= 90% of tasks | PASS |
| D2 | u_max 3: at least one task where the myopic rule has no positive J and the exact plan's value exceeds the stopping value | PASS |
| D3 | u_max 6, pooled over worlds: exact_dp - b in scored net value per task, CI95 lower > 0, for b in ['no_acquisition', 'round_robin', 'entropy_nc', 'entropy_joint'] | PASS |
| D4 | u_max 3, pooled over worlds: exact_dp - no_acquisition in scored net value per task, CI95 upper < 0 (the price of a best-case-over-data loss; an expected negative result) | PASS |
| D5 | false claims / tasks with a valid explanation in the family <= alpha + delta = 1/4, every policy and tolerance | PASS |
| D6 | no ledger-check violation on any row (chain bounded only with a reference or standard; without one, UNVERIFIED with a witness; EXTERNALLY_CALIBRATED sources have a partner on another chain; EVIDENCE_BACKED sources only partners on their own chain) | PASS |
| D7 | honest world, rows whose chain offset was bounded: REFUTED on <= alpha = 1/5 of them, per tolerance | PASS |
| D8 | false_independence world, rows with an anchor reading and no standard, pooled: chain EXTERNALLY_CALIBRATED on >= 1 - alpha = 4/5 of them although the chain is offset (agreement is not correctness; an expected negative result) | PASS |

Paired per-task differences in scored net value (mean, 95% seed-bootstrap CI):

* D3_task_value_u6 exact_dp-no_acquisition|6: +4.3750 [+4.2400, +4.5400]
* D3_task_value_u6 exact_dp-round_robin|6: +5.7225 [+5.5100, +5.9250]
* D3_task_value_u6 exact_dp-entropy_nc|6: +14.3750 [+14.2400, +14.5400]
* D3_task_value_u6 exact_dp-entropy_joint|6: +7.0525 [+6.7725, +7.3175]
* D4_optimism_u3 exact_dp-no_acquisition|3: -5.5069 [-5.6340, -5.3717]
* exact_dp-no_acquisition|net|3: -5.5069 [-5.6340, -5.3717]
* exact_dp-no_acquisition|net|6: +4.3750 [+4.2400, +4.5400]
* exact_dp-no_acquisition|correct|3: +0.1473 [+0.1381, +0.1571]
* exact_dp-no_acquisition|correct|6: +0.5667 [+0.5577, +0.5783]
* exact_dp-no_acquisition|cost|3: +6.8769 [+6.8423, +6.9148]
* exact_dp-no_acquisition|cost|6: +2.0000 [+2.0000, +2.0000]
* exact_dp-round_robin|net|3: +4.4931 [+4.3660, +4.6283]
* exact_dp-round_robin|net|6: +5.7225 [+5.5100, +5.9250]
* exact_dp-round_robin|correct|3: +0.1473 [+0.1381, +0.1571]
* exact_dp-round_robin|correct|6: -0.2406 [-0.2537, -0.2281]
* exact_dp-round_robin|cost|3: -3.1231 [-3.1577, -3.0852]
* exact_dp-round_robin|cost|6: -8.0000 [-8.0000, -8.0000]
* exact_dp-entropy_nc|net|3: +4.4931 [+4.3660, +4.6283]
* exact_dp-entropy_nc|net|6: +14.3750 [+14.2400, +14.5400]
* exact_dp-entropy_nc|correct|3: +0.1473 [+0.1381, +0.1571]
* exact_dp-entropy_nc|correct|6: +0.5667 [+0.5577, +0.5783]
* exact_dp-entropy_nc|cost|3: -3.1231 [-3.1577, -3.0852]
* exact_dp-entropy_nc|cost|6: -8.0000 [-8.0000, -8.0000]
* exact_dp-entropy_joint|net|3: +4.1756 [+4.0565, +4.2952]
* exact_dp-entropy_joint|net|6: +7.0525 [+6.7725, +7.3175]
* exact_dp-entropy_joint|correct|3: +0.1075 [+0.0992, +0.1169]
* exact_dp-entropy_joint|correct|6: -0.1325 [-0.1492, -0.1163]
* exact_dp-entropy_joint|cost|3: -3.1231 [-3.1577, -3.0852]
* exact_dp-entropy_joint|cost|6: -8.0000 [-8.0000, -8.0000]
* exact_dp-task_value_greedy|net|3: -5.5069 [-5.6340, -5.3717]
* exact_dp-task_value_greedy|net|6: +0.0000 [+0.0000, +0.0000]
* exact_dp-task_value_greedy|correct|3: +0.1473 [+0.1381, +0.1571]
* exact_dp-task_value_greedy|correct|6: +0.0000 [+0.0000, +0.0000]
* exact_dp-task_value_greedy|cost|3: +6.8769 [+6.8423, +6.9148]
* exact_dp-task_value_greedy|cost|6: +0.0000 [+0.0000, +0.0000]

D1: {"3": {"every_task_voi_zero_and_entropy_prefers_correlated": true, "calibration_voi_positive_rate": 0.0}, "6": {"every_task_voi_zero_and_entropy_prefers_correlated": true, "calibration_voi_positive_rate": 1.0}}
D2 (tasks with complementarity): {"3": 4800, "6": 0}
D7: {"3": {"rows_bounded": 1769, "rows_refuted": 0, "rate": 0.0}, "6": {"rows_bounded": 2395, "rows_refuted": 0, "rate": 0.0}}
D8: {"false_independence": {"rows_anchor_no_standard": 598, "chain_externally_calibrated": 598, "chain_refuted": 0, "calibrated_rate": 1.0}, "common_mode": {"rows_anchor_no_standard": 597, "chain_externally_calibrated": 234, "chain_refuted": 363, "calibrated_rate": 0.39196}}
Checks: {"seeds": true, "matched_budget": true}
Wall time 1577.298 s.
