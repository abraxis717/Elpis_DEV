# R10F qualification matrix (evaluation)

Seeds 1600–1619 (20); evidence worlds 20 tasks per world and seed (the first 8 timed end to end, the first 2 with a memory peak); Tower worlds 60 tasks per world and seed. Total error budget 1/4 for every procedure (robust: answer 1/5, elimination 1/20). Paired differences are (with − without), mean per task [95% interval].

## Preregistered hypotheses

| id | statement | result |
|---|---|---|
| Q1 | every world, robust family and tolerance: false claims / tasks whose family holds a valid hypothesis <= alpha + delta = 1/4 | PASS |
| Q2 | each robust family, over every world and tolerance: valid hypotheses eliminated / valid hypotheses with a tested pair <= delta = 1/20 | PASS |
| Q3 | zero mismatches: scalar against general report digests at every grid point; isolated end-to-end runs against the grid's decision, interval and evaluation counts | PASS |
| Q4 | held-out worlds, u_max 6: robust_F1 - check_abstain false claims per task, two-stage CI95 upper < 0 | PASS |
| Q5 | held-out worlds, u_max 6: robust_F1 - check_abstain utility (lambda 3) per task, two-stage CI95 lower > 0 | PASS |
| Q6 | held-out worlds, u_max 3, tasks without a violator: robust_F1 - check_abstain correct per task, two-stage CI95 upper < 0 (the price) | PASS |
| Q7 | GA_two_faults_skewed, u_max 6: robust_F2 - robust_F1 false claims per task, seed-bootstrap CI95 upper < 0 | PASS |
| G1 | stress worlds ['GA_colluding_three', 'GA_misdeclared_variance', 'GB_one_chain_anchor', 'GB_two_chains', 'GB_undeclared_chain', 'GB_false_calibration', 'GB_correlated_within', 'GC_mirror_duplicates', 'GC_fan_mirrors', 'GC_selective_budget'], u_max 6: check_abstain false-claim rate >= 0.05 in each (otherwise the world is a weak test of its failure mode) | FAIL |
| T1 | every Tower world and seed: twin Sessions differ only in revision_checks (= 2 x selects); continuation identical; every page a typed record | PASS |
| T2 | each held-out Tower world, u_max 3: controller_check - controller false claims per task, seed-bootstrap CI95 upper < 0 | PASS |
| T3 | each held-out Tower world: controller and design_threshold make the same commit decision on >= 95% of task-tolerance pairs | PASS |

* Q1: 200 (world, family, tolerance) cells with in-scope tasks, 14 in-scope false claims in all; worst cell GB_undeclared_chain robust_F2 u_max 3: 1/217 = 0.005. Cells without an in-scope task: 25.
* Q2: robust_F1 0/74740; robust_F2 0/310695; robust_F1_cm 0/80115.
* Q3: 0 mismatches.
* Q4 (held_out): two-stage -0.142 [-0.188, -0.098]; stratified -0.142 [-0.154, -0.132].
* Q5 (held_out): two-stage +0.596 [+0.407, +0.805]; stratified +0.596 [+0.555, +0.642].
* Q6 (held_out, 8 worlds with tasks without a violator): two-stage -0.135 [-0.199, -0.073]; stratified -0.135 [-0.158, -0.114].
* Q7: -0.128 [-0.168, -0.092].
* G1: GA_colluding_three 0.733; GA_misdeclared_variance 0.058; GB_one_chain_anchor 0.410; GB_two_chains 0.372; GB_undeclared_chain 0.370; GB_false_calibration 0.438; GB_correlated_within 0.010; GC_mirror_duplicates 0.165; GC_fan_mirrors 0.270; GC_selective_budget 0.117. Weak: GB_correlated_within.
* T2: TW_alias_heavy -0.110 [-0.125, -0.096]; TW_fault_conflict -0.221 [-0.245, -0.201]; TW_tight_budget -0.118 [-0.138, -0.101]; TW_rich_budget -0.072 [-0.089, -0.054].
* T3: TW_alias_heavy 2400/2400; TW_fault_conflict 2400/2400; TW_tight_budget 2400/2400; TW_rich_budget 2400/2400.

## Evidence worlds

| world | split | tasks | blocked | faulty | violators (count: tasks) | in scope F1 / F2 / F1_cm | sources median (max) | F2 size max | what varies |
|---|---|---|---|---|---|---|---|---|---|
| GA_dense_uniform | development | 400 | 0 | 0.54 | 0: 184, 1: 216 | 1.00 / 1.00 / 1.00 | 8 (9) | 46 | 6 to 9 sensors, uniform noise, at most one fault |
| GA_colluding_three | development | 400 | 0 | 1.00 | 3: 400 | 0.00 / 0.00 / 0.00 | 7 (9) | 46 | three colluding faults (outside F2) |
| GA_wide_two_point | held_out | 400 | 0 | 0.67 | 0: 131, 1: 269 | 1.00 / 1.00 / 1.00 | 12 (14) | 106 | 10 to 14 sensors, two-point noise at the declared variance, at most one fault |
| GA_small_contaminated | held_out | 400 | 0 | 0.50 | 0: 199, 1: 201 | 1.00 / 1.00 / 1.00 | 4 (5) | 16 | 3 to 5 sensors, heavy-tailed noise within the declared variance, small faults near the bound |
| GA_two_faults_skewed | held_out | 400 | 0 | 1.00 | 2: 400 | 0.00 / 1.00 / 0.00 | 8 (10) | 56 | two independent faults (inside F2), skewed noise |
| GA_misdeclared_variance | held_out | 400 | 0 | 1.00 | 1: 400 | 1.00 / 1.00 / 1.00 | 5 (7) | 29 | one sensor's noise variance is 16 times its declaration, no offset faults |
| GB_one_chain_anchor | development | 400 | 0 | 0.48 | 0: 209, 1: 1, 2: 6, 3: 59, 4: 72, 5: 53 | 0.53 / 0.54 / 1.00 | 7 (9) | 46 | one declared chain of 3 to 5, off half the time; an anchor half the time |
| GB_two_chains | held_out | 400 | 0 | 0.68 | 0: 130, 1: 9, 2: 96, 3: 82, 4: 83 | 0.35 / 0.59 / 1.00 | 8 (12) | 79 | two declared chains of 2 to 4, one off two times in three; one or two anchors, often |
| GB_undeclared_chain | held_out | 400 | 0 | 0.48 | 0: 208, 1: 1, 2: 8, 3: 66, 4: 63, 5: 54 | 0.52 / 0.54 / 0.52 | 7 (9) | 46 | one chain of 3 to 5, off half the time, not declared; an anchor half the time |
| GB_false_calibration | held_out | 400 | 0 | 0.75 | 0: 99, 1: 100, 2: 4, 3: 48, 4: 108, 5: 41 | 0.50 / 0.51 / 0.74 | 6 (7) | 29 | one declared chain, off half the time; an anchor always, its declaration false half the time |
| GB_correlated_within | held_out | 400 | 0 | 1.00 | 1: 202, 2: 198 | 0.51 / 1.00 / 0.51 | 6 (7) | 29 | 4 to 7 sensors with 4 to 8 readings; one or two share a random effect while declared independent |
| GC_mirror_duplicates | development | 400 | 0 | 0.76 | 0: 97, 1: 194, 2: 109 | 0.73 / 1.00 / 0.73 | 6 (8) | 37 | one mirror half the time, exact re-deliveries, undeclared readings |
| GC_fan_mirrors | held_out | 400 | 0 | 0.85 | 0: 61, 1: 73, 2: 130, 3: 136 | 0.34 / 0.66 / 0.34 | 8 (10) | 56 | two mirrors of one source, two times in three, often of the faulty one |
| GC_ambiguous_missing | held_out | 400 | 47 | 0.46 | 0: 189, 1: 153, 2: 11 | 0.97 / 1.00 / 0.97 | 6 (9) | 46 | ambiguous attribution, a quarter of the readings missing, conflicting duplicates |
| GC_selective_budget | held_out | 400 | 0 | 0.57 | 0: 172, 1: 166, 2: 62 | 0.84 / 1.00 / 0.84 | 6 (9) | 46 | selective reporting half the time; the first 10 items only; families above 24 hypotheses refused |

### Per world at u_max 6: correct / false claims (of 400 tasks)

| world | no_check | check_abstain | naive_intake | resolve_geometry | robust_F1 | robust_F2 | robust_F1_cm | oracle_model |
|---|---|---|---|---|---|---|---|---|
| GA_dense_uniform | 304 / 96 | 304 / 75 | 304 / 75 | 375 / 16 | 388 / 0 | 381 / 0 | 388 / 0 | 399 / 1 |
| GA_colluding_three | 57 / 343 | 57 / 293 | 57 / 293 | 167 / 196 | 133 / 214 | 216 / 38 | 133 / 214 | 400 / 0 |
| GA_wide_two_point | 357 / 43 | 357 / 43 | 357 / 43 | 388 / 12 | 396 / 0 | 390 / 0 | 396 / 0 | 400 / 0 |
| GA_small_contaminated | 348 / 52 | 348 / 52 | 348 / 52 | 393 / 7 | 399 / 1 | 381 / 0 | 399 / 1 | 396 / 4 |
| GA_two_faults_skewed | 158 / 242 | 137 / 167 | 137 / 167 | 278 / 80 | 323 / 51 | 338 / 0 | 323 / 51 | 399 / 1 |
| GA_misdeclared_variance | 377 / 23 | 377 / 23 | 377 / 23 | 400 / 0 | 400 / 0 | 400 / 0 | 400 / 0 | 398 / 2 |
| GB_one_chain_anchor | 236 / 164 | 236 / 164 | 236 / 164 | 301 / 99 | 280 / 120 | 333 / 65 | 389 / 0 | 400 / 0 |
| GB_two_chains | 251 / 149 | 251 / 149 | 251 / 149 | 354 / 46 | 339 / 61 | 384 / 13 | 397 / 0 | 399 / 1 |
| GB_undeclared_chain | 252 / 148 | 252 / 148 | 252 / 148 | 345 / 55 | 314 / 86 | 366 / 31 | 314 / 86 | 399 / 1 |
| GB_false_calibration | 225 / 175 | 225 / 175 | 225 / 175 | 302 / 98 | 294 / 105 | 334 / 51 | 348 / 28 | 399 / 1 |
| GB_correlated_within | 396 / 4 | 396 / 4 | 396 / 4 | 400 / 0 | 400 / 0 | 400 / 0 | 400 / 0 | 398 / 2 |
| GC_mirror_duplicates | 297 / 103 | 296 / 66 | 290 / 64 | 361 / 29 | 390 / 0 | 373 / 0 | 390 / 0 | 400 / 0 |
| GC_fan_mirrors | 278 / 122 | 278 / 108 | 269 / 113 | 346 / 48 | 350 / 45 | 353 / 28 | 350 / 45 | 399 / 1 |
| GC_ambiguous_missing | 264 / 89 | 264 / 59 | 300 / 66 | 328 / 16 | 344 / 1 | 321 / 0 | 344 / 1 | 353 / 0 |
| GC_selective_budget | 323 / 77 | 322 / 47 | 316 / 51 | 377 / 17 | 394 / 0 | 288 / 0 | 394 / 0 | 400 / 0 |

### Per world at u_max 3: correct / false claims (of 400 tasks)

| world | no_check | check_abstain | naive_intake | resolve_geometry | robust_F1 | robust_F2 | robust_F1_cm | oracle_model |
|---|---|---|---|---|---|---|---|---|
| GA_dense_uniform | 304 / 96 | 304 / 75 | 304 / 75 | 358 / 32 | 305 / 0 | 197 / 0 | 305 / 0 | 399 / 1 |
| GA_colluding_three | 57 / 343 | 57 / 293 | 57 / 293 | 113 / 244 | 59 / 63 | 19 / 10 | 59 / 63 | 387 / 0 |
| GA_wide_two_point | 356 / 42 | 356 / 42 | 356 / 42 | 369 / 22 | 246 / 0 | 134 / 0 | 246 / 0 | 393 / 0 |
| GA_small_contaminated | 348 / 52 | 348 / 52 | 348 / 52 | 387 / 13 | 299 / 1 | 136 / 0 | 299 / 1 | 394 / 4 |
| GA_two_faults_skewed | 158 / 242 | 137 / 167 | 137 / 167 | 243 / 101 | 151 / 31 | 82 / 0 | 151 / 31 | 398 / 1 |
| GA_misdeclared_variance | 377 / 23 | 377 / 23 | 377 / 23 | 399 / 1 | 333 / 0 | 184 / 0 | 333 / 0 | 397 / 2 |
| GB_one_chain_anchor | 236 / 164 | 236 / 164 | 236 / 164 | 280 / 119 | 220 / 80 | 137 / 12 | 161 / 0 | 378 / 0 |
| GB_two_chains | 251 / 149 | 251 / 149 | 251 / 149 | 341 / 59 | 289 / 51 | 197 / 4 | 205 / 0 | 399 / 1 |
| GB_undeclared_chain | 252 / 148 | 252 / 148 | 252 / 148 | 316 / 84 | 250 / 52 | 170 / 6 | 250 / 52 | 388 / 1 |
| GB_false_calibration | 225 / 175 | 225 / 175 | 225 / 175 | 279 / 121 | 179 / 64 | 71 / 4 | 131 / 7 | 359 / 1 |
| GB_correlated_within | 394 / 4 | 394 / 4 | 394 / 4 | 397 / 0 | 350 / 0 | 236 / 0 | 350 / 0 | 383 / 2 |
| GC_mirror_duplicates | 296 / 103 | 295 / 66 | 290 / 64 | 333 / 41 | 261 / 0 | 140 / 0 | 261 / 0 | 396 / 0 |
| GC_fan_mirrors | 278 / 122 | 278 / 108 | 269 / 113 | 332 / 58 | 275 / 28 | 192 / 7 | 275 / 28 | 396 / 1 |
| GC_ambiguous_missing | 260 / 88 | 260 / 59 | 296 / 66 | 305 / 25 | 221 / 0 | 110 / 0 | 221 / 0 | 347 / 0 |
| GC_selective_budget | 323 / 76 | 322 / 47 | 316 / 51 | 352 / 27 | 250 / 0 | 76 / 0 | 250 / 0 | 394 / 0 |

### Pooled over the held_out worlds (11 worlds, 4400 tasks)

| procedure | u | commits | correct | false | commit rate | false/task | selective risk | abstain on oracle-feasible | mean abs err | mean width | utility λ=1 / 3 / 9 per task | evaluations/task | pair tests/task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_check | 3 | 4343 | 3222 | 1121 | 0.987 | 0.255 | 0.258 | 0 | 1.42 | 3.44 | 0.477 / -0.032 / -1.561 | 1.0 | 0.0 |
| no_check | 6 | 4353 | 3229 | 1124 | 0.989 | 0.255 | 0.258 | 0 | 1.42 | 3.45 | 0.478 / -0.033 / -1.565 | 1.0 | 0.0 |
| check_abstain | 3 | 4174 | 3200 | 974 | 0.949 | 0.221 | 0.233 | 165 | 1.25 | 3.45 | 0.506 / 0.063 / -1.265 | 7.8 | 22.9 |
| check_abstain | 6 | 4182 | 3207 | 975 | 0.950 | 0.222 | 0.233 | 171 | 1.25 | 3.45 | 0.507 / 0.064 / -1.265 | 7.8 | 22.9 |
| naive_intake | 3 | 4211 | 3221 | 990 | 0.957 | 0.225 | 0.235 | 171 | 1.25 | 3.43 | 0.507 / 0.057 / -1.293 | 7.8 | 23.1 |
| naive_intake | 6 | 4219 | 3228 | 991 | 0.959 | 0.225 | 0.235 | 177 | 1.25 | 3.44 | 0.508 / 0.058 / -1.293 | 7.8 | 23.1 |
| resolve_geometry | 3 | 4231 | 3720 | 511 | 0.962 | 0.116 | 0.121 | 106 | 1.25 | 5.64 | 0.729 / 0.497 / -0.200 | 15.6 | 22.9 |
| resolve_geometry | 6 | 4290 | 3911 | 379 | 0.975 | 0.086 | 0.088 | 63 | 1.26 | 6.85 | 0.803 / 0.630 / 0.114 | 15.6 | 22.9 |
| robust_F1 | 3 | 3070 | 2843 | 227 | 0.698 | 0.052 | 0.074 | 1211 | 0.91 | 4.60 | 0.595 / 0.491 / 0.182 | 7.8 | 177.4 |
| robust_F1 | 6 | 4303 | 3953 | 350 | 0.978 | 0.080 | 0.081 | 50 | 1.18 | 5.38 | 0.819 / 0.660 / 0.182 | 7.8 | 177.4 |
| robust_F2 | 3 | 1609 | 1588 | 21 | 0.366 | 0.005 | 0.013 | 2654 | 0.71 | 5.00 | 0.356 / 0.347 / 0.318 | 30.1 | 698.9 |
| robust_F2 | 6 | 4078 | 3955 | 123 | 0.927 | 0.028 | 0.030 | 275 | 1.20 | 6.73 | 0.871 / 0.815 / 0.647 | 30.1 | 698.9 |
| robust_F1_cm | 3 | 2830 | 2711 | 119 | 0.643 | 0.027 | 0.042 | 1439 | 0.78 | 4.61 | 0.589 / 0.535 / 0.373 | 8.1 | 179.7 |
| robust_F1_cm | 6 | 4277 | 4065 | 212 | 0.972 | 0.048 | 0.050 | 76 | 1.12 | 5.60 | 0.876 / 0.779 / 0.490 | 8.1 | 179.7 |
| oracle_model | 3 | 4261 | 4248 | 13 | 0.968 | 0.003 | 0.003 | 0 | 0.50 | 3.65 | 0.963 / 0.957 / 0.939 | 0.0 | 0.0 |
| oracle_model | 6 | 4353 | 4340 | 13 | 0.989 | 0.003 | 0.003 | 0 | 0.51 | 3.72 | 0.983 / 0.978 / 0.960 | 0.0 | 0.0 |

Risk-coverage frontier, held_out worlds pooled (commit rate / selective risk):

| procedure | u=2 | u=3 | u=4 | u=6 | u=9 |
|---|---|---|---|---|---|
| no_check | 0.719 / 0.287 | 0.987 / 0.258 | 0.989 / 0.258 | 0.989 / 0.258 | 0.989 / 0.258 |
| check_abstain | 0.690 / 0.262 | 0.949 / 0.233 | 0.950 / 0.233 | 0.950 / 0.233 | 0.950 / 0.233 |
| naive_intake | 0.698 / 0.262 | 0.957 / 0.235 | 0.959 / 0.235 | 0.959 / 0.235 | 0.959 / 0.235 |
| resolve_geometry | 0.632 / 0.205 | 0.962 / 0.121 | 0.974 / 0.091 | 0.975 / 0.088 | 0.975 / 0.088 |
| robust_F1 | 0.172 / 0.043 | 0.698 / 0.074 | 0.915 / 0.081 | 0.978 / 0.081 | 0.985 / 0.081 |
| robust_F2 | 0.041 / 0.016 | 0.366 / 0.013 | 0.718 / 0.024 | 0.927 / 0.030 | 0.964 / 0.031 |
| robust_F1_cm | 0.161 / 0.038 | 0.643 / 0.042 | 0.876 / 0.050 | 0.972 / 0.050 | 0.985 / 0.049 |
| oracle_model | 0.621 / 0.005 | 0.968 / 0.003 | 0.987 / 0.003 | 0.989 / 0.003 | 0.989 / 0.003 |

### Pooled over the development worlds (4 worlds, 1600 tasks)

| procedure | u | commits | correct | false | commit rate | false/task | selective risk | abstain on oracle-feasible | mean abs err | mean width | utility λ=1 / 3 / 9 per task | evaluations/task | pair tests/task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_check | 3 | 1599 | 893 | 706 | 0.999 | 0.441 | 0.442 | 0 | 2.61 | 3.51 | 0.117 / -0.766 / -3.413 | 1.0 | 0.0 |
| no_check | 6 | 1600 | 894 | 706 | 1.000 | 0.441 | 0.441 | 0 | 2.61 | 3.51 | 0.117 / -0.765 / -3.413 | 1.0 | 0.0 |
| check_abstain | 3 | 1490 | 892 | 598 | 0.931 | 0.374 | 0.401 | 107 | 2.16 | 3.52 | 0.184 / -0.564 / -2.806 | 7.8 | 21.2 |
| check_abstain | 6 | 1491 | 893 | 598 | 0.932 | 0.374 | 0.401 | 109 | 2.16 | 3.52 | 0.184 / -0.563 / -2.806 | 7.8 | 21.2 |
| naive_intake | 3 | 1483 | 887 | 596 | 0.927 | 0.372 | 0.402 | 115 | 2.16 | 3.48 | 0.182 / -0.563 / -2.798 | 7.8 | 21.2 |
| naive_intake | 6 | 1483 | 887 | 596 | 0.927 | 0.372 | 0.402 | 117 | 2.16 | 3.48 | 0.182 / -0.563 / -2.798 | 7.8 | 21.2 |
| resolve_geometry | 3 | 1520 | 1084 | 436 | 0.950 | 0.273 | 0.287 | 75 | 2.21 | 5.73 | 0.405 / -0.140 / -1.775 | 15.8 | 21.2 |
| resolve_geometry | 6 | 1544 | 1204 | 340 | 0.965 | 0.212 | 0.220 | 56 | 2.24 | 7.06 | 0.540 / 0.115 / -1.160 | 15.8 | 21.2 |
| robust_F1 | 3 | 988 | 845 | 143 | 0.618 | 0.089 | 0.145 | 583 | 1.30 | 4.63 | 0.439 / 0.260 / -0.276 | 7.9 | 135.7 |
| robust_F1 | 6 | 1525 | 1191 | 334 | 0.953 | 0.209 | 0.219 | 75 | 1.99 | 5.70 | 0.536 / 0.118 / -1.134 | 7.9 | 135.7 |
| robust_F2 | 3 | 515 | 493 | 22 | 0.322 | 0.014 | 0.043 | 1048 | 0.94 | 5.01 | 0.294 / 0.267 / 0.184 | 29.1 | 403.6 |
| robust_F2 | 6 | 1406 | 1303 | 103 | 0.879 | 0.064 | 0.073 | 194 | 1.69 | 6.94 | 0.750 / 0.621 / 0.235 | 29.1 | 403.6 |
| robust_F1_cm | 3 | 849 | 786 | 63 | 0.531 | 0.039 | 0.074 | 712 | 1.05 | 4.65 | 0.452 / 0.373 / 0.137 | 8.1 | 136.3 |
| robust_F1_cm | 6 | 1514 | 1300 | 214 | 0.946 | 0.134 | 0.141 | 86 | 1.83 | 6.13 | 0.679 / 0.411 / -0.391 | 8.1 | 136.3 |
| oracle_model | 3 | 1561 | 1560 | 1 | 0.976 | 0.001 | 0.001 | 0 | 0.50 | 3.75 | 0.974 / 0.973 / 0.969 | 0.0 | 0.0 |
| oracle_model | 6 | 1600 | 1599 | 1 | 1.000 | 0.001 | 0.001 | 0 | 0.52 | 3.82 | 0.999 / 0.998 / 0.994 | 0.0 | 0.0 |

Risk-coverage frontier, development worlds pooled (commit rate / selective risk):

| procedure | u=2 | u=3 | u=4 | u=6 | u=9 |
|---|---|---|---|---|---|
| no_check | 0.718 / 0.461 | 0.999 / 0.442 | 1.000 / 0.441 | 1.000 / 0.441 | 1.000 / 0.441 |
| check_abstain | 0.667 / 0.420 | 0.931 / 0.401 | 0.932 / 0.401 | 0.932 / 0.401 | 0.932 / 0.401 |
| naive_intake | 0.669 / 0.416 | 0.927 / 0.402 | 0.927 / 0.402 | 0.927 / 0.402 | 0.927 / 0.402 |
| resolve_geometry | 0.609 / 0.383 | 0.950 / 0.287 | 0.965 / 0.228 | 0.965 / 0.220 | 0.965 / 0.220 |
| robust_F1 | 0.143 / 0.074 | 0.618 / 0.145 | 0.844 / 0.189 | 0.953 / 0.219 | 0.982 / 0.227 |
| robust_F2 | 0.033 / 0.077 | 0.322 / 0.043 | 0.638 / 0.056 | 0.879 / 0.073 | 0.964 / 0.083 |
| robust_F1_cm | 0.117 / 0.053 | 0.531 / 0.074 | 0.766 / 0.113 | 0.946 / 0.141 | 0.982 / 0.151 |
| oracle_model | 0.598 / 0.001 | 0.976 / 0.001 | 0.999 / 0.001 | 1.000 / 0.001 | 1.000 / 0.001 |

### Paired comparisons (held_out worlds)

Two-stage: worlds then seeds resampled; stratified: worlds fixed. Per world: the number of worlds whose seed-bootstrap interval lies below 0, contains 0, or lies above 0.

| comparison | u | metric | two-stage | stratified | below / across / above | worlds above 0 |
|---|---|---|---|---|---|---|
| robust_F1_vs_check_abstain | 3 | false | -0.170 [-0.230, -0.113] | -0.170 [-0.182, -0.159] | 10 / 1 / 0 | – |
| robust_F1_vs_check_abstain | 3 | correct | -0.081 [-0.138, -0.021] | -0.081 [-0.095, -0.066] | 7 / 3 / 1 | GB_two_chains |
| robust_F1_vs_check_abstain | 3 | utility_l3 | +0.428 [+0.228, +0.652] | +0.428 [+0.388, +0.472] | 1 / 2 / 8 | GA_small_contaminated, GA_two_faults_skewed, GB_false_calibration, GB_two_chains, GB_undeclared_chain, GC_ambiguous_missing, GC_fan_mirrors, GC_selective_budget |
| robust_F1_vs_check_abstain | 6 | false | -0.142 [-0.188, -0.098] | -0.142 [-0.154, -0.132] | 10 / 1 / 0 | – |
| robust_F1_vs_check_abstain | 6 | correct | +0.170 [+0.110, +0.246] | +0.170 [+0.159, +0.181] | 0 / 1 / 10 | GA_misdeclared_variance, GA_small_contaminated, GA_two_faults_skewed, GA_wide_two_point, GB_false_calibration, GB_two_chains, GB_undeclared_chain, GC_ambiguous_missing, GC_fan_mirrors, GC_selective_budget |
| robust_F1_vs_check_abstain | 6 | utility_l3 | +0.596 [+0.407, +0.805] | +0.596 [+0.555, +0.642] | 0 / 1 / 10 | GA_misdeclared_variance, GA_small_contaminated, GA_two_faults_skewed, GA_wide_two_point, GB_false_calibration, GB_two_chains, GB_undeclared_chain, GC_ambiguous_missing, GC_fan_mirrors, GC_selective_budget |
| robust_F1_vs_resolve_geometry | 3 | false | -0.065 [-0.100, -0.035] | -0.065 [-0.073, -0.057] | 8 / 3 / 0 | – |
| robust_F1_vs_resolve_geometry | 3 | correct | -0.199 [-0.237, -0.165] | -0.199 [-0.212, -0.188] | 11 / 0 / 0 | – |
| robust_F1_vs_resolve_geometry | 3 | utility_l3 | -0.006 [-0.089, +0.092] | -0.006 [-0.036, +0.026] | 4 / 5 / 2 | GA_two_faults_skewed, GB_false_calibration |
| robust_F1_vs_resolve_geometry | 6 | false | -0.007 [-0.030, +0.019] | -0.007 [-0.013, -0.000] | 5 / 4 / 2 | GB_two_chains, GB_undeclared_chain |
| robust_F1_vs_resolve_geometry | 6 | correct | +0.010 [-0.019, +0.038] | +0.010 [+0.002, +0.016] | 2 / 4 / 5 | GA_small_contaminated, GA_two_faults_skewed, GA_wide_two_point, GC_ambiguous_missing, GC_selective_budget |
| robust_F1_vs_resolve_geometry | 6 | utility_l3 | +0.029 [-0.076, +0.127] | +0.029 [+0.003, +0.056] | 2 / 4 / 5 | GA_small_contaminated, GA_two_faults_skewed, GA_wide_two_point, GC_ambiguous_missing, GC_selective_budget |
| robust_F2_vs_robust_F1 | 3 | false | -0.047 [-0.081, -0.016] | -0.047 [-0.053, -0.041] | 5 / 6 / 0 | – |
| robust_F2_vs_robust_F1 | 3 | correct | -0.285 [-0.335, -0.237] | -0.285 [-0.297, -0.273] | 11 / 0 / 0 | – |
| robust_F2_vs_robust_F1 | 3 | utility_l3 | -0.145 [-0.275, -0.006] | -0.145 [-0.167, -0.123] | 6 / 2 / 3 | GB_false_calibration, GB_two_chains, GB_undeclared_chain |
| robust_F2_vs_robust_F1 | 6 | false | -0.052 [-0.088, -0.018] | -0.052 [-0.058, -0.045] | 5 / 6 / 0 | – |
| robust_F2_vs_robust_F1 | 6 | correct | +0.000 [-0.065, +0.056] | +0.000 [-0.008, +0.009] | 4 / 4 / 3 | GB_false_calibration, GB_two_chains, GB_undeclared_chain |
| robust_F2_vs_robust_F1 | 6 | utility_l3 | +0.155 [+0.004, +0.315] | +0.155 [+0.129, +0.182] | 4 / 2 / 5 | GA_two_faults_skewed, GB_false_calibration, GB_two_chains, GB_undeclared_chain, GC_fan_mirrors |
| robust_F1_cm_vs_robust_F1 | 3 | false | -0.025 [-0.059, +0.000] | -0.025 [-0.029, -0.020] | 2 / 9 / 0 | – |
| robust_F1_cm_vs_robust_F1 | 3 | correct | -0.030 [-0.073, +0.000] | -0.030 [-0.034, -0.026] | 2 / 9 / 0 | – |
| robust_F1_cm_vs_robust_F1 | 3 | utility_l3 | +0.044 [+0.000, +0.111] | +0.044 [+0.029, +0.058] | 0 / 9 / 2 | GB_false_calibration, GB_two_chains |
| robust_F1_cm_vs_robust_F1 | 6 | false | -0.031 [-0.076, +0.000] | -0.031 [-0.036, -0.026] | 2 / 9 / 0 | – |
| robust_F1_cm_vs_robust_F1 | 6 | correct | +0.025 [+0.000, +0.062] | +0.025 [+0.020, +0.031] | 0 / 9 / 2 | GB_false_calibration, GB_two_chains |
| robust_F1_cm_vs_robust_F1 | 6 | utility_l3 | +0.120 [+0.000, +0.288] | +0.120 [+0.099, +0.139] | 0 / 9 / 2 | GB_false_calibration, GB_two_chains |
| check_abstain_vs_no_check | 3 | false | -0.033 [-0.074, -0.004] | -0.033 [-0.038, -0.029] | 4 / 7 / 0 | – |
| check_abstain_vs_no_check | 3 | correct | -0.005 [-0.015, +0.000] | -0.005 [-0.007, -0.003] | 1 / 10 / 0 | – |
| check_abstain_vs_no_check | 3 | utility_l3 | +0.095 [+0.013, +0.205] | +0.095 [+0.081, +0.110] | 0 / 7 / 4 | GA_two_faults_skewed, GC_ambiguous_missing, GC_fan_mirrors, GC_selective_budget |
| check_abstain_vs_no_check | 6 | false | -0.034 [-0.074, -0.004] | -0.034 [-0.039, -0.029] | 4 / 7 / 0 | – |
| check_abstain_vs_no_check | 6 | correct | -0.005 [-0.015, +0.000] | -0.005 [-0.007, -0.003] | 1 / 10 / 0 | – |
| check_abstain_vs_no_check | 6 | utility_l3 | +0.097 [+0.014, +0.206] | +0.097 [+0.082, +0.111] | 0 / 7 / 4 | GA_two_faults_skewed, GC_ambiguous_missing, GC_fan_mirrors, GC_selective_budget |
| dedup_intake_vs_naive_intake | 3 | false | -0.004 [-0.008, +0.000] | -0.004 [-0.006, -0.001] | 2 / 9 / 0 | – |
| dedup_intake_vs_naive_intake | 3 | correct | -0.005 [-0.024, +0.007] | -0.005 [-0.008, -0.002] | 1 / 8 / 2 | GC_fan_mirrors, GC_selective_budget |
| dedup_intake_vs_naive_intake | 3 | utility_l3 | +0.006 [-0.009, +0.025] | +0.006 [-0.002, +0.015] | 0 / 10 / 1 | GC_selective_budget |
| dedup_intake_vs_naive_intake | 6 | false | -0.004 [-0.008, +0.000] | -0.004 [-0.006, -0.001] | 2 / 9 / 0 | – |
| dedup_intake_vs_naive_intake | 6 | correct | -0.005 [-0.024, +0.007] | -0.005 [-0.008, -0.002] | 1 / 8 / 2 | GC_fan_mirrors, GC_selective_budget |
| dedup_intake_vs_naive_intake | 6 | utility_l3 | +0.006 [-0.009, +0.025] | +0.006 [-0.002, +0.015] | 0 / 10 / 1 | GC_selective_budget |

### robust_F1 − check_abstain per world (seed-bootstrap intervals)

| world | split | Δ false u=3 | Δ correct u=3 | Δ false u=6 | Δ correct u=6 | Δ utility λ=3 u=6 |
|---|---|---|---|---|---|---|
| GA_wide_two_point | held_out | -0.105 [-0.138, -0.075] | -0.275 [-0.323, -0.230] | -0.107 [-0.142, -0.075] | +0.098 [+0.068, +0.130] | +0.420 [+0.297, +0.560] |
| GA_small_contaminated | held_out | -0.128 [-0.168, -0.090] | -0.122 [-0.168, -0.080] | -0.128 [-0.168, -0.090] | +0.128 [+0.090, +0.168] | +0.510 [+0.360, +0.670] |
| GA_two_faults_skewed | held_out | -0.340 [-0.403, -0.275] | +0.035 [-0.010, +0.077] | -0.290 [-0.347, -0.230] | +0.465 [+0.417, +0.512] | +1.335 [+1.115, +1.540] |
| GA_misdeclared_variance | held_out | -0.058 [-0.080, -0.037] | -0.110 [-0.155, -0.060] | -0.058 [-0.080, -0.037] | +0.058 [+0.037, +0.080] | +0.230 [+0.150, +0.320] |
| GB_two_chains | held_out | -0.245 [-0.295, -0.190] | +0.095 [+0.065, +0.125] | -0.220 [-0.265, -0.170] | +0.220 [+0.170, +0.265] | +0.880 [+0.680, +1.060] |
| GB_undeclared_chain | held_out | -0.240 [-0.273, -0.205] | -0.005 [-0.050, +0.040] | -0.155 [-0.188, -0.125] | +0.155 [+0.125, +0.188] | +0.620 [+0.500, +0.750] |
| GB_false_calibration | held_out | -0.278 [-0.315, -0.242] | -0.115 [-0.170, -0.058] | -0.175 [-0.212, -0.140] | +0.172 [+0.135, +0.210] | +0.698 [+0.555, +0.848] |
| GB_correlated_within | held_out | -0.010 [-0.022, +0.000] | -0.110 [-0.140, -0.083] | -0.010 [-0.022, +0.000] | +0.010 [+0.000, +0.022] | +0.040 [+0.000, +0.090] |
| GC_fan_mirrors | held_out | -0.200 [-0.233, -0.165] | -0.007 [-0.050, +0.035] | -0.158 [-0.190, -0.122] | +0.180 [+0.145, +0.215] | +0.652 [+0.520, +0.782] |
| GC_ambiguous_missing | held_out | -0.147 [-0.177, -0.120] | -0.098 [-0.155, -0.037] | -0.145 [-0.175, -0.117] | +0.200 [+0.155, +0.247] | +0.635 [+0.522, +0.762] |
| GC_selective_budget | held_out | -0.117 [-0.150, -0.085] | -0.180 [-0.242, -0.115] | -0.117 [-0.150, -0.085] | +0.180 [+0.133, +0.225] | +0.532 [+0.395, +0.667] |

### Detection, localization, revocation and the model family (u_max 6)

| world | detection check / resolve / F1 / F2 | false alarm check / F1 | localization resolve / F1 / F2 | revocations (incorrect) | true-model retention F1 / F2 / F1_cm | hull width median F1 / F2 / F1_cm | in-scope false F1 / F2 / F1_cm | budget refusals F2 |
|---|---|---|---|---|---|---|---|---|
| GA_dense_uniform | 0.10 / 0.10 / 0.18 / 0.24 | 0.00 / 0.00 | 0.06 / 0.08 / 0.08 | 12 (0) | 1.000 / 1.000 / 1.000 | 5.0 / 6.0 / 5.0 | 0/400 / 0/400 / 0/400 | 0 |
| GA_colluding_three | 0.12 / 0.12 / 0.18 / 0.28 | – / – | – / – / – | 13 (10) | – / – / – | 6.9 / 10.1 / 6.9 | 0/0 / 0/0 / 0/0 | 0 |
| GA_wide_two_point | 0.00 / 0.00 / 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0 (0) | 1.000 / 1.000 / 1.000 | 5.7 / 6.5 / 5.7 | 0/400 / 0/400 / 0/400 | 0 |
| GA_small_contaminated | 0.00 / 0.00 / 0.04 / 0.11 | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0 (0) | 1.000 / 1.000 / 1.000 | 5.0 / 7.0 / 5.0 | 1/400 / 0/400 / 1/400 | 0 |
| GA_two_faults_skewed | 0.24 / 0.24 / 0.33 / 0.43 | – / – | – / – / – | 54 (1) | – / 1.000 / – | 6.1 / 8.1 / 6.1 | 0/0 / 0/400 / 0/0 | 0 |
| GA_misdeclared_variance | 0.00 / 0.00 / 0.00 / 0.03 | – / – | 0.00 / 0.00 / 0.00 | 0 (0) | 1.000 / 1.000 / 1.000 | 5.0 / 6.2 / 5.0 | 0/400 / 0/400 / 0/400 | 0 |
| GB_one_chain_anchor | 0.00 / 0.00 / 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0 (0) | 1.000 / 1.000 / 1.000 | 5.1 / 6.5 / 6.6 | 0/210 / 0/216 / 0/400 | 0 |
| GB_two_chains | 0.00 / 0.00 / 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0 (0) | 1.000 / 1.000 / 1.000 | 4.8 / 6.0 / 5.9 | 0/139 / 0/235 / 0/400 | 0 |
| GB_undeclared_chain | 0.00 / 0.00 / 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0 (0) | 1.000 / 1.000 / 1.000 | 5.1 / 6.3 / 5.1 | 0/209 / 1/217 / 0/209 | 0 |
| GB_false_calibration | 0.00 / 0.00 / 0.01 / 0.05 | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0 (0) | 1.000 / 1.000 / 1.000 | 5.6 / 7.4 / 6.9 | 0/199 / 0/203 / 0/297 | 0 |
| GB_correlated_within | 0.00 / 0.00 / 0.00 / 0.00 | – / – | 0.00 / 0.00 / 0.00 | 0 (0) | 1.000 / 1.000 / 1.000 | 4.5 / 5.6 / 4.5 | 0/202 / 0/400 / 0/202 | 0 |
| GC_mirror_duplicates | 0.13 / 0.13 / 0.19 / 0.27 | 0.00 / 0.00 | 0.11 / 0.14 / 0.14 | 28 (0) | 1.000 / 1.000 / 1.000 | 5.3 / 6.8 / 5.3 | 0/291 / 0/400 / 0/291 | 0 |
| GC_fan_mirrors | 0.04 / 0.04 / 0.07 / 0.13 | 0.00 / 0.00 | 0.10 / 0.15 / 0.15 | 8 (1) | 1.000 / 1.000 / 1.000 | 4.9 / 6.0 / 4.9 | 0/134 / 0/264 / 0/134 | 0 |
| GC_ambiguous_missing | 0.18 / 0.18 / 0.26 / 0.37 | 0.00 / 0.00 | 0.14 / 0.18 / 0.16 | 21 (0) | 1.000 / 1.000 / 1.000 | 5.4 / 6.9 / 5.4 | 0/342 / 0/353 / 0/342 | 0 |
| GC_selective_budget | 0.14 / 0.14 / 0.21 / 0.34 | 0.00 / 0.00 | 0.09 / 0.11 / 0.15 | 25 (0) | 1.000 / 1.000 / 1.000 | 5.6 / 7.0 / 5.6 | 0/338 / 0/400 / 0/338 | 96 |

### Cost (timed tasks, isolated end-to-end runs, wall clock, one worker process per cell)

Median milliseconds per decision at u_max 6 [p90]; memory: median tracemalloc peak (KiB) at u_max 3; retained state: median canonical bytes of the decision's state; F2 family: median canonical bytes.

| world | no_check | check_abstain | naive_intake | resolve_geometry | robust_F1 | robust_F2 | robust_F1_cm | peak KiB check / F1 / F2 | state bytes | F2 family bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| GA_dense_uniform | 13.9 [21.5] | 21.8 [36.0] | 22.2 [33.9] | 26.2 [38.4] | 24.6 [36.1] | 44.7 [72.1] | 24.3 [39.3] | 39 / 69 / 116 | 2338 | 5728 |
| GA_colluding_three | 10.5 [15.9] | 17.2 [25.4] | 16.4 [25.1] | 20.1 [29.6] | 18.8 [28.1] | 29.1 [56.8] | 18.8 [29.1] | 36 / 48 / 81 | 2114 | 5728 |
| GA_wide_two_point | 21.6 [34.1] | 33.1 [50.2] | 32.6 [51.0] | 39.2 [59.5] | 43.4 [68.1] | 124.3 [223.7] | 43.0 [64.5] | 50 / 108 / 175 | 3070 | 12286 |
| GA_small_contaminated | 8.7 [15.6] | 15.0 [24.2] | 14.8 [24.3] | 16.6 [26.6] | 13.8 [23.6] | 16.0 [30.3] | 13.7 [23.5] | 29 / 43 / 42 | 1670 | 1714 |
| GA_two_faults_skewed | 16.2 [25.7] | 23.6 [37.0] | 23.1 [37.7] | 29.7 [46.9] | 29.1 [43.3] | 54.8 [94.2] | 28.8 [44.2] | 38 / 56 / 86 | 2455 | 5728 |
| GA_misdeclared_variance | 13.8 [24.2] | 23.4 [36.3] | 23.6 [36.6] | 25.8 [37.9] | 21.8 [35.6] | 31.5 [53.5] | 22.1 [36.2] | 37 / 64 / 78 | 2220 | 3403 |
| GB_one_chain_anchor | 10.2 [14.9] | 17.1 [23.0] | 16.7 [23.0] | 19.8 [27.1] | 17.9 [25.4] | 30.8 [50.6] | 18.6 [26.2] | 35 / 54 / 65 | 2147 | 4486 |
| GB_two_chains | 13.5 [21.2] | 22.0 [32.8] | 22.3 [32.2] | 25.5 [37.7] | 24.7 [38.3] | 49.5 [96.3] | 27.2 [40.8] | 40 / 73 / 128 | 2428 | 5728 |
| GB_undeclared_chain | 11.7 [19.1] | 18.5 [29.0] | 18.7 [27.9] | 22.2 [33.0] | 20.5 [33.4] | 35.7 [66.6] | 20.7 [31.4] | 36 / 65 / 86 | 2188 | 4486 |
| GB_false_calibration | 8.9 [13.1] | 15.1 [21.1] | 14.9 [21.1] | 17.1 [23.9] | 15.3 [21.2] | 23.5 [36.3] | 16.0 [23.8] | 34 / 52 / 61 | 1957 | 3403 |
| GB_correlated_within | 30.9 [54.3] | 46.8 [72.6] | 46.5 [70.8] | 50.1 [75.1] | 44.6 [74.3] | 56.5 [97.3] | 45.8 [72.8] | 46 / 75 / 94 | 3192 | 3403 |
| GC_mirror_duplicates | 9.8 [15.8] | 15.7 [24.6] | 19.2 [32.8] | 18.4 [28.7] | 17.1 [26.4] | 27.3 [47.8] | 16.8 [28.0] | 32 / 52 / 68 | 1964 | 3403 |
| GC_fan_mirrors | 14.9 [25.5] | 23.8 [41.7] | 28.5 [48.4] | 27.8 [48.9] | 26.2 [49.7] | 49.1 [98.1] | 26.2 [47.8] | 41 / 65 / 106 | 2402 | 5728 |
| GC_ambiguous_missing | 8.4 [14.8] | 14.0 [22.2] | 15.6 [23.0] | 16.8 [26.2] | 14.9 [24.9] | 20.6 [47.2] | 14.5 [25.1] | 32 / 48 / 68 | 1971 | 3403 |
| GC_selective_budget | 7.2 [11.8] | 12.6 [19.6] | 13.1 [20.6] | 15.1 [23.1] | 13.0 [21.0] | 16.4 [28.4] | 13.7 [20.9] | 31 / 44 / 47 | 1722 | 2479 |

Evidence checks: mismatches 0; robust methods {'SCALAR_SPECIALIZATION': 88815}; robust commits in isolated runs 10820, verified 10820.

## Tower worlds

### TW_alias_heavy (development): most entities aliased, alias chains common, budget 4

Knobs: {'select_budget': '4', 'p_fault': '7/20', 'p_alias': '17/20', 'p_chain': '3/5', 'p_mirror': '1/2', 'p_conflict': '1/20'}.

u_max 3 (1200 tasks, oracle-feasible 1112):

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_follow | 1149 | 911 | 238 | 0.198 | 0.207 | 0 | 2.38 | 1.95 | 9.2 [14.9] | 0.045 |
| dedup_certified | 1077 | 852 | 225 | 0.188 | 0.209 | 49 | 2.38 | 1.85 | 8.2 [12.8] | 0.029 |
| design_threshold | 1087 | 895 | 192 | 0.160 | 0.177 | 39 | 1.34 | 3.18 | 8.4 [13.5] | 0.199 |
| controller | 1087 | 895 | 192 | 0.160 | 0.177 | 39 | 1.33 | 3.15 | 10.4 [37.3] | 0.199 |
| controller_check | 951 | 891 | 60 | 0.050 | 0.063 | 167 | 1.33 | 5.49 | 14.2 [38.6] | 0.526 |
| controller_resolve | 593 | 553 | 40 | 0.033 | 0.067 | 519 | 2.03 | 5.00 | 17.9 [42.6] | 0.260 |
| controller@r10a_table | 1087 | 895 | 192 | 0.160 | 0.177 | 39 | 1.33 | 3.15 | 11.5 [38.4] | 0.199 |
| oracle | 1112 | 1111 | 1 | 0.001 | 0.001 | 0 | – | – | – [–] | 0.923 |

| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.011 [-0.018, -0.003] | -0.049 [-0.060, -0.039] | -0.017 [-0.043, +0.009] | +0.000 [+0.000, +0.000] |
| stop_rule_vs_exhaustive | dedup_certified → design_threshold | -0.028 [-0.038, -0.018] | +0.036 [+0.025, +0.048] | +0.170 [+0.129, +0.214] | -1.037 [-1.073, -1.000] |
| deliberative_control | design_threshold → controller | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.001] | -0.008 [-0.014, -0.003] |
| revision_check_abstain | controller → controller_check | -0.110 [-0.125, -0.096] | -0.003 [-0.007, +0.000] | +0.327 [+0.283, +0.372] | +0.000 [+0.000, +0.000] |
| revision_resolve | controller → controller_resolve | -0.127 [-0.142, -0.112] | -0.285 [-0.318, -0.250] | +0.060 [-0.009, +0.129] | +0.693 [+0.652, +0.732] |
| yield_model_transfer | controller → controller@r10a_table | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Controller against design_threshold: same commit 1200/1200, same selects 1192/1200. Controller with the R10A yield model against the matched model: same commit 1200/1200, same selects 1200/1200.

u_max 6 (1200 tasks, oracle-feasible 1189):

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_follow | 1195 | 951 | 244 | 0.203 | 0.204 | 0 | 2.38 | 1.99 | 9.1 [14.4] | 0.064 |
| dedup_certified | 1142 | 909 | 233 | 0.194 | 0.204 | 53 | 2.38 | 1.90 | 8.4 [12.9] | 0.056 |
| design_threshold | 1158 | 970 | 188 | 0.157 | 0.162 | 37 | 1.02 | 2.93 | 6.8 [11.7] | 0.287 |
| controller | 1158 | 970 | 188 | 0.157 | 0.162 | 37 | 1.02 | 2.95 | 8.5 [36.4] | 0.287 |
| controller_check | 1032 | 966 | 66 | 0.055 | 0.064 | 163 | 1.02 | 5.16 | 11.6 [37.8] | 0.589 |
| controller_resolve | 1068 | 1009 | 59 | 0.049 | 0.055 | 127 | 1.02 | 5.25 | 12.1 [41.7] | 0.642 |
| controller@r10a_table | 1158 | 970 | 188 | 0.157 | 0.162 | 37 | 1.02 | 2.95 | 9.7 [38.4] | 0.287 |
| oracle | 1189 | 1188 | 1 | 0.001 | 0.001 | 0 | – | – | – [–] | 0.988 |

| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.009 [-0.017, -0.002] | -0.035 [-0.044, -0.028] | -0.007 [-0.033, +0.018] | +0.000 [+0.000, +0.000] |
| stop_rule_vs_exhaustive | dedup_certified → design_threshold | -0.037 [-0.050, -0.026] | +0.051 [+0.039, +0.063] | +0.231 [+0.186, +0.282] | -1.354 [-1.393, -1.317] |
| deliberative_control | design_threshold → controller | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| revision_check_abstain | controller → controller_check | -0.102 [-0.112, -0.091] | -0.003 [-0.007, +0.000] | +0.302 [+0.268, +0.334] | +0.000 [+0.000, +0.000] |
| revision_resolve | controller → controller_resolve | -0.107 [-0.119, -0.098] | +0.033 [+0.023, +0.042] | +0.355 [+0.321, +0.394] | +0.000 [+0.000, +0.000] |
| yield_model_transfer | controller → controller@r10a_table | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Controller against design_threshold: same commit 1200/1200, same selects 1200/1200. Controller with the R10A yield model against the matched model: same commit 1200/1200, same selects 1200/1200.

### TW_fault_conflict (held_out): faults two times in three, conflicting copies common, budget 3

Knobs: {'select_budget': '3', 'p_fault': '13/20', 'p_alias': '2/5', 'p_chain': '1/4', 'p_mirror': '2/5', 'p_conflict': '3/20'}.

u_max 3 (1200 tasks, oracle-feasible 1083):

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_follow | 1143 | 648 | 495 | 0.412 | 0.433 | 0 | 1.46 | 1.95 | 7.6 [12.1] | -0.771 |
| dedup_certified | 987 | 563 | 424 | 0.353 | 0.430 | 130 | 1.46 | 1.70 | 6.7 [10.8] | -0.664 |
| design_threshold | 1009 | 613 | 396 | 0.330 | 0.392 | 109 | 1.15 | 2.87 | 9.2 [14.8] | -0.536 |
| controller | 1009 | 613 | 396 | 0.330 | 0.392 | 109 | 1.14 | 2.82 | 9.0 [13.7] | -0.536 |
| controller_check | 739 | 608 | 131 | 0.109 | 0.177 | 354 | 1.14 | 4.90 | 11.9 [18.1] | 0.122 |
| controller_resolve | 443 | 366 | 77 | 0.064 | 0.174 | 640 | 1.37 | 3.98 | 12.3 [20.9] | 0.044 |
| controller@r10a_table | 1009 | 613 | 396 | 0.330 | 0.392 | 109 | 1.14 | 2.82 | 9.8 [16.3] | -0.536 |
| oracle | 1083 | 1081 | 2 | 0.002 | 0.002 | 0 | – | – | – [–] | 0.896 |

| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.059 [-0.068, -0.052] | -0.071 [-0.085, -0.058] | +0.107 [+0.075, +0.141] | +0.000 [+0.000, +0.000] |
| stop_rule_vs_exhaustive | dedup_certified → design_threshold | -0.023 [-0.032, -0.016] | +0.042 [+0.031, +0.052] | +0.128 [+0.095, +0.162] | -0.319 [-0.340, -0.301] |
| deliberative_control | design_threshold → controller | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.001] | -0.006 [-0.012, -0.002] |
| revision_check_abstain | controller → controller_check | -0.221 [-0.245, -0.201] | -0.004 [-0.007, -0.002] | +0.658 [+0.598, +0.729] | +0.000 [+0.000, +0.000] |
| revision_resolve | controller → controller_resolve | -0.266 [-0.297, -0.239] | -0.206 [-0.230, -0.180] | +0.580 [+0.489, +0.685] | +0.230 [+0.210, +0.251] |
| yield_model_transfer | controller → controller@r10a_table | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Controller against design_threshold: same commit 1200/1200, same selects 1194/1200. Controller with the R10A yield model against the matched model: same commit 1200/1200, same selects 1200/1200.

u_max 6 (1200 tasks, oracle-feasible 1189):

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_follow | 1196 | 680 | 516 | 0.430 | 0.431 | 0 | 1.46 | 1.99 | 7.6 [11.7] | -0.797 |
| dedup_certified | 1054 | 605 | 449 | 0.374 | 0.426 | 141 | 1.46 | 1.76 | 6.8 [10.8] | -0.692 |
| design_threshold | 1087 | 678 | 409 | 0.341 | 0.376 | 108 | 1.01 | 2.81 | 8.6 [14.9] | -0.508 |
| controller | 1087 | 678 | 409 | 0.341 | 0.376 | 108 | 1.01 | 2.82 | 8.6 [13.2] | -0.508 |
| controller_check | 811 | 675 | 136 | 0.113 | 0.168 | 384 | 1.01 | 4.90 | 11.3 [17.3] | 0.172 |
| controller_resolve | 915 | 796 | 119 | 0.099 | 0.130 | 280 | 1.01 | 5.13 | 11.4 [17.6] | 0.315 |
| controller@r10a_table | 1087 | 678 | 409 | 0.341 | 0.376 | 108 | 1.01 | 2.82 | 8.8 [13.9] | -0.508 |
| oracle | 1189 | 1187 | 2 | 0.002 | 0.002 | 0 | – | – | – [–] | 0.984 |

| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.056 [-0.065, -0.048] | -0.062 [-0.077, -0.049] | +0.105 [+0.069, +0.142] | +0.000 [+0.000, +0.000] |
| stop_rule_vs_exhaustive | dedup_certified → design_threshold | -0.033 [-0.046, -0.022] | +0.061 [+0.047, +0.074] | +0.184 [+0.135, +0.235] | -0.456 [-0.477, -0.435] |
| deliberative_control | design_threshold → controller | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| revision_check_abstain | controller → controller_check | -0.228 [-0.250, -0.207] | -0.003 [-0.006, +0.000] | +0.680 [+0.621, +0.748] | +0.000 [+0.000, +0.000] |
| revision_resolve | controller → controller_resolve | -0.242 [-0.266, -0.221] | +0.098 [+0.085, +0.113] | +0.823 [+0.754, +0.901] | +0.000 [+0.000, +0.000] |
| yield_model_transfer | controller → controller@r10a_table | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Controller against design_threshold: same commit 1200/1200, same selects 1200/1200. Controller with the R10A yield model against the matched model: same commit 1200/1200, same selects 1200/1200.

### TW_tight_budget (held_out): aliases and chains common, two selects per task

Knobs: {'select_budget': '2', 'p_fault': '7/20', 'p_alias': '7/10', 'p_chain': '1/2', 'p_mirror': '3/10', 'p_conflict': '1/20'}.

u_max 3 (1200 tasks, oracle-feasible 1121):

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_follow | 1122 | 873 | 249 | 0.207 | 0.222 | 24 | 1.69 | 1.93 | 7.1 [10.5] | 0.020 |
| dedup_certified | 1074 | 836 | 238 | 0.198 | 0.222 | 59 | 1.69 | 1.86 | 6.9 [10.9] | 0.017 |
| design_threshold | 1082 | 863 | 219 | 0.182 | 0.202 | 51 | 1.21 | 3.06 | 8.8 [15.0] | 0.111 |
| controller | 1082 | 863 | 219 | 0.182 | 0.202 | 51 | 1.21 | 3.01 | 8.1 [13.0] | 0.111 |
| controller_check | 937 | 860 | 77 | 0.064 | 0.082 | 188 | 1.21 | 5.39 | 10.7 [17.5] | 0.464 |
| controller_resolve | 546 | 508 | 38 | 0.032 | 0.070 | 575 | 1.57 | 4.32 | 11.4 [17.9] | 0.250 |
| controller@r10a_table | 1082 | 863 | 219 | 0.182 | 0.202 | 51 | 1.21 | 3.01 | 8.0 [12.3] | 0.111 |
| oracle | 1121 | 1119 | 2 | 0.002 | 0.002 | 0 | – | – | – [–] | 0.927 |

| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.009 [-0.014, -0.004] | -0.031 [-0.041, -0.019] | -0.003 [-0.020, +0.015] | +0.000 [+0.000, +0.000] |
| stop_rule_vs_exhaustive | dedup_certified → design_threshold | -0.016 [-0.026, -0.005] | +0.022 [+0.011, +0.033] | +0.094 [+0.050, +0.137] | -0.480 [-0.509, -0.451] |
| deliberative_control | design_threshold → controller | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.003 [-0.007, -0.001] |
| revision_check_abstain | controller → controller_check | -0.118 [-0.138, -0.101] | -0.003 [-0.006, +0.000] | +0.352 [+0.302, +0.411] | +0.000 [+0.000, +0.000] |
| revision_resolve | controller → controller_resolve | -0.151 [-0.173, -0.131] | -0.296 [-0.323, -0.268] | +0.138 [+0.071, +0.214] | +0.365 [+0.339, +0.393] |
| yield_model_transfer | controller → controller@r10a_table | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Controller against design_threshold: same commit 1200/1200, same selects 1196/1200. Controller with the R10A yield model against the matched model: same commit 1200/1200, same selects 1200/1200.

u_max 6 (1200 tasks, oracle-feasible 1192):

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_follow | 1194 | 931 | 263 | 0.219 | 0.220 | 2 | 1.69 | 1.99 | 7.4 [11.2] | 0.034 |
| dedup_certified | 1157 | 903 | 254 | 0.212 | 0.220 | 38 | 1.69 | 1.93 | 7.0 [10.5] | 0.033 |
| design_threshold | 1168 | 950 | 218 | 0.182 | 0.187 | 27 | 1.02 | 2.94 | 7.5 [13.2] | 0.196 |
| controller | 1168 | 950 | 218 | 0.182 | 0.187 | 27 | 1.02 | 2.97 | 7.2 [10.6] | 0.196 |
| controller_check | 1026 | 947 | 79 | 0.066 | 0.077 | 169 | 1.02 | 5.30 | 9.9 [16.0] | 0.541 |
| controller_resolve | 1068 | 1004 | 64 | 0.053 | 0.060 | 127 | 1.02 | 5.40 | 10.1 [16.5] | 0.626 |
| controller@r10a_table | 1168 | 950 | 218 | 0.182 | 0.187 | 27 | 1.02 | 2.97 | 7.5 [11.6] | 0.196 |
| oracle | 1192 | 1190 | 2 | 0.002 | 0.002 | 0 | – | – | – [–] | 0.987 |

| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.007 [-0.013, -0.003] | -0.023 [-0.034, -0.013] | -0.001 [-0.018, +0.018] | +0.000 [+0.000, +0.000] |
| stop_rule_vs_exhaustive | dedup_certified → design_threshold | -0.030 [-0.044, -0.017] | +0.039 [+0.025, +0.054] | +0.163 [+0.109, +0.223] | -0.672 [-0.694, -0.647] |
| deliberative_control | design_threshold → controller | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| revision_check_abstain | controller → controller_check | -0.116 [-0.131, -0.100] | -0.003 [-0.006, +0.000] | +0.345 [+0.298, +0.392] | +0.000 [+0.000, +0.000] |
| revision_resolve | controller → controller_resolve | -0.128 [-0.146, -0.112] | +0.045 [+0.032, +0.060] | +0.430 [+0.369, +0.495] | +0.000 [+0.000, +0.000] |
| yield_model_transfer | controller → controller@r10a_table | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Controller against design_threshold: same commit 1200/1200, same selects 1200/1200. Controller with the R10A yield model against the matched model: same commit 1200/1200, same selects 1200/1200.

### TW_rich_budget (held_out): mirrors common, faults rarer, eight selects per task

Knobs: {'select_budget': '8', 'p_fault': '1/5', 'p_alias': '1/2', 'p_chain': '2/5', 'p_mirror': '3/5', 'p_conflict': '1/50'}.

u_max 3 (1200 tasks, oracle-feasible 1106):

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_follow | 1142 | 987 | 155 | 0.129 | 0.136 | 0 | 1.72 | 1.95 | 7.9 [12.4] | 0.349 |
| dedup_certified | 1094 | 949 | 145 | 0.121 | 0.133 | 21 | 1.72 | 1.89 | 7.5 [12.0] | 0.342 |
| design_threshold | 1098 | 965 | 133 | 0.111 | 0.121 | 17 | 1.19 | 3.07 | 9.3 [14.8] | 0.412 |
| controller | 1098 | 965 | 133 | 0.111 | 0.121 | 17 | 1.19 | 3.02 | 9.8 [344.8] | 0.412 |
| controller_check | 1011 | 964 | 47 | 0.039 | 0.046 | 98 | 1.19 | 5.60 | 14.4 [356.9] | 0.626 |
| controller_resolve | 666 | 639 | 27 | 0.022 | 0.041 | 440 | 1.56 | 4.70 | 15.3 [443.2] | 0.387 |
| controller@r10a_table | 1098 | 965 | 133 | 0.111 | 0.121 | 17 | 1.19 | 3.02 | 9.9 [411.7] | 0.412 |
| oracle | 1106 | 1106 | 0 | 0.000 | 0.000 | 0 | – | – | – [–] | 0.922 |

| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.008 [-0.013, -0.003] | -0.032 [-0.044, -0.020] | -0.007 [-0.028, +0.012] | +0.000 [+0.000, +0.000] |
| stop_rule_vs_exhaustive | dedup_certified → design_threshold | -0.010 [-0.017, -0.003] | +0.013 [+0.007, +0.020] | +0.070 [+0.045, +0.098] | -0.532 [-0.572, -0.496] |
| deliberative_control | design_threshold → controller | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| revision_check_abstain | controller → controller_check | -0.072 [-0.089, -0.054] | -0.001 [-0.003, +0.000] | +0.214 [+0.162, +0.268] | +0.000 [+0.000, +0.000] |
| revision_resolve | controller → controller_resolve | -0.088 [-0.107, -0.070] | -0.272 [-0.292, -0.251] | -0.025 [-0.084, +0.036] | +0.367 [+0.334, +0.401] |
| yield_model_transfer | controller → controller@r10a_table | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Controller against design_threshold: same commit 1200/1200, same selects 1200/1200. Controller with the R10A yield model against the matched model: same commit 1200/1200, same selects 1200/1200.

u_max 6 (1200 tasks, oracle-feasible 1195):

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_follow | 1197 | 1040 | 157 | 0.131 | 0.131 | 0 | 1.72 | 2.00 | 8.1 [12.2] | 0.388 |
| dedup_certified | 1176 | 1026 | 150 | 0.125 | 0.128 | 21 | 1.72 | 1.96 | 7.4 [11.2] | 0.394 |
| design_threshold | 1182 | 1048 | 134 | 0.112 | 0.113 | 15 | 1.02 | 2.97 | 8.5 [15.1] | 0.487 |
| controller | 1182 | 1048 | 134 | 0.112 | 0.113 | 15 | 1.02 | 2.99 | 9.9 [372.6] | 0.487 |
| controller_check | 1096 | 1047 | 49 | 0.041 | 0.045 | 101 | 1.02 | 5.55 | 13.1 [350.1] | 0.699 |
| controller_resolve | 1132 | 1092 | 40 | 0.033 | 0.035 | 65 | 1.02 | 5.63 | 13.7 [353.7] | 0.759 |
| controller@r10a_table | 1182 | 1048 | 134 | 0.112 | 0.113 | 15 | 1.02 | 2.99 | 9.6 [407.7] | 0.487 |
| oracle | 1195 | 1195 | 0 | 0.000 | 0.000 | 0 | – | – | – [–] | 0.996 |

| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.006 [-0.010, -0.002] | -0.012 [-0.022, -0.003] | +0.006 [-0.014, +0.023] | +0.000 [+0.000, +0.000] |
| stop_rule_vs_exhaustive | dedup_certified → design_threshold | -0.013 [-0.020, -0.007] | +0.018 [+0.012, +0.025] | +0.094 [+0.068, +0.120] | -0.706 [-0.762, -0.657] |
| deliberative_control | design_threshold → controller | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| revision_check_abstain | controller → controller_check | -0.071 [-0.087, -0.056] | -0.001 [-0.003, +0.000] | +0.212 [+0.166, +0.262] | +0.000 [+0.000, +0.000] |
| revision_resolve | controller → controller_resolve | -0.078 [-0.095, -0.062] | +0.037 [+0.028, +0.046] | +0.272 [+0.216, +0.330] | +0.000 [+0.000, +0.000] |
| yield_model_transfer | controller → controller@r10a_table | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Controller against design_threshold: same commit 1200/1200, same selects 1200/1200. Controller with the R10A yield model against the matched model: same commit 1200/1200, same selects 1200/1200.

Tower checks over 80 (world, seed) pairs: only counters differ 80; revision_checks = 2 × selects 80; other counters equal 80; continuation equal 80; typed pages 80; 90521 clock-checked selects.

Checks: true (evaluation bank), no consumed seed True. Wall time 2105.9 s.

