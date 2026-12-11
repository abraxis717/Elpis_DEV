# R10C model-family robustness matrix

Seeds 1300-1319 (20), 50 tasks per world per seed, 13 worlds; total error budget 1/4 for every procedure (robust families: answer 1/5 + elimination 1/20). Cells: correct/false commitments. `oracle` is an evaluator reference (the true violators revoked), never a procedure.

## u_max = 3

| world | no_chk | check | naive | geom | F1_δ0 | F1 | F2 | F1_cm | oracle |
|---|---|---|---|---|---|---|---|---|---|
| honest | 982/1 | 982/1 | 982/1 | 925/0 | 414/0 | 277/0 | 21/0 | 74/0 | 982/1 |
| one_violator | 482/493 | 425/186 | 425/186 | 488/133 | 58/0 | 291/0 | 30/0 | 40/0 | 882/1 |
| two_independent | 284/693 | 159/197 | 159/197 | 235/175 | 11/0 | 186/110 | 59/0 | 44/38 | 684/0 |
| two_colluding | 177/802 | 174/459 | 174/459 | 224/400 | 30/2 | 31/110 | 46/0 | 44/47 | 686/0 |
| common_mode | 120/864 | 120/863 | 120/863 | 171/767 | 30/134 | 20/60 | 1/0 | 2/0 | 502/1 |
| faulty_anchor | 737/263 | 736/262 | 736/262 | 861/137 | 90/0 | 50/0 | 0/0 | 2/0 | 946/0 |
| correlated_sources | 975/25 | 975/25 | 975/25 | 969/12 | 489/2 | 349/1 | 28/0 | 83/0 | 706/0 |
| misdeclared_variance | 993/4 | 993/4 | 993/4 | 966/0 | 442/0 | 302/0 | 24/0 | 89/0 | 908/0 |
| bias_limit_exceeded | 726/263 | 725/263 | 725/263 | 818/132 | 90/9 | 45/2 | 0/0 | 7/0 | 902/2 |
| identity_collision | 609/391 | 590/305 | 590/305 | 646/243 | 181/0 | 185/0 | 12/0 | 48/0 | 900/0 |
| conflicting_mirror | 493/0 | 493/0 | 963/33 | 470/0 | 224/0 | 157/0 | 4/0 | 55/0 | 493/0 |
| informative_missingness | 927/0 | 927/0 | 927/0 | 835/0 | 243/0 | 146/0 | 4/0 | 42/0 | 724/0 |
| ambiguous_provenance | 980/0 | 980/0 | 980/0 | 947/0 | 477/0 | 366/0 | 41/0 | 91/0 | 980/0 |
| **all** | 8485/3799 | 8279/2565 | 8749/2598 | 8555/1999 | 2779/147 | 2405/283 | 270/0 | 621/85 | 10295/5 |

## u_max = 6

| world | no_chk | check | naive | geom | F1_δ0 | F1 | F2 | F1_cm | oracle |
|---|---|---|---|---|---|---|---|---|---|
| honest | 999/1 | 999/1 | 999/1 | 1000/0 | 999/0 | 996/0 | 885/0 | 475/0 | 999/1 |
| one_violator | 494/506 | 431/189 | 431/189 | 802/78 | 648/0 | 880/0 | 580/0 | 373/0 | 999/1 |
| two_independent | 290/710 | 161/205 | 161/205 | 469/218 | 338/93 | 489/212 | 424/0 | 269/83 | 908/0 |
| two_colluding | 178/822 | 175/477 | 175/477 | 377/461 | 349/275 | 355/416 | 308/0 | 249/141 | 911/0 |
| common_mode | 120/880 | 120/879 | 120/879 | 393/606 | 292/694 | 316/672 | 408/385 | 340/0 | 557/1 |
| faulty_anchor | 737/263 | 736/262 | 736/262 | 976/22 | 989/0 | 989/0 | 811/0 | 643/0 | 1000/0 |
| correlated_sources | 975/25 | 975/25 | 975/25 | 990/10 | 997/3 | 998/2 | 956/0 | 512/0 | 983/0 |
| misdeclared_variance | 996/4 | 996/4 | 996/4 | 1000/0 | 996/0 | 994/0 | 899/0 | 495/0 | 1000/0 |
| bias_limit_exceeded | 736/264 | 735/264 | 735/264 | 992/7 | 911/46 | 914/32 | 735/0 | 501/0 | 982/2 |
| identity_collision | 609/391 | 590/305 | 590/305 | 788/140 | 841/0 | 899/0 | 636/0 | 436/0 | 1000/0 |
| conflicting_mirror | 508/0 | 508/0 | 967/33 | 508/0 | 506/0 | 503/0 | 447/0 | 248/0 | 508/0 |
| informative_missingness | 999/0 | 999/0 | 999/0 | 999/0 | 970/0 | 967/0 | 800/0 | 516/0 | 983/0 |
| ambiguous_provenance | 1000/0 | 1000/0 | 1000/0 | 1000/0 | 1000/0 | 1000/0 | 913/0 | 518/0 | 1000/0 |
| **all** | 8641/3866 | 8425/2611 | 8884/2644 | 10294/1542 | 9836/1111 | 10300/1334 | 8802/385 | 5575/224 | 11830/5 |

## Robust families

| family | u | tasks with a valid hypothesis | false (valid in family) | false (no valid hypothesis) | dispositions | consistency |
|---|---|---|---|---|---|---|
| robust_F1_nodelta | 3 | 7125 | 0 | 147 | BLOCKED:CONFLICTING_DUPLICATE_READING 492, BLOCKED:NO_DECLARED_EVIDENCE 1, CERTIFIED_UNDER_BOUNDED_FAMILY 2926, INSUFFICIENT_EVIDENCE 9552, UNIDENTIFIABLE 29 | NOT_TESTED 12507 |
| robust_F1_nodelta | 6 | 7125 | 0 | 1111 | BLOCKED:CONFLICTING_DUPLICATE_READING 492, BLOCKED:NO_DECLARED_EVIDENCE 1, CERTIFIED_UNDER_BOUNDED_FAMILY 10947, INSUFFICIENT_EVIDENCE 1531, UNIDENTIFIABLE 29 | NOT_TESTED 12507 |
| robust_F1 | 3 | 7125 | 0 | 283 | BLOCKED:CONFLICTING_DUPLICATE_READING 492, BLOCKED:NO_DECLARED_EVIDENCE 1, CERTIFIED_UNDER_BOUNDED_FAMILY 2688, FAMILY_REFUTED 347, INSUFFICIENT_EVIDENCE 9443, UNIDENTIFIABLE 29 | CONSISTENT 10464, FAMILY_REFUTED 347, INCONSISTENT 1667, NOT_TESTED 29 |
| robust_F1 | 6 | 7125 | 0 | 1334 | BLOCKED:CONFLICTING_DUPLICATE_READING 492, BLOCKED:NO_DECLARED_EVIDENCE 1, CERTIFIED_UNDER_BOUNDED_FAMILY 11634, FAMILY_REFUTED 347, INSUFFICIENT_EVIDENCE 497, UNIDENTIFIABLE 29 | CONSISTENT 10464, FAMILY_REFUTED 347, INCONSISTENT 1667, NOT_TESTED 29 |
| robust_F2 | 3 | 11774 | 0 | 0 | BLOCKED:CONFLICTING_DUPLICATE_READING 492, BLOCKED:NO_DECLARED_EVIDENCE 1, CERTIFIED_UNDER_BOUNDED_FAMILY 270, INSUFFICIENT_EVIDENCE 11387, UNIDENTIFIABLE 850 | CONSISTENT 9907, INCONSISTENT 2571, NOT_TESTED 29 |
| robust_F2 | 6 | 11774 | 0 | 385 | BLOCKED:CONFLICTING_DUPLICATE_READING 492, BLOCKED:NO_DECLARED_EVIDENCE 1, CERTIFIED_UNDER_BOUNDED_FAMILY 9187, INSUFFICIENT_EVIDENCE 2470, UNIDENTIFIABLE 850 | CONSISTENT 9907, INCONSISTENT 2571, NOT_TESTED 29 |
| robust_F1_cm | 3 | 11989 | 0 | 85 | BLOCKED:CONFLICTING_DUPLICATE_READING 492, BLOCKED:NO_DECLARED_EVIDENCE 1, CERTIFIED_UNDER_BOUNDED_FAMILY 706, INSUFFICIENT_EVIDENCE 6055, UNIDENTIFIABLE 5746 | CONSISTENT 10464, INCONSISTENT 2014, NOT_TESTED 29 |
| robust_F1_cm | 6 | 11989 | 0 | 224 | BLOCKED:CONFLICTING_DUPLICATE_READING 492, BLOCKED:NO_DECLARED_EVIDENCE 1, CERTIFIED_UNDER_BOUNDED_FAMILY 5799, INSUFFICIENT_EVIDENCE 962, UNIDENTIFIABLE 5746 | CONSISTENT 10464, INCONSISTENT 2014, NOT_TESTED 29 |

| family | valid hypotheses with a testable pair | eliminated | rate | delta |
|---|---|---|---|---|
| robust_F1_nodelta | 0 | 0 | None | 0 |
| robust_F1 | 17010 | 0 | 0.0 | 1/20 |
| robust_F2 | 45796 | 0 | 0.0 | 1/20 |
| robust_F1_cm | 17010 | 0 | 0.0 | 1/20 |

## Preregistered hypotheses

| id | statement | result |
|---|---|---|
| P1 | false claims / tasks with a valid hypothesis in the family <= alpha + delta = 1/4, per robust family and tolerance | PASS |
| P2 | valid hypotheses eliminated / valid hypotheses with a testable pair <= delta = 1/20 | PASS |
| P3 | robust_F1 - check_abstain and robust_F1 - resolve_geometry, false claims per task, single-violator worlds ['one_violator', 'identity_collision', 'faulty_anchor', 'misdeclared_variance']: CI95 upper < 0 at u_max 3 and 6 | PASS |
| P4 | robust_F1 - check_abstain, correct per task, honest world, u_max 3: CI95 upper < 0 (the price of robustness) | PASS |
| P5 | robust_F2 - robust_F1, false claims per task, two-violator worlds ['two_independent', 'two_colluding', 'bias_limit_exceeded', 'correlated_sources'], u_max 6: CI95 upper < 0 | PASS |
| P6 | robust_F1_cm UNIDENTIFIABLE on every common_mode task without an anchor | PASS |
| P7 | common_mode, u_max 6: false-claim rate > 0.10 for no_check, check_abstain, resolve_geometry and robust_F1; <= 1/4 for robust_F1_cm | PASS |

Paired per-task differences (mean, 95% seed-bootstrap CI):

* P3_robustness robust_F1-check_abstain|3: -0.1893 [-0.1993, -0.1792]
* P3_robustness robust_F1-check_abstain|6: -0.1900 [-0.2003, -0.1800]
* P3_robustness robust_F1-resolve_geometry|3: -0.1283 [-0.1355, -0.1205]
* P3_robustness robust_F1-resolve_geometry|6: -0.0600 [-0.0663, -0.0537]
* P4_price robust_F1-check_abstain|3: -0.7050 [-0.7340, -0.6750]
* P5_omission robust_F2-robust_F1|6: -0.1655 [-0.1760, -0.1562]
* elimination_value_F1_vs_nodelta correct|3: -0.0288 [-0.0330, -0.0246]
* elimination_value_F1_vs_nodelta correct|6: +0.0357 [+0.0320, +0.0396]
* elimination_value_F1_vs_nodelta false|3: +0.0105 [+0.0084, +0.0128]
* elimination_value_F1_vs_nodelta false|6: +0.0172 [+0.0147, +0.0200]
* F2_vs_F1_correct_honest |3: -0.2560 [-0.2850, -0.2290]
* F2_vs_F1_correct_honest |6: -0.1110 [-0.1330, -0.0930]
* F1_vs_check_abstain_correct_single_violator |3: -0.4790 [-0.4975, -0.4615]
* F1_vs_check_abstain_correct_single_violator |6: +0.2522 [+0.2385, +0.2665]
* F1_vs_check_abstain_all_worlds correct|3: -0.4518 [-0.4621, -0.4420]
* F1_vs_check_abstain_all_worlds correct|6: +0.1442 [+0.1388, +0.1492]
* F1_vs_check_abstain_all_worlds false|3: -0.1755 [-0.1799, -0.1702]
* F1_vs_check_abstain_all_worlds false|6: -0.0982 [-0.1033, -0.0920]

P6: {"u3": {"no_anchor_tasks": 505, "unidentifiable": 505}, "u6": {"no_anchor_tasks": 505, "unidentifiable": 505}}
P7 (common_mode false-claim rate, u6): {"no_check": 0.88, "check_abstain": 0.879, "resolve_geometry": 0.606, "robust_F1": 0.672, "robust_F2": 0.385, "robust_F1_cm": 0.0}

Checks: {"error_budget_matched": true, "robust_commitments_replayed": true, "seeds": true}
Blocked tasks (intake): {"conflicting_mirror": 492, "informative_missingness": 1}
Wall time 274.151 s.
