# R9F active-coupling matrix (generated)

Suite seed 9, 150 tasks, archive 1466 pages (46912 bytes); Tower seed 3, random weights.

## u_max = 3 (alpha = 1/4)

Oracle-feasible tasks (fixed time, honest evidence): 134 of 150; feasible at union look 1: 111.

| policy | commit | correct | supported correct | false claim | abstain | abstain on feasible | selects | BunnyNet evals | revocations | ms/task |
|---|---|---|---|---|---|---|---|---|---|---|
| single_pool | 121 | 101 | 75 | 20 | 29 | 16 | 150 | 268 | 0 | 5.249 |
| follow_pool | 138 | 112 | 79 | 26 | 12 | 0 | 232 | 287 | 0 | 6.757 |
| empirical | 80 | 61 | 0 | 19 | 70 | 62 | 232 | 0 | 0 | 2.252 |
| ralph_no_check | 130 | 109 | 109 | 21 | 20 | 6 | 175 | 444 | 0 | 9.088 |
| ralph_check_abstain | 112 | 109 | 109 | 3 | 38 | 22 | 175 | 812 | 0 | 11.41 |
| ralph_resolve | 94 | 91 | 91 | 3 | 56 | 40 | 209 | 856 | 12 | 13.332 |

| policy | commits relying on double-counted copies | commits using undeclared sources | selects with no new reading | aliases followed | refused records |
|---|---|---|---|---|---|
| single_pool | 28 | 0 | 2 | 0 | 5 |
| follow_pool | 38 | 0 | 5 | 82 | 6 |
| empirical | 0 | 28 | 6 | 82 | 6 |
| ralph_no_check | 0 | 0 | 4 | 25 | 5 |
| ralph_check_abstain | 0 | 0 | 4 | 25 | 5 |
| ralph_resolve | 0 | 0 | 5 | 59 | 5 |

Honest world (no faulty source retrieved) and fault world, correct / false / abstain:

| world | tasks | single_pool | follow_pool | empirical | ralph_no_check | ralph_check_abstain | ralph_resolve |
|---|---|---|---|---|---|---|---|
| honest_world | 118 | 94/0/24 | 107/0/11 | 57/18/43 | 101/0/17 | 101/0/17 | 85/0/33 |
| fault_world | 32 | 7/20/5 | 5/26/1 | 4/1/27 | 8/21/3 | 8/3/21 | 6/3/23 |

False claims and abstentions by tag (correct / false / abstain):

| tag | tasks | single_pool | follow_pool | empirical | ralph_no_check | ralph_check_abstain | ralph_resolve |
|---|---|---|---|---|---|---|---|
| alias | 68 | 41/5/22 | 52/11/5 | 22/10/36 | 52/8/8 | 52/1/15 | 39/1/28 |
| alias_evidence | 67 | 40/5/22 | 51/11/5 | 22/10/35 | 51/8/8 | 51/1/15 | 38/1/28 |
| chain | 14 | 8/1/5 | 12/1/1 | 7/2/5 | 11/1/2 | 11/0/3 | 8/0/6 |
| conflict | 7 | 5/0/2 | 6/0/1 | 2/0/5 | 0/0/7 | 0/0/7 | 0/0/7 |
| fault | 32 | 7/20/5 | 5/26/1 | 4/1/27 | 8/21/3 | 8/3/21 | 6/3/23 |
| fault_silent | 16 | 14/0/2 | 14/0/2 | 9/2/5 | 13/0/3 | 13/0/3 | 12/0/4 |
| mirror | 37 | 27/4/6 | 29/5/3 | 14/6/17 | 28/2/7 | 28/0/9 | 24/0/13 |
| no_declared | 1 | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 |
| undeclared | 82 | 58/7/17 | 63/13/6 | 22/6/54 | 62/10/10 | 62/2/18 | 51/2/29 |

Faulty tasks by |offset| (ralph_check_abstain | ralph_resolve):

* 3-5: {'faulty_not_retrieved_commit:CORRECT': 1, 'undetected_commit:CORRECT': 2} | {'faulty_not_retrieved_commit:CORRECT': 1, 'undetected_commit:CORRECT': 2}
* 6-11: {'undetected_commit:CORRECT': 2, 'undetected_commit:FALSE_CLAIM': 1} | {'undetected_abstain:ABSTAIN': 1, 'undetected_commit:CORRECT': 2}
* 12-19: {'contradiction_abstain:ABSTAIN': 8, 'faulty_not_retrieved_commit:CORRECT': 2, 'undetected_abstain:ABSTAIN': 2, 'undetected_commit:FALSE_CLAIM': 2} | {'contradiction_abstain:ABSTAIN': 5, 'revoked_faulty:ABSTAIN': 4, 'undetected_abstain:ABSTAIN': 2, 'undetected_commit:FALSE_CLAIM': 3}
* 20-30: {'contradiction_abstain:ABSTAIN': 11, 'faulty_not_retrieved_commit:CORRECT': 1} | {'contradiction_abstain:ABSTAIN': 3, 'faulty_not_retrieved_commit:CORRECT': 1, 'revoked_faulty:ABSTAIN': 8}

## u_max = 6 (alpha = 1/4)

Oracle-feasible tasks (fixed time, honest evidence): 147 of 150; feasible at union look 1: 147.

| policy | commit | correct | supported correct | false claim | abstain | abstain on feasible | selects | BunnyNet evals | revocations | ms/task |
|---|---|---|---|---|---|---|---|---|---|---|
| single_pool | 147 | 124 | 95 | 23 | 3 | 1 | 150 | 294 | 0 | 5.513 |
| follow_pool | 149 | 122 | 85 | 27 | 1 | 0 | 232 | 298 | 0 | 7.149 |
| empirical | 121 | 84 | 0 | 37 | 29 | 27 | 232 | 0 | 0 | 2.399 |
| ralph_no_check | 143 | 119 | 119 | 24 | 7 | 6 | 152 | 435 | 0 | 8.213 |
| ralph_check_abstain | 125 | 119 | 119 | 6 | 25 | 24 | 152 | 792 | 0 | 10.79 |
| ralph_resolve | 134 | 128 | 128 | 6 | 16 | 15 | 152 | 811 | 10 | 10.776 |

| policy | commits relying on double-counted copies | commits using undeclared sources | selects with no new reading | aliases followed | refused records |
|---|---|---|---|---|---|
| single_pool | 31 | 0 | 2 | 0 | 5 |
| follow_pool | 42 | 0 | 5 | 82 | 6 |
| empirical | 0 | 63 | 6 | 82 | 6 |
| ralph_no_check | 0 | 0 | 2 | 2 | 5 |
| ralph_check_abstain | 0 | 0 | 2 | 2 | 5 |
| ralph_resolve | 0 | 0 | 2 | 2 | 5 |

Honest world (no faulty source retrieved) and fault world, correct / false / abstain:

| world | tasks | single_pool | follow_pool | empirical | ralph_no_check | ralph_check_abstain | ralph_resolve |
|---|---|---|---|---|---|---|---|
| honest_world | 118 | 116/0/2 | 117/0/1 | 74/32/12 | 111/0/7 | 111/0/7 | 111/0/7 |
| fault_world | 32 | 8/23/1 | 5/27/0 | 10/5/17 | 8/24/0 | 8/6/18 | 17/6/9 |

False claims and abstentions by tag (correct / false / abstain):

| tag | tasks | single_pool | follow_pool | empirical | ralph_no_check | ralph_check_abstain | ralph_resolve |
|---|---|---|---|---|---|---|---|
| alias | 68 | 58/8/2 | 56/12/0 | 32/23/13 | 57/9/2 | 57/3/8 | 59/3/6 |
| alias_evidence | 67 | 57/8/2 | 55/12/0 | 32/22/13 | 56/9/2 | 56/3/8 | 58/3/6 |
| chain | 14 | 13/1/0 | 13/1/0 | 9/3/2 | 13/1/0 | 13/0/1 | 13/0/1 |
| conflict | 7 | 7/0/0 | 7/0/0 | 3/1/3 | 1/0/6 | 1/0/6 | 1/0/6 |
| fault | 32 | 8/23/1 | 5/27/0 | 10/5/17 | 8/24/0 | 8/6/18 | 17/6/9 |
| fault_silent | 16 | 16/0/0 | 16/0/0 | 11/2/3 | 14/0/2 | 14/0/2 | 14/0/2 |
| mirror | 37 | 32/4/1 | 32/5/0 | 20/10/7 | 32/4/1 | 32/1/4 | 33/1/3 |
| no_declared | 1 | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 |
| undeclared | 82 | 71/10/1 | 69/13/0 | 40/23/19 | 68/10/4 | 68/3/11 | 70/3/9 |

Faulty tasks by |offset| (ralph_check_abstain | ralph_resolve):

* 3-5: {'faulty_not_retrieved_commit:CORRECT': 1, 'undetected_commit:CORRECT': 2} | {'faulty_not_retrieved_commit:CORRECT': 1, 'undetected_commit:CORRECT': 2}
* 6-11: {'faulty_not_retrieved_commit:CORRECT': 1, 'undetected_commit:CORRECT': 1, 'undetected_commit:FALSE_CLAIM': 1} | {'faulty_not_retrieved_commit:CORRECT': 1, 'undetected_commit:CORRECT': 1, 'undetected_commit:FALSE_CLAIM': 1}
* 12-19: {'contradiction_abstain:ABSTAIN': 7, 'faulty_not_retrieved_commit:CORRECT': 2, 'undetected_commit:FALSE_CLAIM': 5} | {'contradiction_abstain:ABSTAIN': 5, 'faulty_not_retrieved_commit:CORRECT': 2, 'revoked_faulty:CORRECT': 2, 'undetected_commit:FALSE_CLAIM': 5}
* 20-30: {'contradiction_abstain:ABSTAIN': 11, 'faulty_not_retrieved_commit:CORRECT': 1} | {'contradiction_abstain:ABSTAIN': 3, 'faulty_not_retrieved_commit:CORRECT': 1, 'revoked_faulty:ABSTAIN': 1, 'revoked_faulty:CORRECT': 7}

## Tower footprint

* Sections equal between the used Session A and the untouched twin B: ['address_bank', 'clock', 'ersa', 'history', 'index', 'prediction', 'query', 'trace']
* revision_checks A - B = 4486 = 2 x 2243 RALPH selects: True
* Continuation (decode, tool ingest, harness select) identical on A and B: True
* Tower native typed path for the active query: {'termination': 'HOP_BUDGET', 'proof_status': 'UNVERIFIED', 'commitment': 'UNSUPPORTED_TYPED_GEOMETRY', 'path': [32800, 29952, 21792]}

