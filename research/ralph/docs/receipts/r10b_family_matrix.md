# R10B finite-family matrix (generated)

Evaluation seeds 1200–1219 (20 seeds, 150 tasks each); development seeds [1000, 1001, 1002, 1003, 1004] not reported. Real Tower Session (random weights); 4523 clock-checked selects. alpha = 1/4: resolution variants answer at 1/5 and spend 1/20 on elimination; no_check and check_abstain answer at 1/4.

## u_max = 3 (3000 tasks, oracle-feasible 2790)

| variant | commits | correct | false | unjustified commits | false among justified | abstain on feasible | selective risk | mean width | commits after revocation (correct/false) |
|---|---|---|---|---|---|---|---|---|---|
| no_check | 2713 | 2092 | 621 | 712 | 1 | 123 | 0.2289 | 4.8715 | 0 (0/0) |
| check_abstain | 2262 | 2085 | 177 | 261 | 1 | 538 | 0.0782 | 4.8434 | 0 (0/0) |
| resolve_union | 1513 | 1412 | 101 | 175 | 0 | 1277 | 0.0668 | 5.4576 | 0 (0/0) |
| resolve_infinite | 1513 | 1412 | 101 | 175 | 0 | 1277 | 0.0668 | 5.4576 | 0 (0/0) |
| resolve_equal | 307 | 305 | 2 | 6 | 0 | 2484 | 0.0065 | 4.8438 | 0 (0/0) |
| resolve_geometry | 2200 | 2054 | 146 | 247 | 0 | 596 | 0.0664 | 5.4436 | 97 (97/0) |
| resolve_utility | 2200 | 2054 | 146 | 247 | 0 | 596 | 0.0664 | 5.4436 | 97 (97/0) |
| resolve_oracle_allocation | 2394 | 2234 | 160 | 247 | 0 | 402 | 0.0668 | 4.9999 | 291 (291/0) |
| oracle | 2790 | 2788 | 2 | 0 | 2 | 0 | 0.0007 | 4.8010 | – |

Honest world / fault world (correct / false / abstain):

| variant | honest | fault |
|---|---|---|
| no_check | 2000/1/219 | 92/620/68 |
| check_abstain | 2000/1/219 | 85/176/519 |
| resolve_union | 1338/0/882 | 74/101/605 |
| resolve_infinite | 1338/0/882 | 74/101/605 |
| resolve_equal | 301/0/1919 | 4/2/774 |
| resolve_geometry | 1856/0/364 | 198/146/436 |
| resolve_utility | 1856/0/364 | 198/146/436 |
| resolve_oracle_allocation | 1856/0/364 | 378/160/242 |
| oracle | 2091/1/128 | 697/1/82 |

Paired per-task differences against check_abstain and resolve_union (mean per task, 95% seed-cluster bootstrap interval):

| comparison | Δ correct | Δ false claims | Δ unjustified commits | Δ utility (λ=3) |
|---|---|---|---|---|
| check_abstain->no_check | +0.0023 [+0.0010, +0.0037] | +0.1480 [+0.1380, +0.1590] | +0.1503 [+0.1400, +0.1617] | -0.4417 [-0.4740, -0.4120] |
| check_abstain->resolve_union | -0.2243 [-0.2357, -0.2127] | -0.0253 [-0.0327, -0.0187] | -0.0287 [-0.0360, -0.0223] | -0.1483 [-0.1727, -0.1193] |
| check_abstain->resolve_infinite | -0.2243 [-0.2357, -0.2127] | -0.0253 [-0.0327, -0.0187] | -0.0287 [-0.0360, -0.0223] | -0.1483 [-0.1727, -0.1193] |
| check_abstain->resolve_equal | -0.5933 [-0.6177, -0.5703] | -0.0583 [-0.0673, -0.0497] | -0.0850 [-0.0953, -0.0753] | -0.4183 [-0.4617, -0.3743] |
| check_abstain->resolve_geometry | -0.0103 [-0.0240, +0.0027] | -0.0103 [-0.0143, -0.0067] | -0.0047 [-0.0067, -0.0027] | +0.0207 [+0.0010, +0.0407] |
| check_abstain->resolve_utility | -0.0103 [-0.0240, +0.0027] | -0.0103 [-0.0143, -0.0067] | -0.0047 [-0.0067, -0.0027] | +0.0207 [+0.0010, +0.0407] |
| resolve_union->no_check | +0.2267 [+0.2150, +0.2380] | +0.1733 [+0.1583, +0.1890] | +0.1790 [+0.1650, +0.1940] | -0.2933 [-0.3480, -0.2437] |
| resolve_union->check_abstain | +0.2243 [+0.2127, +0.2357] | +0.0253 [+0.0190, +0.0327] | +0.0287 [+0.0223, +0.0360] | +0.1483 [+0.1197, +0.1727] |
| resolve_union->resolve_infinite | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| resolve_union->resolve_equal | -0.3690 [-0.3927, -0.3477] | -0.0330 [-0.0377, -0.0283] | -0.0563 [-0.0640, -0.0487] | -0.2700 [-0.2977, -0.2430] |
| resolve_union->resolve_geometry | +0.2140 [+0.1983, +0.2297] | +0.0150 [+0.0107, +0.0200] | +0.0240 [+0.0183, +0.0303] | +0.1690 [+0.1480, +0.1900] |
| resolve_union->resolve_utility | +0.2140 [+0.1983, +0.2297] | +0.0150 [+0.0107, +0.0200] | +0.0240 [+0.0183, +0.0303] | +0.1690 [+0.1480, +0.1900] |

Families: 2857 tasks with a family (143 blocked at retrieval); sizes {'4': 1243, '5': 1023, '1': 591}; data look {'no_revocation': 2389, 'unresolved': 132, 'revoked': 336}; whole family coverable within the answer budget (sum of required allocations <= 1/5) on 342 tasks; union parity 2857/2857.

| rule | value-blind | replay ok | within budget | mean share of the all-sources member | member statuses |
|---|---|---|---|---|---|
| INFINITE_SCHEDULE | 2857 | 2857 | 2857 | 0.6058 | {'ALLOCATED': 10668, 'INADMISSIBLE_AT_ANY_ALLOCATION': 10} |
| EQUAL | 2857 | 2857 | 2857 | 0.3837 | {'ALLOCATED': 10668, 'INADMISSIBLE_AT_ANY_ALLOCATION': 10} |
| GEOMETRY | 2857 | 2857 | 2857 | 0.6798 | {'ALLOCATED': 3711, 'BUDGET_EXHAUSTED': 6957, 'INADMISSIBLE_AT_ANY_ALLOCATION': 10} |
| UTILITY | 2857 | 2857 | 2857 | 0.6798 | {'ALLOCATED': 3711, 'INADMISSIBLE_AT_ANY_ALLOCATION': 10, 'NOT_CHOSEN_BY_UTILITY': 6957} |

## u_max = 6 (3000 tasks, oracle-feasible 2986)

| variant | commits | correct | false | unjustified commits | false among justified | abstain on feasible | selective risk | mean width | commits after revocation (correct/false) |
|---|---|---|---|---|---|---|---|---|---|
| no_check | 2857 | 2213 | 644 | 742 | 1 | 135 | 0.2254 | 4.9646 | 0 (0/0) |
| check_abstain | 2389 | 2205 | 184 | 274 | 1 | 603 | 0.0770 | 4.9449 | 0 (0/0) |
| resolve_union | 2614 | 2451 | 163 | 274 | 0 | 378 | 0.0624 | 6.2610 | 225 (225/0) |
| resolve_infinite | 2614 | 2451 | 163 | 274 | 0 | 378 | 0.0624 | 6.2610 | 225 (225/0) |
| resolve_equal | 2722 | 2595 | 127 | 274 | 0 | 270 | 0.0467 | 7.2435 | 333 (333/0) |
| resolve_geometry | 2725 | 2615 | 110 | 274 | 0 | 267 | 0.0404 | 7.7334 | 336 (336/0) |
| resolve_utility | 2725 | 2615 | 110 | 274 | 0 | 267 | 0.0404 | 7.7334 | 336 (336/0) |
| resolve_oracle_allocation | 2725 | 2546 | 179 | 274 | 0 | 267 | 0.0657 | 5.1910 | 336 (336/0) |
| oracle | 2986 | 2984 | 2 | 0 | 2 | 0 | 0.0007 | 4.9359 | – |

Honest world / fault world (correct / false / abstain):

| variant | honest | fault |
|---|---|---|
| no_check | 2114/1/105 | 99/643/38 |
| check_abstain | 2114/1/105 | 91/183/506 |
| resolve_union | 2115/0/105 | 336/163/281 |
| resolve_infinite | 2115/0/105 | 336/163/281 |
| resolve_equal | 2115/0/105 | 480/127/173 |
| resolve_geometry | 2115/0/105 | 500/110/170 |
| resolve_utility | 2115/0/105 | 500/110/170 |
| resolve_oracle_allocation | 2115/0/105 | 431/179/170 |
| oracle | 2211/1/8 | 773/1/6 |

Paired per-task differences against check_abstain and resolve_union (mean per task, 95% seed-cluster bootstrap interval):

| comparison | Δ correct | Δ false claims | Δ unjustified commits | Δ utility (λ=3) |
|---|---|---|---|---|
| check_abstain->no_check | +0.0027 [+0.0010, +0.0043] | +0.1533 [+0.1430, +0.1650] | +0.1560 [+0.1450, +0.1680] | -0.4573 [-0.4910, -0.4270] |
| check_abstain->resolve_union | +0.0820 [+0.0727, +0.0907] | -0.0070 [-0.0107, -0.0037] | +0.0000 [+0.0000, +0.0000] | +0.1030 [+0.0860, +0.1213] |
| check_abstain->resolve_infinite | +0.0820 [+0.0727, +0.0907] | -0.0070 [-0.0107, -0.0037] | +0.0000 [+0.0000, +0.0000] | +0.1030 [+0.0860, +0.1213] |
| check_abstain->resolve_equal | +0.1300 [+0.1167, +0.1437] | -0.0190 [-0.0257, -0.0137] | +0.0000 [+0.0000, +0.0000] | +0.1870 [+0.1597, +0.2177] |
| check_abstain->resolve_geometry | +0.1367 [+0.1227, +0.1510] | -0.0247 [-0.0317, -0.0183] | +0.0000 [+0.0000, +0.0000] | +0.2107 [+0.1800, +0.2437] |
| check_abstain->resolve_utility | +0.1367 [+0.1227, +0.1510] | -0.0247 [-0.0317, -0.0183] | +0.0000 [+0.0000, +0.0000] | +0.2107 [+0.1800, +0.2437] |
| resolve_union->no_check | -0.0793 [-0.0877, -0.0707] | +0.1603 [+0.1480, +0.1730] | +0.1560 [+0.1450, +0.1680] | -0.5603 [-0.6063, -0.5157] |
| resolve_union->check_abstain | -0.0820 [-0.0907, -0.0727] | +0.0070 [+0.0037, +0.0107] | +0.0000 [+0.0000, +0.0000] | -0.1030 [-0.1213, -0.0860] |
| resolve_union->resolve_infinite | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| resolve_union->resolve_equal | +0.0480 [+0.0400, +0.0557] | -0.0120 [-0.0163, -0.0080] | +0.0000 [+0.0000, +0.0000] | +0.0840 [+0.0663, +0.1020] |
| resolve_union->resolve_geometry | +0.0547 [+0.0457, +0.0630] | -0.0177 [-0.0223, -0.0130] | +0.0000 [+0.0000, +0.0000] | +0.1077 [+0.0860, +0.1287] |
| resolve_union->resolve_utility | +0.0547 [+0.0457, +0.0630] | -0.0177 [-0.0223, -0.0130] | +0.0000 [+0.0000, +0.0000] | +0.1077 [+0.0860, +0.1287] |

Families: 2857 tasks with a family (143 blocked at retrieval); sizes {'4': 1243, '5': 1023, '1': 591}; data look {'no_revocation': 2389, 'unresolved': 132, 'revoked': 336}; whole family coverable within the answer budget (sum of required allocations <= 1/5) on 2857 tasks; union parity 2857/2857.

| rule | value-blind | replay ok | within budget | mean share of the all-sources member | member statuses |
|---|---|---|---|---|---|
| INFINITE_SCHEDULE | 2857 | 2857 | 2857 | 0.6079 | {'ALLOCATED': 10678} |
| EQUAL | 2857 | 2857 | 2857 | 0.3872 | {'ALLOCATED': 10678} |
| GEOMETRY | 2857 | 2857 | 2857 | 0.3394 | {'ALLOCATED': 10678} |
| UTILITY | 2857 | 2857 | 2857 | 0.3394 | {'ALLOCATED': 10678} |

## Tower footprint

* seeds: 20; grammar ok 20; only counters differ 20; revision_checks = 2 × selects 20; continuation equal 20
