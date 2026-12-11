# R10A fair matrix (generated)

Evaluation seeds 1100–1119 (20 seeds, 150 tasks each); development seeds [1000, 1001, 1002, 1003, 1004] not reported. Real Tower Session (random weights); 306241 clock-checked selects.

## u_max = 3, alpha = 1/4 (3000 tasks, oracle-feasible 2796)

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | abstain on infeasible | justified | false among justified | assumptions violated | legacy supported correct | mean |err| | mean width | selects | ms/task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive_single | 2557 | 2003 | 554 | 0.1847 | 0.2167 | 284 | 159 | 1391 | 1 | 1166 | 1442 | 2.4981 | 4.9805 | 3000 | 4.9690 |
| naive_follow | 2871 | 2213 | 658 | 0.2193 | 0.2292 | 0 | 129 | 1384 | 1 | 1487 | 1451 | 2.5051 | 4.8377 | 4518 | 6.3750 |
| empirical | 1619 | 1189 | 430 | 0.1433 | 0.2656 | 1242 | 139 | 0 | 0 | 0 | 0 | 1.0251 | 2.8234 | 4518 | 1.8520 |
| dedup_pool | 2863 | 1506 | 1357 | 0.4523 | 0.4740 | 114 | 23 | 0 | 0 | 2476 | 1506 | 2.5318 | 2.1804 | 4518 | 5.6320 |
| dedup_certified | 2724 | 2103 | 621 | 0.2070 | 0.2280 | 114 | 162 | 2007 | 1 | 717 | 2103 | 2.4951 | 4.8897 | 4518 | 5.9660 |
| fixed_budget_1 | 2435 | 1910 | 525 | 0.1750 | 0.2156 | 386 | 179 | 1838 | 1 | 597 | 1910 | 2.4861 | 5.0233 | 3000 | 4.6020 |
| design_threshold | 2739 | 2154 | 585 | 0.1950 | 0.2136 | 99 | 162 | 2068 | 1 | 671 | 2154 | 2.4976 | 5.0617 | 3432 | 8.3160 |
| controller | 2739 | 2154 | 585 | 0.1950 | 0.2136 | 99 | 162 | 2068 | 1 | 671 | 2154 | 2.4976 | 5.0617 | 3428 | 12.5550 |
| controller_check | 2330 | 2153 | 177 | 0.0590 | 0.0760 | 475 | 195 | 2068 | 1 | 262 | 2153 | 1.1224 | 5.0476 | 3428 | 10.0370 |
| controller_resolve | 1493 | 1380 | 113 | 0.0377 | 0.0757 | 1303 | 204 | 1300 | 0 | 193 | 1380 | 1.0829 | 5.5165 | 4199 | 15.5790 |
| ralph_check_abstain | 2330 | 2153 | 177 | 0.0590 | 0.0760 | 475 | 195 | 2068 | 1 | 262 | 2153 | 1.1224 | 5.0476 | 3432 | 11.6310 |
| ralph_resolve | 1856 | 1718 | 138 | 0.0460 | 0.0744 | 940 | 204 | 1634 | 0 | 222 | 1718 | 1.0688 | 5.3655 | 4021 | 13.2310 |
| oracle | 2796 | 2793 | 3 | 0.0010 | 0.0011 | 0 | 204 | 2796 | 3 | 0 | 2793 | 0.7682 | 4.8259 | 0 | – |

Utility (sum over tasks; lambda = false-claim penalty, c = cost per select):

| policy | lambda=1,c=0 | lambda=1,c=1/20 | lambda=3,c=0 | lambda=3,c=1/20 | lambda=9,c=0 | lambda=9,c=1/20 |
|---|---|---|---|---|---|---|
| naive_single | 1449.00 | 1299.00 | 341.00 | 191.00 | -2983.00 | -3133.00 |
| naive_follow | 1555.00 | 1329.10 | 239.00 | 13.10 | -3709.00 | -3934.90 |
| empirical | 759.00 | 533.10 | -101.00 | -326.90 | -2681.00 | -2906.90 |
| dedup_pool | 149.00 | -76.90 | -2565.00 | -2790.90 | -10707.00 | -10932.90 |
| dedup_certified | 1482.00 | 1256.10 | 240.00 | 14.10 | -3486.00 | -3711.90 |
| fixed_budget_1 | 1385.00 | 1235.00 | 335.00 | 185.00 | -2815.00 | -2965.00 |
| design_threshold | 1569.00 | 1397.40 | 399.00 | 227.40 | -3111.00 | -3282.60 |
| controller | 1569.00 | 1397.60 | 399.00 | 227.60 | -3111.00 | -3282.40 |
| controller_check | 1976.00 | 1804.60 | 1622.00 | 1450.60 | 560.00 | 388.60 |
| controller_resolve | 1267.00 | 1057.05 | 1041.00 | 831.05 | 363.00 | 153.05 |
| ralph_check_abstain | 1976.00 | 1804.40 | 1622.00 | 1450.40 | 560.00 | 388.40 |
| ralph_resolve | 1580.00 | 1378.95 | 1304.00 | 1102.95 | 476.00 | 274.95 |
| oracle | 2790.00 | 2790.00 | 2784.00 | 2784.00 | 2766.00 | 2766.00 |

Paired per-task differences (with − without), mean per task with a 95% seed-cluster bootstrap interval:

| mechanism | without → with | Δ commits | Δ false claims | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.0490 [-0.0587, -0.0393] | -0.0123 [-0.0173, -0.0077] | +0.0003 [-0.0170, +0.0190] | +0.0000 [+0.0000, +0.0000] |
| declaration_aware_verification | dedup_pool → dedup_certified | -0.0463 [-0.0530, -0.0397] | -0.2453 [-0.2610, -0.2290] | +0.9350 [+0.8743, +0.9957] | +0.0000 [+0.0000, +0.0000] |
| retrieval_stop_rule_vs_exhaustive | dedup_certified → design_threshold | +0.0050 [+0.0037, +0.0067] | -0.0120 [-0.0150, -0.0090] | +0.0711 [+0.0583, +0.0843] | -0.3620 [-0.3853, -0.3383] |
| retrieval_one_select_vs_stop_rule | fixed_budget_1 → design_threshold | +0.1013 [+0.0913, +0.1113] | +0.0200 [+0.0167, +0.0233] | +0.0141 [+0.0016, +0.0270] | +0.1440 [+0.1310, +0.1573] |
| deliberative_control | design_threshold → controller | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0001 [+0.0000, +0.0001] | -0.0013 [-0.0027, -0.0003] |
| revision_check_abstain | controller → controller_check | -0.1363 [-0.1493, -0.1243] | -0.1360 [-0.1493, -0.1240] | +0.4077 [+0.3717, +0.4480] | +0.0000 [+0.0000, +0.0000] |
| revision_resolve_matched_budget | controller → controller_resolve | -0.4153 [-0.4270, -0.4017] | -0.1573 [-0.1737, -0.1430] | +0.2011 [+0.1501, +0.2596] | +0.2570 [+0.2380, +0.2750] |
| legacy_check_abstain | design_threshold → ralph_check_abstain | -0.1363 [-0.1493, -0.1243] | -0.1360 [-0.1493, -0.1240] | +0.4077 [+0.3717, +0.4480] | +0.0000 [+0.0000, +0.0000] |
| legacy_resolve_unmatched_budget | design_threshold → ralph_resolve | -0.2943 [-0.3117, -0.2767] | -0.1490 [-0.1640, -0.1350] | +0.2918 [+0.2467, +0.3452] | +0.1963 [+0.1810, +0.2120] |

Honest world / fault world (correct / false / abstain):

| policy | honest | fault |
|---|---|---|
| naive_single | 1871/2/346 | 132/552/97 |
| naive_follow | 2110/4/105 | 103/654/24 |
| empirical | 1103/384/732 | 86/46/649 |
| dedup_pool | 1485/634/100 | 21/723/37 |
| dedup_certified | 2006/1/212 | 97/620/64 |
| fixed_budget_1 | 1786/1/432 | 124/524/133 |
| design_threshold | 2016/1/202 | 138/584/59 |
| controller | 2016/1/202 | 138/584/59 |
| controller_check | 2016/1/202 | 137/176/468 |
| controller_resolve | 1288/0/931 | 92/113/576 |
| ralph_check_abstain | 2016/1/202 | 137/176/468 |
| ralph_resolve | 1614/0/605 | 104/138/539 |
| oracle | 2086/3/130 | 707/0/74 |

Controller at higher declared select costs (against design_threshold on the same tasks):

* controller@c=3/5: different selects on 98 tasks, different decision on 54; net reward (commits − c·selects) controller 697.20 vs design_threshold 679.80
* controller@c=4/5: different selects on 274 tasks, different decision on 198; net reward (commits − c·selects) controller 45.00 vs design_threshold -6.60

## u_max = 6, alpha = 1/4 (3000 tasks, oracle-feasible 2993)

| policy | commits | correct | false | false/task | selective risk | abstain on feasible | abstain on infeasible | justified | false among justified | assumptions violated | legacy supported correct | mean |err| | mean width | selects | ms/task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive_single | 2960 | 2344 | 616 | 0.2053 | 0.2081 | 35 | 5 | 1705 | 1 | 1255 | 1762 | 2.5594 | 5.2468 | 3000 | 5.0570 |
| naive_follow | 2996 | 2315 | 681 | 0.2270 | 0.2273 | 0 | 4 | 1468 | 1 | 1528 | 1536 | 2.5389 | 4.9168 | 4518 | 6.6170 |
| empirical | 2513 | 1716 | 797 | 0.2657 | 0.3172 | 483 | 4 | 0 | 0 | 0 | 0 | 2.1045 | 4.9597 | 4518 | 1.8940 |
| dedup_pool | 2877 | 1520 | 1357 | 0.4523 | 0.4717 | 119 | 4 | 0 | 0 | 2476 | 1520 | 2.5271 | 2.2087 | 4518 | 5.8570 |
| dedup_certified | 2877 | 2231 | 646 | 0.2153 | 0.2245 | 119 | 4 | 2133 | 1 | 744 | 2231 | 2.5271 | 4.9875 | 4518 | 6.1840 |
| fixed_budget_1 | 2867 | 2278 | 589 | 0.1963 | 0.2054 | 128 | 5 | 2198 | 1 | 669 | 2278 | 2.5457 | 5.3104 | 3000 | 4.8330 |
| design_threshold | 2903 | 2312 | 591 | 0.1970 | 0.2036 | 93 | 4 | 2232 | 1 | 671 | 2312 | 2.5351 | 5.3176 | 3037 | 7.8580 |
| controller | 2903 | 2312 | 591 | 0.1970 | 0.2036 | 93 | 4 | 2232 | 1 | 671 | 2312 | 2.5351 | 5.3176 | 3037 | 11.7840 |
| controller_check | 2497 | 2309 | 188 | 0.0627 | 0.0753 | 499 | 4 | 2232 | 1 | 265 | 2309 | 1.2431 | 5.3285 | 3037 | 9.5570 |
| controller_resolve | 2662 | 2502 | 160 | 0.0533 | 0.0601 | 334 | 4 | 2397 | 0 | 265 | 2502 | 1.2090 | 6.7055 | 3037 | 14.5200 |
| ralph_check_abstain | 2497 | 2309 | 188 | 0.0627 | 0.0753 | 499 | 4 | 2232 | 1 | 265 | 2309 | 1.2431 | 5.3285 | 3037 | 10.8540 |
| ralph_resolve | 2707 | 2533 | 174 | 0.0580 | 0.0643 | 289 | 4 | 2442 | 0 | 265 | 2533 | 1.2017 | 6.3571 | 3037 | 10.9470 |
| oracle | 2993 | 2990 | 3 | 0.0010 | 0.0010 | 0 | 7 | 2993 | 3 | 0 | 2990 | 0.7991 | 4.9616 | 0 | – |

Utility (sum over tasks; lambda = false-claim penalty, c = cost per select):

| policy | lambda=1,c=0 | lambda=1,c=1/20 | lambda=3,c=0 | lambda=3,c=1/20 | lambda=9,c=0 | lambda=9,c=1/20 |
|---|---|---|---|---|---|---|
| naive_single | 1728.00 | 1578.00 | 496.00 | 346.00 | -3200.00 | -3350.00 |
| naive_follow | 1634.00 | 1408.10 | 272.00 | 46.10 | -3814.00 | -4039.90 |
| empirical | 919.00 | 693.10 | -675.00 | -900.90 | -5457.00 | -5682.90 |
| dedup_pool | 163.00 | -62.90 | -2551.00 | -2776.90 | -10693.00 | -10918.90 |
| dedup_certified | 1585.00 | 1359.10 | 293.00 | 67.10 | -3583.00 | -3808.90 |
| fixed_budget_1 | 1689.00 | 1539.00 | 511.00 | 361.00 | -3023.00 | -3173.00 |
| design_threshold | 1721.00 | 1569.15 | 539.00 | 387.15 | -3007.00 | -3158.85 |
| controller | 1721.00 | 1569.15 | 539.00 | 387.15 | -3007.00 | -3158.85 |
| controller_check | 2121.00 | 1969.15 | 1745.00 | 1593.15 | 617.00 | 465.15 |
| controller_resolve | 2342.00 | 2190.15 | 2022.00 | 1870.15 | 1062.00 | 910.15 |
| ralph_check_abstain | 2121.00 | 1969.15 | 1745.00 | 1593.15 | 617.00 | 465.15 |
| ralph_resolve | 2359.00 | 2207.15 | 2011.00 | 1859.15 | 967.00 | 815.15 |
| oracle | 2987.00 | 2987.00 | 2981.00 | 2981.00 | 2963.00 | 2963.00 |

Paired per-task differences (with − without), mean per task with a 95% seed-cluster bootstrap interval:

| mechanism | without → with | Δ commits | Δ false claims | Δ utility (λ=3, c=1/20) | Δ selects |
|---|---|---|---|---|---|
| deduplication | naive_follow → dedup_certified | -0.0397 [-0.0493, -0.0307] | -0.0117 [-0.0167, -0.0070] | +0.0070 [-0.0100, +0.0260] | +0.0000 [+0.0000, +0.0000] |
| declaration_aware_verification | dedup_pool → dedup_certified | +0.0000 [+0.0000, +0.0000] | -0.2370 [-0.2527, -0.2213] | +0.9480 [+0.8853, +1.0107] | +0.0000 [+0.0000, +0.0000] |
| retrieval_stop_rule_vs_exhaustive | dedup_certified → design_threshold | +0.0087 [+0.0063, +0.0110] | -0.0183 [-0.0230, -0.0140] | +0.1067 [+0.0883, +0.1273] | -0.4937 [-0.5170, -0.4707] |
| retrieval_one_select_vs_stop_rule | fixed_budget_1 → design_threshold | +0.0120 [+0.0083, +0.0160] | +0.0007 [+0.0000, +0.0020] | +0.0087 [+0.0021, +0.0145] | +0.0123 [+0.0083, +0.0167] |
| deliberative_control | design_threshold → controller | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| revision_check_abstain | controller → controller_check | -0.1353 [-0.1480, -0.1233] | -0.1343 [-0.1470, -0.1227] | +0.4020 [+0.3670, +0.4407] | +0.0000 [+0.0000, +0.0000] |
| revision_resolve_matched_budget | controller → controller_resolve | -0.0803 [-0.0900, -0.0707] | -0.1437 [-0.1583, -0.1300] | +0.4943 [+0.4460, +0.5460] | +0.0000 [+0.0000, +0.0000] |
| legacy_check_abstain | design_threshold → ralph_check_abstain | -0.1353 [-0.1480, -0.1233] | -0.1343 [-0.1470, -0.1227] | +0.4020 [+0.3670, +0.4407] | +0.0000 [+0.0000, +0.0000] |
| legacy_resolve_unmatched_budget | design_threshold → ralph_resolve | -0.0653 [-0.0740, -0.0570] | -0.1390 [-0.1520, -0.1270] | +0.4907 [+0.4480, +0.5373] | +0.0000 [+0.0000, +0.0000] |

Honest world / fault world (correct / false / abstain):

| policy | honest | fault |
|---|---|---|
| naive_single | 2179/2/38 | 165/614/2 |
| naive_follow | 2211/4/4 | 104/677/0 |
| empirical | 1421/625/173 | 295/172/314 |
| dedup_pool | 1499/634/86 | 21/723/37 |
| dedup_certified | 2132/1/86 | 99/645/37 |
| fixed_budget_1 | 2117/1/101 | 161/588/32 |
| design_threshold | 2151/1/67 | 161/590/30 |
| controller | 2151/1/67 | 161/590/30 |
| controller_check | 2151/1/67 | 158/187/436 |
| controller_resolve | 2152/0/67 | 350/160/271 |
| ralph_check_abstain | 2151/1/67 | 158/187/436 |
| ralph_resolve | 2152/0/67 | 381/174/226 |
| oracle | 2212/3/4 | 778/0/3 |

Controller at higher declared select costs (against design_threshold on the same tasks):

* controller@c=3/5: different selects on 0 tasks, different decision on 0; net reward (commits − c·selects) controller 1080.80 vs design_threshold 1080.80
* controller@c=4/5: different selects on 0 tasks, different decision on 0; net reward (commits − c·selects) controller 473.40 vs design_threshold 473.40

## Risk–coverage (commit rate / selective risk) over nominal alpha

u_max = 3

| policy | α=1/4 | α=1/2 | α=1/8 | α=1/16 |
|---|---|---|---|---|
| naive_follow | 0.9570 / 0.2292 | 0.9953 / 0.2384 | 0.7063 / 0.2204 | 0.0807 / 0.2355 |
| dedup_pool | 0.9543 / 0.4740 | 0.9590 / 0.6006 | 0.9370 / 0.3536 | 0.8533 / 0.2840 |
| dedup_certified | 0.9080 / 0.2280 | 0.9553 / 0.2352 | 0.6410 / 0.2220 | 0.0463 / 0.2878 |
| fixed_budget_1 | 0.8117 / 0.2156 | 0.9353 / 0.2181 | 0.4590 / 0.2106 | 0.0273 / 0.3049 |
| design_threshold | 0.9130 / 0.2136 | 0.9633 / 0.2156 | 0.6427 / 0.2168 | 0.0463 / 0.2878 |
| controller | 0.9130 / 0.2136 | 0.9633 / 0.2156 | 0.6427 / 0.2168 | 0.0000 / – |
| controller_check | 0.7767 / 0.0760 | 0.8253 / 0.0856 | 0.5407 / 0.0715 | 0.0000 / – |
| controller_resolve | 0.4977 / 0.0757 | 0.7820 / 0.0763 | 0.0000 / – | 0.0000 / – |
| ralph_check_abstain | 0.7767 / 0.0760 | 0.8253 / 0.0856 | 0.5407 / 0.0715 | 0.0353 / 0.0755 |
| ralph_resolve | 0.6187 / 0.0744 | 0.8013 / 0.0774 | 0.1277 / 0.0627 | 0.0000 / – |
| oracle | 0.9320 / 0.0011 | 0.9920 / 0.0074 | 0.6460 / 0.0000 | 0.0457 / 0.0000 |

u_max = 6

| policy | α=1/4 | α=1/2 | α=1/8 | α=1/16 |
|---|---|---|---|---|
| naive_follow | 0.9987 / 0.2273 | 0.9987 / 0.2380 | 0.9987 / 0.2156 | 0.9947 / 0.2044 |
| dedup_pool | 0.9590 / 0.4717 | 0.9590 / 0.6006 | 0.9590 / 0.3455 | 0.9543 / 0.2644 |
| dedup_certified | 0.9590 / 0.2245 | 0.9590 / 0.2350 | 0.9590 / 0.2145 | 0.9543 / 0.2029 |
| fixed_budget_1 | 0.9557 / 0.2054 | 0.9557 / 0.2173 | 0.9557 / 0.1957 | 0.9373 / 0.1874 |
| design_threshold | 0.9677 / 0.2036 | 0.9677 / 0.2153 | 0.9677 / 0.1939 | 0.9617 / 0.1865 |
| controller | 0.9677 / 0.2036 | 0.9677 / 0.2153 | 0.9677 / 0.1939 | 0.9617 / 0.1865 |
| controller_check | 0.8323 / 0.0753 | 0.8323 / 0.0889 | 0.8323 / 0.0649 | 0.8247 / 0.0558 |
| controller_resolve | 0.8873 / 0.0601 | 0.9187 / 0.0686 | 0.8163 / 0.0470 | 0.0000 / – |
| ralph_check_abstain | 0.8323 / 0.0753 | 0.8323 / 0.0889 | 0.8323 / 0.0649 | 0.8247 / 0.0558 |
| ralph_resolve | 0.9023 / 0.0643 | 0.9200 / 0.0696 | 0.8523 / 0.0555 | 0.8023 / 0.0440 |
| oracle | 0.9977 / 0.0010 | 0.9977 / 0.0073 | 0.9977 / 0.0000 | 0.9863 / 0.0000 |

## Tower footprint

* seeds: 20; grammar ok 20; only counters differ 20; revision_checks = 2 × selects 20; continuation equal 20

