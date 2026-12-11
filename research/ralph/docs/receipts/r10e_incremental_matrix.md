# R10E incremental inference matrix

Seeds 1500-1519 (20). Leave-one-source-out family F1 at alpha 1/5, delta 1/20, u_max 6. Median milliseconds per task (one worker process per seed, wall clock, machine-dependent); speedups are per-task ratios, median [min, max] over seeds.

Components on the final state of each stream (the general path against the incremental one):

| n | m | readings | robust general | robust scalar | x | verify cold | verify warm | x | per-source rebuild | from stats | x | LOO general | LOO downdate | x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 4 | 1.56 | 0.37 | 4.3 [3.7, 5.4] | 1.63 | 0.121 | 14.8 [11.9, 16.4] | 2.62 | 0.017 | 163.1 [126.8, 202.7] | 0.33 | 0.020 | 17.9 [4.7, 55.6] |
| 8 | 1 | 8 | 4.83 | 0.68 | 7.2 [6.0, 8.6] | 5.17 | 0.196 | 29.3 [17.8, 39.0] | 5.44 | 0.029 | 188.2 [106.1, 227.3] | 1.12 | 0.034 | 33.7 [21.1, 39.1] |
| 16 | 1 | 16 | 18.36 | 1.51 | 12.7 [7.9, 16.9] | 20.00 | 0.289 | 66.2 [41.0, 93.3] | 9.99 | 0.053 | 214.0 [136.3, 269.8] | 4.29 | 0.070 | 62.4 [42.4, 77.4] |
| 32 | 1 | 32 | 83.77 | 3.34 | 23.9 [21.2, 32.9] | 80.60 | 0.531 | 152.3 [97.0, 242.5] | 23.37 | 0.117 | 219.9 [106.4, 250.3] | 17.11 | 0.168 | 102.8 [86.8, 143.0] |
| 4 | 4 | 16 | 2.16 | 0.39 | 5.8 [4.8, 7.9] | 2.22 | 0.122 | 19.7 [13.7, 28.2] | 7.08 | 0.020 | 381.3 [127.8, 479.5] | 0.53 | 0.019 | 29.0 [13.2, 34.6] |
| 8 | 4 | 32 | 7.20 | 0.71 | 10.2 [8.1, 11.3] | 7.45 | 0.189 | 42.3 [30.1, 66.0] | 14.19 | 0.031 | 482.2 [429.1, 733.2] | 2.13 | 0.035 | 60.4 [25.0, 70.4] |
| 16 | 4 | 64 | 26.85 | 1.48 | 18.4 [12.2, 23.8] | 28.53 | 0.295 | 93.6 [64.0, 121.7] | 28.21 | 0.060 | 491.5 [343.6, 605.5] | 8.32 | 0.072 | 119.4 [77.9, 144.9] |
| 32 | 4 | 128 | 134.01 | 3.75 | 33.8 [24.1, 39.1] | 137.10 | 0.538 | 243.7 [138.4, 374.2] | 76.46 | 0.149 | 541.5 [393.7, 679.5] | 43.82 | 0.219 | 198.0 [133.2, 314.9] |

Stream decomposition (median ms per stream): rebuild + general (the R9F/R10C path), a persistent general BunnyNet (append, then general robust_assess), and the incremental path (TaskState and the scalar specialization); the ratios are per-task medians.

| n | m | rebuild + general | persistent general | incremental | x persistence | x specialization | x total |
|---|---|---|---|---|---|---|---|
| 4 | 1 | 9.9 | 6.5 | 5.4 | 1.6 | 1.3 | 2.0 [1.5, 2.4] |
| 8 | 1 | 46.4 | 25.3 | 13.0 | 1.8 | 1.9 | 3.5 [3.3, 4.6] |
| 16 | 1 | 287.2 | 152.9 | 44.4 | 1.9 | 3.3 | 6.3 [5.6, 7.0] |
| 32 | 1 | 1823.7 | 1039.5 | 153.9 | 1.8 | 6.6 | 11.8 [11.0, 13.4] |
| 4 | 4 | 112.3 | 37.2 | 17.8 | 3.0 | 2.1 | 6.1 [5.6, 7.7] |
| 8 | 4 | 675.6 | 212.2 | 62.4 | 3.2 | 3.4 | 11.0 [9.6, 12.8] |
| 16 | 4 | 4226.0 | 1393.7 | 219.6 | 3.1 | 6.5 | 19.6 [17.9, 20.8] |
| 32 | 4 | 30160.0 | 11091.1 | 829.3 | 2.7 | 13.4 | 36.9 [34.5, 38.8] |

Memory (medians, at the end of the stream, before compaction): the state's retained canonical bytes, bytes per reading, the owner's canonical memo and verification cache bytes, and the tracemalloc peak (KiB) of one re-assessment of the final state on each path:

| n | m | state bytes | bytes/reading | memo bytes | cache bytes | peak rebuild+general | peak incremental |
|---|---|---|---|---|---|---|---|
| 4 | 1 | 1103.0 | 148 | 629.0 | 2944.5 | 30.2 | 9.3 |
| 8 | 1 | 1739.0 | 157 | 1260.0 | 4578.0 | 53.7 | 15.55 |
| 16 | 1 | 3007.0 | 157 | 2520.0 | 7915.0 | 98.25 | 28.85 |
| 32 | 1 | 5539.5 | 158 | 5036.5 | 14451.0 | 237.0 | 61.25 |
| 4 | 4 | 1927.0 | 88 | 1452.0 | 3781.5 | 30.6 | 9.9 |
| 8 | 4 | 3383.5 | 88 | 2904.5 | 6229.0 | 46.05 | 17.95 |
| 16 | 4 | 6298.5 | 90 | 5811.5 | 11204.0 | 132.1 | 34.5 |
| 32 | 4 | 12126.5 | 91 | 11622.5 | 21135.0 | 443.6 | 78.8 |

Bytes by component after the stream (medians, canonical text; section 7.4), and the end-of-stream compaction (every source sealed):

| n | m | core | dedup | revocation | provenance | partition other | state other | family | audit | compaction as predicted | state bytes before | after | record bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 127.0 | 40.0 | 36.0 | 246.0 | 180.0 | 474.0 | 609.0 | 256.0 | 20/20 | refused | refused | refused |
| 8 | 1 | 256.0 | 80.0 | 72.0 | 492.0 | 360.0 | 479.0 | 1005.0 | 519.0 | 20/20 | refused | refused | refused |
| 16 | 1 | 512.0 | 160.0 | 144.0 | 984.0 | 720.0 | 487.0 | 1797.0 | 1047.0 | 20/20 | refused | refused | refused |
| 32 | 1 | 1020.5 | 320.0 | 288.0 | 1968.0 | 1440.0 | 503.0 | 3381.0 | 2103.0 | 20/20 | refused | refused | refused |
| 4 | 4 | 134.0 | 148.0 | 36.0 | 954.0 | 180.0 | 475.0 | 609.0 | 651.0 | 20/20 | 1927.0 | 1306.0 | 1474.0 |
| 8 | 4 | 268.5 | 296.0 | 72.0 | 1908.0 | 360.0 | 479.0 | 1005.0 | 1311.0 | 20/20 | 3383.5 | 2142.5 | 2949.0 |
| 16 | 4 | 539.5 | 592.0 | 144.0 | 3816.0 | 720.0 | 487.0 | 1797.0 | 2631.0 | 20/20 | 6298.5 | 3822.0 | 5898.0 |
| 32 | 4 | 1078.5 | 1184.0 | 288.0 | 7632.0 | 1440.0 | 504.0 | 3381.0 | 5332.0 | 20/20 | 12126.5 | 7166.5 | 11834.0 |

Planner (R10D tasks, u_max 3): 320 episodes, 320 with at least two planning calls; 320 with zero new nodes after the first call; first call's share of the fresh nodes median 0.798; persistent / fresh nodes median 0.798, max 0.818; time speedup median 1.032; nodes total 1229854 fresh against 979520 persistent.

## Preregistered hypotheses

| id | statement | result |
|---|---|---|
| E1 | zero mismatches between every incremental path and the general path (state and report digests at every stream step, per-source statistics, verification outcomes warm and cold, planner steps) | PASS |
| E2 | n = 32, m = 1 and m = 4: median over seeds of baseline / incremental streaming-monitor time >= 5 | PASS |
| E3 | n = 32, m = 1 and m = 4: median over seeds of robust_assess / scalar specialization time on the final state >= 5 | PASS |
| E4 | n = 32, m = 1 and m = 4: median over seeds of cold verify_robust / warm cache verification time >= 10 | PASS |
| E5 | planner episodes: identical steps and final beliefs, and zero new nodes in every planning call after the first (the node ratio is reported, not thresholded) | PASS |
| E6 | retained canonical state bytes strictly increase with every reading on every stream (no constant memory) | PASS |
| E7 | end of every stream, every source compacted: m = 4, report statements unchanged, old report stale, re-delivery to a sealed source refused, state bytes decrease; m = 1, every compaction refused, state unchanged | PASS |

Mismatches: 0. Checks: {"eval_bank": true}. Wall time 403.373 s.
