# R11 results

CPU only, shared virtual machine; latency varies between runs up to about 2×. Nothing here is a production or hardware qualification.
Host: {"python": "3.11.18", "platform": "Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39", "machine": "x86_64", "cpu_count": 4, "torch": "2.8.0+cu128", "torch_cuda_available": false, "torch_threads": 4, "numpy": "2.4.6"}
Evidence commits: 08691c0, 20c308e, 2306b59, 381ab10, 901631d, 95d7c95, b0f9856; runtime sources, conserved trees and suites identical across them.

## Seal correction (R11A)
| case | reads | correct | wrong page | unexpected absent |
|---|---|---|---|---|
| predecessor after seal (48 pages) | 48 | 0 | 37 | 11 |
| successor after seal | 48 | 48 | 0 | 0 |
| successor, automatic seal | 4264 | 4264 | 0 | 0 |
| predecessor, automatic seal | 4264 | 104 | 7 | 4153 |

## Divergence cost per drone (R11B)
Private bytes after each drone appends its own bytes (address banks built).
| pages | appended B | R10-storage private B | segmented private B | R10 increment B | segmented increment B | reduction |
|---|---|---|---|---|---|---|
| 128 | 64 | 194192 | 21408 | 175688 | 2904 | 0.9835 |
| 128 | 1024 | 276688 | 64848 | 258184 | 46344 | 0.8205 |
| 1024 | 64 | 1387664 | 21408 | 1369160 | 2904 | 0.9979 |
| 1024 | 1024 | 1470160 | 64848 | 1451656 | 46344 | 0.9681 |
| 1024 | 4096 | 1733200 | 203856 | 1714696 | 185352 | 0.8919 |
| 1024 | 16384 | 2785358 | 759886 | 2766854 | 741382 | 0.732 |
| 8192 | 64 | 10935440 | 21408 | 10916936 | 2904 | 0.9997 |
| 8192 | 1024 | 11017936 | 64848 | 10999432 | 46344 | 0.9958 |
| 8192 | 4096 | 11280976 | 203856 | 11262472 | 185352 | 0.9835 |
| 8192 | 16384 | 12333134 | 759886 | 12314630 | 741382 | 0.9398 |
| 32768 | 64 | 43670672 | 21408 | 43652168 | 2904 | 0.9999 |
| 32768 | 1024 | 43753168 | 64848 | 43734664 | 46344 | 0.9989 |
| 32768 | 4096 | 44016208 | 203856 | 43997704 | 185352 | 0.9958 |
| 32768 | 16384 | 45068366 | 759886 | 45049862 | 741382 | 0.9835 |
### Fork generations
| pages | generation | drones | fork µs | private per child | private after 64 B append |
|---|---|---|---|---|---|
| 1024 | 1 | 2 | 329.4 | 19008 | 21912 |
| 1024 | 2 | 4 | 302.2 | 19008 | 23360 |
| 1024 | 3 | 8 | 216.0 | 19008 | 24808 |
| 8192 | 1 | 2 | 293.1 | 19008 | 21912 |
| 8192 | 2 | 4 | 223.7 | 19008 | 23360 |
| 8192 | 3 | 8 | 205.9 | 19008 | 24808 |

## Segment geometry at 32768 pages (R11B)
(pages per block, blocks per cue directory, 512-page chunks per bank group); default [512, 8, 8].
| geometry | blocks | private B when only page 0 differs | +64 B private | bank product 1t µs | bank product 4t µs | recurrent step ms | evict quarter ms | exact |
|---|---|---|---|---|---|---|---|---|
| [512, 1, 1] | 65 | 763968 | 2904 | 2510.5 | 2304.3 | 42.758 | 4.059 | True |
| [512, 4, 4] | 65 | 919616 | 2904 | 1815.8 | 1495.9 | 36.569 | 4.15 | True |
| [512, 8, 8] | 65 | 1476672 | 2904 | 1668.7 | 1229.9 | 32.468 | 4.118 | True |
| [512, 32, 32] | 65 | 4818960 | 2904 | 1926.3 | 1078.1 | 30.267 | 4.038 | True |
| [2048, 8, 8] | 17 | 1919040 | 2904 | 5555.5 | 1298.9 | 35.704 | 3.651 | True |

## Addressing latency, µs p50, 4 threads (R11C)
| storage | pages | create | evidence_build | observe_64B | carrier_read | bank_scores | lexical_select | recurrent_act | evict_quarter | retire |
|---|---|---|---|---|---|---|---|---|---|---|
| contiguous | 128 | 47592.8 | 3591.5 | 8774.8 | 119.9 | 9.7 | 777.9 | 19572.8 | 1187.6 | 87.2 |
| contiguous | 1024 | 45991.7 | 15331.7 | 8048.8 | 113.8 | 16.2 | 756.3 | 19132.9 | 5044.3 | 116.6 |
| contiguous | 8192 | 74684.0 | 111169.3 | 8691.5 | 115.8 | 92.6 | 749.5 | 18272.6 | 56600.2 | 102.7 |
| contiguous | 32768 | 173524.8 | 460043.2 | 10201.9 | 140.8 | 655.7 | 1234.8 | 27844.0 | 213211.9 | 150.8 |
| segmented | 128 | 57314.9 | 3281.1 | 10336.5 | 101.3 | 44.8 | 137.8 | 17024.2 | 214.0 | 78.5 |
| segmented | 1024 | 45593.6 | 15645.5 | 8960.0 | 113.9 | 58.9 | 137.6 | 18342.2 | 429.0 | 97.8 |
| segmented | 8192 | 83628.9 | 126098.8 | 8817.1 | 106.6 | 272.6 | 169.5 | 20057.9 | 1228.3 | 210.0 |
| segmented | 32768 | 177094.9 | 489060.4 | 10893.7 | 173.4 | 873.4 | 635.2 | 42450.0 | 6455.2 | 560.6 |

## APRA evidence recurrence (R11D)
One drone, one recurrent act; median of per-process medians, ms (speedup over the R10 commit).
### 1_threads
| pages | r10 | reference | fused | fused_cache | segmented | default |
|---|---|---|---|---|---|---|
| 128 | 15.867 (1.0×) | 16.175 (0.98×) | 15.586 (1.02×) | 9.452 (1.68×) | 15.74 (1.01×) | 9.243 (1.72×) |
| 1024 | 16.326 (1.0×) | 16.711 (0.98×) | 15.709 (1.04×) | 12.403 (1.32×) | 15.501 (1.05×) | 12.784 (1.28×) |
| 8192 | 18.846 (1.0×) | 19.475 (0.97×) | 18.074 (1.04×) | 17.593 (1.07×) | 19.15 (0.98×) | 18.588 (1.01×) |
| 32768 | 33.844 (1.0×) | 36.583 (0.93×) | 34.148 (0.99×) | 37.384 (0.91×) | 36.728 (0.92×) | 37.437 (0.9×) |
### 4_threads
| pages | r10 | reference | fused | fused_cache | segmented | default |
|---|---|---|---|---|---|---|
| 128 | 17.428 (1.0×) | 17.553 (0.99×) | 16.765 (1.04×) | 13.916 (1.25×) | 15.817 (1.1×) | 13.326 (1.31×) |
| 1024 | 14.858 (1.0×) | 18.341 (0.81×) | 16.987 (0.87×) | 13.827 (1.07×) | 13.782 (1.08×) | 14.028 (1.06×) |
| 8192 | 17.847 (1.0×) | 16.358 (1.09×) | 15.094 (1.18×) | 15.225 (1.17×) | 15.806 (1.13×) | 18.801 (0.95×) |
| 32768 | 21.5 (1.0×) | 20.152 (1.07×) | 20.186 (1.07×) | 18.219 (1.18×) | 21.14 (1.02×) | 22.299 (0.96×) |
### Components, ms per step
| component | 128/reference | 128/default | 1024/reference | 1024/default |
|---|---|---|---|---|
| hop/interpretation | 9.563 | 3.452 | 9.672 | 6.453 |
| hop/provider | 3.626 | 3.393 | 4.045 | 3.752 |
| hops_per_step | 4.0 | 4.0 | 4.0 | 4.0 |
| interpretation/describe | 0.57 | 0.014 | 0.574 | 0.315 |
| interpretation/encoder | 4.925 | 0.103 | 4.989 | 2.162 |
| interpretation/fine_keys | 0.335 | 0.008 | 0.342 | 0.161 |
| interpretation/read | 1.144 | 0.634 | 1.163 | 0.635 |
| provider/address_scoring | 0.735 | 0.792 | 0.934 | 0.973 |
| provider/candidate_cut | 0.621 | 0.637 | 0.712 | 0.713 |
| provider/lexical | 1.378 | 0.803 | 1.464 | 0.85 |
| provider/read_pages | 0.461 | 0.724 | 0.479 | 0.758 |
| runtime_and_publication | 14.703 | 8.387 | 15.251 | 11.766 |
| step/commit_ersa | 0.982 | 0.972 | 1.001 | 0.951 |
| step/finish | 0.209 | 0.205 | 0.226 | 0.203 |
| step_total | 15.895 | 9.564 | 16.478 | 12.92 |
### 16 drones sharing 1024 pages, recurrent actions/s
| threads | cache | no cache |
|---|---|---|
| 1 | 89.5 | 63.6 |
| 4 | 59.2 | 59.5 |

## ERSA step and complete bytes (R11E)
| tree | graph | build s | ERSA graph µs | commit 1 µs | decide 1 µs | commit 8 µs | commit 64 µs |
|---|---|---|---|---|---|---|---|
| r10 | eager | 0.0 |  | 959.2 | 159.4 | 1838.0 | 4370.3 |
| r10 | traced | 0.1 | 239.6 | 400.6 | 110.4 | 731.7 | 2814.4 |
| r10 | compiled | 12.03 |  | 276.3 | 106.7 | 559.5 | 1535.4 |
| r11 | eager | 0.0 |  | 957.1 | 158.4 | 1790.4 | 4309.6 |
| r11 | traced | 0.1 | 221.6 | 385.8 | 109.2 | 734.7 | 2832.7 |
| r11 | compiled | 12.44 |  | 268.1 | 107.7 | 564.6 | 1522.1 |
### Complete byte of one drone over 128 pages, µs (median of per-process values)
| config/route/threads | R10 p50 | R10 p95 | R10 p99 | R10 max | R11 p50 | R11 p95 | R11 p99 | R11 max |
|---|---|---|---|---|---|---|---|---|
| core/direct/1t | 734.4 | 806.4 | 833.6 | 1775.3 | 708.9 | 776.8 | 826.2 | 1056.2 |
| core/direct/4t | 680.7 | 782.5 | 1039.2 | 2157.0 | 669.3 | 909.2 | 1107.1 | 2741.7 |
| full/direct/1t | 1243.1 | 1347.5 | 1529.8 | 2064.0 | 1218.1 | 1322.7 | 1433.5 | 2036.7 |
| full/direct/4t | 1197.7 | 1349.5 | 1742.3 | 2419.7 | 1167.1 | 1283.7 | 1529.8 | 3135.3 |
| evidence/refined/1t | 1218.7 | 1336.0 | 1506.5 | 2034.1 | 1191.4 | 1297.1 | 1365.0 | 1929.8 |
| evidence/refined/4t | 1180.5 | 1499.9 | 1676.7 | 2693.2 | 1191.4 | 1433.9 | 1789.9 | 3022.4 |
| evidence/recurrent/1t | 15030.2 | 15458.0 | 16227.9 | 16896.8 | 8378.2 | 8637.6 | 9056.9 | 9118.9 |
| evidence/recurrent/4t | 13381.6 | 14363.5 | 16761.8 | 18632.1 | 12647.8 | 14109.2 | 15635.8 | 16368.2 |

## Experts (R11F)
Overhead per byte 1426.0 → 800.6 µs (0.439 less); synchronous accounting 679.5 → 42.1 µs (0.938 less).
| variant | byte p50 µs |
|---|---|
| r10/core | 818.2 |
| r10/experts | 2244.2 |
| r10/experts_unaccounted | 1564.7 |
| r11/core | 779.4 |
| r11/experts | 1580.0 |
| r11/experts_unaccounted | 1537.9 |
| r11/experts_immediate | 1898.0 |
### Swarm bytes/s
| tree | drones | config | bytes/s |
|---|---|---|---|
| r10 | 16 | core | 6636.8 |
| r11 | 16 | core | 6968.6 |
| r10 | 16 | experts | 2213.8 |
| r11 | 16 | experts | 2603.7 |
| r10 | 64 | core | 8699.2 |
| r11 | 64 | core | 9312.0 |
| r10 | 64 | experts | 5003.9 |
| r11 | 64 | experts | 5965.1 |

## Scheduling (R11H)
Closed-loop capacity (64 drones): {"r10": 9678.9, "r11": 9722.7}
### Open loop, homogeneous direct bytes (load relative to the R10 capacity)
Each row is the run with the median p99 of its repeats; all repeats' p99 are listed.
| load | variant | bytes/s | p50 ms | p99 ms | queue p99 ms | > 5 ms | Jain | p99 of each run | scheduling µs/B |
|---|---|---|---|---|---|---|---|---|---|
| 0.2 | r10 | 1918.4 | 1.555 | 12.307 | 1.103 | 131 | 0.9811 | [21.656, 5.503, 12.307] |  |
| 0.2 | r10_freeze | 1918.5 | 1.908 | 3.521 | 1.23 | 10 | 0.9995 | [35.009, 3.521, 2.703] |  |
| 0.2 | r11 | 1918.4 | 1.79 | 11.4 | 1.293 | 138 | 0.9834 | [22.243, 11.4, 5.307] |  |
| 0.2 | r11_settle | 1918.7 | 1.517 | 3.108 | 1.177 | 1 | 0.9994 | [15.4, 3.108, 2.424] |  |
| 0.5 | r10 | 4827.6 | 3.157 | 6.392 | 2.006 | 1503 | 0.9998 | [4.89, 8.476, 6.392] | 10.9 |
| 0.5 | r10_freeze | 4828.1 | 2.42 | 7.3 | 2.387 | 1992 | 0.9993 | [7.3, 8.395, 6.479] | 11.1 |
| 0.5 | r11 | 4828.5 | 2.431 | 6.215 | 1.985 | 879 | 0.9994 | [6.215, 6.608, 6.205] | 9.5 |
| 0.5 | r11_settle | 4828.3 | 2.272 | 5.664 | 1.903 | 576 | 0.9996 | [5.664, 5.724, 5.489] |  |
| 0.8 | r10 | 7749.7 | 5.999 | 24.29 | 3.986 | 28389 | 0.9962 | [24.29, 86.932, 18.426] | 7.3 |
| 0.8 | r10_freeze | 7739.6 | 8.959 | 31.698 | 4.428 | 44077 | 0.9964 | [31.698, 37.577, 23.184] | 7.2 |
| 0.8 | r11 | 7749.5 | 6.729 | 30.515 | 3.931 | 33927 | 0.9955 | [40.882, 23.639, 30.515] | 5.7 |
| 0.8 | r11_settle | 7748.4 | 6.269 | 20.54 | 3.71 | 32251 | 0.9984 | [18.43, 20.54, 36.491] | 5.8 |
| 1.2 | r10 | 10694.3 | 93.241 | 499.128 | 0.815 | 68624 | 0.9232 | [513.622, 416.954, 499.128] | 5.5 |
| 1.2 | r10_freeze | 9826.1 | 350.068 | 487.633 | 0.828 | 62571 | 0.9931 | [487.633, 517.579, 423.136] | 6.0 |
| 1.2 | r11 | 11017.5 | 26.04 | 378.436 | 3.756 | 68595 | 0.952 | [523.19, 378.436, 116.716] | 4.0 |
| 1.2 | r11_settle | 10463.5 | 328.11 | 422.543 | 0.688 | 65907 | 0.9949 | [405.967, 492.482, 422.543] | 4.5 |
### Open loop at fractions of the sustainable capacity (11017.5 bytes/s)
| load | variant | bytes/s | p50 ms | p99 ms | p99 of each run |
|---|---|---|---|---|---|
| 0.5 | r10 | 5505.2 | 2.685 | 9.025 | [9.481, 5.151, 9.025] |
| 0.5 | r10_freeze | 5505.4 | 2.251 | 4.629 | [11.682, 4.629, 4.479] |
| 0.5 | r11 | 5505.7 | 2.207 | 4.371 | [7.706, 4.371, 4.299] |
| 0.5 | r11_settle | 5504.2 | 2.435 | 6.368 | [6.619, 6.368, 4.89] |
| 0.8 | r10 | 8806.1 | 3.794 | 41.866 | [27.244, 41.866, 123.015] |
| 0.8 | r10_freeze | 8805.3 | 4.752 | 34.488 | [34.488, 49.079, 16.668] |
| 0.8 | r11 | 8805.8 | 3.329 | 7.96 | [7.871, 8.469, 7.96] |
| 0.8 | r11_settle | 8741.7 | 4.514 | 53.719 | [16.678, 53.719, 56.722] |
### Mixed routes: 16 direct drones open loop beside 8 heavy drones
| heavy route | variant | direct p50 ms | direct p99 ms | heavy p50 ms | heavy p99 ms | heavy max ms | heavy/s | direct > 5 ms | on the latency/throughput front |
|---|---|---|---|---|---|---|---|---|---|
| recurrent | r10 | 634.621 | 923.32 | 170.472 | 235.19 | 238.325 | 42.0 | 9321 | no |
| recurrent | r11_unsplit | 20.106 | 232.601 | 172.668 | 234.985 | 235.888 | 43.9 | 10993 | yes |
| recurrent | r11 | 6.53 | 19.648 | 247.996 | 262.357 | 265.532 | 33.4 | 8366 | yes |
| recurrent | r11_share1 | 18.88 | 95.178 | 193.257 | 201.989 | 203.057 | 42.4 | 11293 | yes |
| recurrent | r11_share4 | 3.965 | 9.82 | 320.534 | 353.822 | 355.097 | 26.0 | 3158 | yes |
| refined | r10 | 4.853 | 36.013 | 5.933 | 8.886 | 54.144 | 1304.5 | 5386 | no |
| refined | r11_unsplit | 4.748 | 11.86 | 5.86 | 6.876 | 8.244 | 1351.4 | 5064 | yes |
| refined | r11 | 4.831 | 11.778 | 5.86 | 6.888 | 8.652 | 1326.2 | 5276 | yes |
| adaptive | r10 | 5.671 | 38.56 | 6.994 | 9.218 | 65.663 | 1097.5 | 7258 | no |
| adaptive | r11_unsplit | 5.171 | 13.917 | 6.451 | 8.998 | 10.946 | 1204.3 | 6219 | no |
| adaptive | r11 | 5.162 | 13.448 | 6.491 | 7.876 | 10.065 | 1215.2 | 6157 | yes |
### Workloads at half the sustainable capacity
| workload | variant | bytes/s | p50 ms | p99 ms | queue p99 ms | failed | observe p99 ms | scheduling µs/B | publication µs/B | retired during run |
|---|---|---|---|---|---|---|---|---|---|---|
| bursty | r10 | 5564.2 | 24.29 | 67.324 | 4.776 | 0 |  | 8.6 | 13.5 |  |
| bursty | r11 | 5546.0 | 27.35 | 68.763 | 5.168 | 0 |  | 7.6 | 13.7 |  |
| observations | r10 | 5439.2 | 9.479 | 38.988 | 10.702 | 0 | 41.135 | 8.4 | 19.5 |  |
| observations | r11 | 5445.2 | 6.253 | 27.801 | 8.963 | 0 | 31.347 | 6.8 | 18.4 |  |
| unequal | r10 | 5501.2 | 3.368 | 7.161 | 2.08 | 0 |  | 9.7 | 16.8 |  |
| unequal | r11 | 5501.7 | 3.311 | 6.766 | 2.028 | 0 |  | 8.1 | 16.3 |  |
| churn | r10 | 5501.0 | 3.922 | 11.152 | 3.829 | 0 |  | 9.3 | 16.4 | 109 |
| churn | r11 | 5502.0 | 2.952 | 11.833 | 4.093 | 0 |  | 7.9 | 15.4 | 106 |
### Resident and active drones
| resident | active | bytes/s | p50 ms | p99 ms | RSS | peak RSS |
|---|---|---|---|---|---|---|
| 1 | 1 | 1163.0 | 0.832 | 1.111 | 540233728 | 539602944 |
| 16 | 4 | 3002.7 | 1.229 | 2.201 | 546615296 | 545996800 |
| 16 | 8 | 4578.1 | 1.67 | 2.726 | 546586624 | 545955840 |
| 16 | 16 | 6648.9 | 2.095 | 3.262 | 547004416 | 546406400 |
| 64 | 16 | 6422.0 | 2.362 | 3.995 | 549691392 | 551792640 |
| 64 | 32 | 7483.2 | 4.032 | 5.264 | 548659200 | 551866368 |
| 64 | 64 | 8597.4 | 7.023 | 8.669 | 549093376 | 553525248 |
| 128 | 32 | 7865.3 | 3.796 | 5.449 | 554418176 | 561782784 |
| 128 | 64 | 9117.2 | 6.623 | 8.178 | 551899136 | 561389568 |
| 128 | 128 | 9414.7 | 12.827 | 14.469 | 552226816 | 562257920 |
| 256 | 64 | 9339.9 | 6.389 | 7.92 | 562970624 | 579174400 |
| 256 | 128 | 9965.0 | 12.02 | 13.652 | 557195264 | 578826240 |
| 256 | 256 | 9643.4 | 24.996 | 26.793 | 558993408 | 579571712 |
| 512 | 128 | 9381.3 | 12.784 | 13.899 | 568942592 | 591056896 |
| 512 | 256 | 9778.8 | 24.555 | 26.25 | 571297792 | 593555456 |
| 512 | 512 | 10174.9 | 46.171 | 51.49 | 581599232 | 592654336 |
| 1024 | 256 | 9679.6 | 25.016 | 27.284 | 588992512 | 610430976 |
| 1024 | 512 | 9712.0 | 48.273 | 53.45 | 595451904 | 610861056 |
| 1024 | 1024 | 9904.1 | 80.211 | 111.46 | 596434944 | 612757504 |
### Overload (1.5× capacity, queue limit 2, 128 pending)
| variant | offered | completed | refused | p99 ms | completed in each run |
|---|---|---|---|---|---|
| r10 | 87103 | 53449 | 33654 | 25.107 | [53975, 52471, 53449] |
| r10_freeze | 87103 | 51764 | 35339 | 21.623 | [51858, 51764, 47085] |
| r11 | 87103 | 52782 | 34321 | 21.228 | [54652, 50660, 52782] |
| r11_settle | 87103 | 52269 | 34834 | 24.123 | [52936, 52269, 51006] |
### Latency budget (adaptive batch limits)
| budget µs | rate | bytes/s | p99 ms |
|---|---|---|---|
| 2000.0 | 4839.4 | 4827.9 | 7.127 |
| 5000.0 | 4839.4 | 4827.4 | 5.916 |
| 2000.0 | 7743.1 | 7748.1 | 60.031 |
| 5000.0 | 7743.1 | 7746.4 | 10.498 |

## Memory, allocation and tails (R11G)
| tree | marginal idle RSS B/drone | marginal active peak B/drone |
|---|---|---|
| r10 | 26150 | 124791 |
| r11 | 25716 | 123860 |
### Allocations per committed byte
| tree | route | container objects | tensor allocations | tensor bytes |
|---|---|---|---|---|
| r10 | direct | 3.2 | 311.0 | 172801 |
| r10 | recurrent | 11.9 | 1529.0 | 31803321 |
| r11 | direct | 3.2 | 301.0 | 166369 |
| r11 | recurrent | 16.2 | 1140.0 | 1834117 |
### Lifecycle churn (first and last sample)
| run | operations | RSS first | RSS last | objects first | objects last | reclaimed without GC | pool after |
|---|---|---|---|---|---|---|---|
| r10 | 10000 | 556470272 | 559153152 | 158015 | 158695 | [24, 24] | {'contexts': 0, 'address_banks': 0, 'chunks': 0, 'hits': 1785, 'misses': 3810} |
| r11 | 10000 | 557256704 | 558563328 | 159373 | 159559 | [24, 24] | {'contexts': 0, 'address_banks': 0, 'chunks': 0, 'hits': 3468, 'misses': 1214, 'blocks': 0, 'directories': 0, 'evidence_segments': 0, 'posting_groups': 0} |
| r11_settle | 10000 | 558067712 | 559071232 | 2923 | 3125 | [24, 24] | {'contexts': 0, 'address_banks': 0, 'chunks': 0, 'hits': 3468, 'misses': 1214, 'blocks': 0, 'directories': 0, 'evidence_segments': 0, 'posting_groups': 0} |
### 20000 direct bytes of one drone
| run | p50 ms | p99 ms | max ms | > 5 ms | > 20 ms | collections |
|---|---|---|---|---|---|---|
| r10 | 0.737 | 1.1 | 3.605 | 0 | 0 | {'0': {'count': 11, 'total_ms': 0.9, 'max_ms': 0.12}, '1': {'count': 1, 'total_ms': 0.9, 'max_ms': 0.87}} |
| r11 | 0.708 | 0.855 | 2.426 | 0 | 0 | {'0': {'count': 11, 'total_ms': 1.0, 'max_ms': 0.17}, '1': {'count': 1, 'total_ms': 0.3, 'max_ms': 0.27}} |
| r11_settle | 0.708 | 0.905 | 2.618 | 0 | 0 | {'0': {'count': 11, 'total_ms': 0.7, 'max_ms': 0.1}, '1': {'count': 1, 'total_ms': 0.1, 'max_ms': 0.1}} |

## Divergent swarms over long contexts (R11I)
Slope of the 64-byte increment against prefix pages: {'bytes_per_prefix_page': 0.0, 'intercept_bytes': 2896.0, 'points': [[128, 2896], [1024, 2896], [8192, 2896], [32768, 2896], [325632, 2896]]}
| pages | drones | contexts | shared B | private B/drone | +64 B private | +64 B Python | admit ms/drone | observe p50 ms | recurrent p50 ms | peak RSS | integrity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | shared | 0 | 204848 | 2896 | 4605 | 98.747 | 13.199 | 20.894 | 576397312 | True |
| 128 | 16 | shared | 186352 | 18496 | 2896 | 3827 | 6.545 | 12.306 | 15.543 | 590094336 | True |
| 128 | 64 | shared | 186352 | 18496 | 2896 | 3738 | 2.179 | 12.141 | 20.112 | 592908288 | True |
| 128 | 128 | shared | 186352 | 18496 | 2896 | 3600 | 1.865 | 12.309 | 18.176 | 596594688 | True |
| 128 | 256 | shared | 186352 | 18496 | 2896 | 3560 | 0.906 | 15.006 | 16.705 | 601198592 | True |
| 1024 | 1 | shared | 0 | 1509424 | 2896 | 4781 | 112.756 | 14.543 | 21.234 | 576905216 | True |
| 1024 | 16 | shared | 1490928 | 18496 | 2896 | 4024 | 7.631 | 12.852 | 17.388 | 596713472 | True |
| 1024 | 64 | shared | 1490928 | 18496 | 2896 | 3935 | 2.288 | 11.742 | 18.282 | 592715776 | True |
| 1024 | 128 | shared | 1490928 | 18496 | 2896 | 3830 | 2.129 | 15.011 | 18.066 | 596606976 | True |
| 1024 | 256 | shared | 1490928 | 18496 | 2896 | 3771 | 0.88 | 11.266 | 18.131 | 602042368 | True |
| 8192 | 1 | shared | 0 | 11946024 | 2896 | 5205 | 132.841 | 13.016 | 20.177 | 598016000 | True |
| 8192 | 16 | shared | 11927528 | 18496 | 2896 | 4711 | 8.607 | 12.116 | 23.161 | 609218560 | True |
| 8192 | 64 | shared | 11927528 | 18496 | 2896 | 4428 | 2.938 | 12.63 | 18.136 | 611487744 | True |
| 8192 | 128 | shared | 11927528 | 18496 | 2896 | 4358 | 1.873 | 11.947 | 20.079 | 616738816 | True |
| 8192 | 256 | shared | 11927528 | 18496 | 2896 | 4292 | 1.16 | 11.338 | 20.183 | 620191744 | True |
| 32768 | 1 | shared | 0 | 47728552 | 2896 | 6453 | 238.18 | 14.833 | 31.425 | 632872960 | True |
| 32768 | 16 | shared | 47710056 | 18496 | 2896 | 5759 | 14.722 | 13.277 | 25.829 | 651091968 | True |
| 32768 | 64 | shared | 47710056 | 18496 | 2896 | 5763 | 5.251 | 13.503 | 28.806 | 652087296 | True |
| 32768 | 128 | shared | 47710056 | 18496 | 2896 | 5641 | 3.773 | 15.681 | 29.391 | 652652544 | True |
| 32768 | 256 | shared | 47710056 | 18496 | 2896 | 5514 | 2.276 | 13.29 | 24.804 | 657453056 | True |
| 128 | 512 | shared | 186352 | 18496 | 2896 | 3474 | 0.697 | 12.275 | 20.585 | 624189440 | True |
| 128 | 1024 | shared | 186352 | 18496 | 2896 | 3461 | 0.663 | 12.601 | 20.816 | 657047552 | True |
| 8192 | 512 | shared | 11927528 | 18496 | 2896 | 4228 | 1.203 | 13.995 | 24.628 | 641634304 | True |
| 8192 | 1024 | shared | 11927528 | 18496 | 2896 | 4188 | 0.833 | 11.448 | 20.229 | 681988096 | True |
| 32768 | 512 | shared | 47710056 | 18496 | 2896 | 5478 | 2.118 | 15.935 | 28.363 | 680787968 | True |
| 32768 | 1024 | shared | 47710056 | 18496 | 2896 | 5442 | 2.061 | 15.312 | 30.94 | 711331840 | True |
| 325632 | 16 | shared | 474118688 | 18496 | 2896 | 9658 | 113.941 | 24.044 | 111.495 | 1091665920 | True |
| 128 | 16 | distinct | 0 | 204848 | 2896 | 3867 | 12.482 | 13.328 | 15.936 | 591638528 | True |
| 1024 | 16 | distinct | 0 | 1509420 | 2896 | 4200 | 15.377 | 12.806 | 16.07 | 611549184 | True |
| 8192 | 16 | distinct | 0 | 11946002 | 2896 | 4487 | 48.569 | 13.378 | 17.273 | 793276416 | True |

## Output conservation against the R10 commit (R11J)
Summary: {'compared_actions': 27244, 'equal': True, 'max_abs_logit_error': 0.0, 'max_recurrent_state_error': 0.0, 'top1_agreement': 1.0, 'seal_differences_explained': True}
| case | actions | max logit error | max state error | equal |
|---|---|---|---|---|
| unchanged/core@4t | 1200 | 0.0 | 0.0 | True |
| unchanged/evidence@4t | 600 | 0.0 | 0.0 | True |
| unchanged/full@4t | 600 | 0.0 | 0.0 | True |
| unchanged/experts@4t | 480 | 0.0 | 0.0 | True |
| unchanged/teacher_forced@4t | 400 | 0.0 | 0.0 | True |
| long/direct_4096@4t | 16384 | 0.0 | 0.0 | True |
| long/mixed_1500@4t | 4500 | 0.0 | 0.0 | True |
| near_ties/duplicate_pages@4t | 320 | 0.0 | 0.0 | True |
| near_ties/tied_logits@4t | 320 | 0.0 | 0.0 | True |
| unchanged/core@1t | 1200 | 0.0 | 0.0 | True |
| unchanged/full@1t | 600 | 0.0 | 0.0 | True |
| near_ties/duplicate_pages@1t | 320 | 0.0 | 0.0 | True |
| near_ties/tied_logits@1t | 320 | 0.0 | 0.0 | True |
### With seal()
| case | differences from R10 | unexplained | equals corrected |
|---|---|---|---|
| unchanged/full | 59 | 0 | True |
| unchanged/evidence | 64 | 0 | True |

## Device readiness (R11K)
CUDA available: False; every CUDA entry BLOCKED without a device.
```json
{
 "exactness": {
  "equal": true,
  "actions": 48,
  "bank_product_modes": {
   "cpu@4": "partitioned"
  }
 },
 "memory": {
  "ownership": {
   "private_mean": 64,
   "private_max": 64,
   "shared_bytes": 5982144,
   "by_kind": {
    "pages_and_keys": {
     "private": 0,
     "shared": 655360
    },
    "cue_directory": {
     "private": 0,
     "shared": 65536
    },
    "address_bank": {
     "private": 0,
     "shared": 4194304
    },
    "lexical_index": {
     "private": 0,
     "shared": 1048512
    },
    "recurrent_state": {
     "private": 0,
     "shared": 18432
    },
    "recent_bytes": {
     "private": 1024,
     "shared": 0
    }
   }
  }
 },
 "latency": {
  "direct": {
   "p50_ms": 1.297,
   "p99_ms": 2.226
  },
  "recurrent": {
   "p50_ms": 16.787,
   "p99_ms": 19.503
  }
 },
 "throughput": {
  "drones": 256,
  "bytes_per_second": 12079.3
 },
 "divergence": {
  "private_bytes_added_per_drone_by_64B": 21328
 },
 "conservation": {
  "max_logit_error": 0.0,
  "within_tolerance": true,
  "tolerance": 0.001,
  "routes_equal": true,
  "top1_agreement": 1.0,
  "actions": 64
 }
}
```

## Qualification
| suite | status | checks | blocked |
|---|---|---|---|
| predecessor | PASS_WITH_BLOCKED_GATES | 9/9 | 6 |
| q0_conservation | PASS | 4/4 | 0 |
| q1_dependency_closure | PASS | 31/31 | 0 |
| q2_ownership | PASS_WITH_BLOCKED_GATES | 47/47 | 1 |
| q3_execution | PASS_WITH_BLOCKED_GATES | 50/50 | 1 |
| q4_gradients | PASS | 35/35 | 0 |
| q5_geometry_temporal | PASS_WITH_BLOCKED_GATES | 71/71 | 1 |
| q6_experts | FAIL | 37/40 | 0 |
| q7_training | PASS | 43/43 | 0 |
| q8_performance | PASS | 47/47 | 0 |
| q10_device | PASS_WITH_BLOCKED_GATES | 1/1 | 4 |
| q10_swarm | PASS_WITH_BLOCKED_GATES | 97/97 | 1 |
| q11_conservation | PASS | 6/6 | 0 |
| q11_context | PASS | 28/28 | 0 |
| q11_device | PASS_WITH_BLOCKED_GATES | 3/3 | 7 |
| q11_experts | PASS | 16/16 | 0 |
| q11_kernels | PASS | 10/10 | 0 |
| q11_runtime | PASS | 14/14 | 0 |
| q11_scaling | PASS | 13/13 | 0 |
