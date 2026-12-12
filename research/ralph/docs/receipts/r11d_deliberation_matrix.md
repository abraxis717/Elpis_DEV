# R11D outcome-conditioned deliberation matrix

Seeds 2000-2019 (20), one declared task per family per seed, 40 paired episodes per world. Primary compute price 1/1000000 per unit (nodes + 50 per admission evaluation, the plan charged in full to its task). Wall 597.6 s with 4 workers.

## Hypotheses (preregistered)

| id | result | statement |
|---|---|---|
| H1 | PASS | per family, well-specified, exact net value at PRICE: oc_exact - strongest heuristic (chosen after the fact among HEURISTICS), paired per task, seed-bootstrap CI95 lower > 0; H1 holds if at least one family supports it |
| H2 | PASS | (a) R10D bench on seeds 2000-2019: exact_dp - no_acquisition scored net at u_max 3, CI95 upper < 0; (b) r10d_design_necessary planned - exact value, pooled per seed, CI95 lower > 0; (c) design_exact value >= r10d_design_necessary value on every task |
| H3 | PASS | (a) planned == exact value for design_exact and oc_exact, planned <= exact value for greedy, bounded and robust, on every task; (b) well-specified: |Monte Carlo mean - mean exact value| <= 4 SE per family and policy |
| H4 | PASS | well-specified: scope-valid incorrect commitments <= 1/4 of scope-valid episodes, every family and policy; zero ADAPTIVITY_SET_EXCEEDED; zero episodes over budget in any world |
| H5 | PASS | every applicable world ran for every task and policy (mechanical); expectations reported, not gated |
| H6 | PASS | node budget 50: design_exact, oc_exact, robust, bounded complete or RESOURCE_EXHAUSTED with abstention and no action, zero commitments under exhaustion; bounded's root bounds contain the exact value at its K |
| H7 | PASS | family A: >= 1 task where the exact plan diagnoses first and branches on the report; family B: >= 1 task where the exact plan's first action has one-step value <= 0 and exact value > stopping |
| H8 | PASS | V_R <= V_P <= V_B on every task where the Pareto oracle fits 5000 nodes and a front of 2000 |
| H9a | PASS | per family, well-specified, exact value at price 0: oc_exact - design_exact (conditioning on reading values over the exact value-blind contingent plan), paired per task, CI95 lower > 0; holds if at least one family supports it |
| H9b | PASS | as H9a, net of compute at PRICE; holds if at least one family supports it |

## H1 per family (well-specified, exact net value at the primary price)

| family | strongest heuristic | oc_exact - strongest | oc_exact - design_exact | oc_exact - r10d | design_exact - strongest | robust - strongest | bounded - strongest | break-even price | supports H1 |
|---|---|---|---|---|---|---|---|---|---|
| A_diagnostic | fixed_sequence | +3.671 [+3.061, +4.455] | -0.073 [-0.135, -0.024] | +7.328 [+6.229, +8.415] | +3.744 [+3.156, +4.515] | +3.673 [+3.066, +4.457] | +3.797 [+3.215, +4.559] | 2.77e-05 | True |
| B_complementary | direct_threshold | +0.029 [-0.008, +0.067] | -0.004 [-0.005, -0.004] | +0.348 [+0.104, +0.661] | +0.034 [-0.004, +0.071] | +0.029 [-0.008, +0.067] | -0.173 [-0.348, -0.023] | 4.66e-06 | False |
| C_competing | greedy | -0.792 [-0.960, -0.625] | +0.367 [+0.032, +0.707] | +0.178 [-0.301, +0.657] | -1.158 [-1.421, -0.883] | -3.252 [-3.826, -2.659] | -0.126 [-0.138, -0.116] | 3.61e-08 | False |
| D_failure_aware | greedy | +0.527 [+0.270, +0.809] | -0.038 [-0.042, -0.034] | +1.870 [+1.080, +2.720] | +0.565 [+0.311, +0.845] | +0.527 [+0.270, +0.809] | +0.514 [+0.258, +0.802] | 8.62e-06 | True |
| E_irreversible | greedy | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | +8.251 [+5.517, +11.317] | -0.006 [-0.007, -0.004] | -6.464 [-6.714, -6.221] | -0.005 [-0.005, -0.004] | - | False |
| F_computational | fixed_sequence | +1.494 [+1.239, +1.748] | +0.042 [-0.061, +0.159] | +1.667 [+1.407, +1.921] | +1.452 [+1.118, +1.772] | +1.408 [+1.125, +1.685] | +0.180 [-0.209, +0.572] | 9.00e-06 | True |

## H9 per family (well-specified, oc_exact - design_exact, exact values)

| family | price 0 | primary price | tasks on the adaptive route | tasks with a strict gain | supports H9a | supports H9b |
|---|---|---|---|---|---|---|
| A_diagnostic | +0.000 [+0.000, +0.000] | -0.073 [-0.135, -0.024] | 0 | 0 | False | False |
| B_complementary | +0.000 [+0.000, +0.000] | -0.004 [-0.005, -0.004] | 0 | 0 | False | False |
| C_competing | +0.844 [+0.562, +1.126] | +0.367 [+0.032, +0.707] | 15 | 15 | True | True |
| D_failure_aware | +0.000 [+0.000, +0.000] | -0.038 [-0.042, -0.034] | 0 | 0 | False | False |
| E_irreversible | +0.000 [+0.000, +0.000] | -0.008 [-0.010, -0.007] | 0 | 0 | False | False |
| F_computational | +0.139 [+0.040, +0.252] | +0.042 [-0.061, +0.159] | 6 | 6 | True | False |

Price sweep, oc_exact minus the strongest heuristic:

| family | 0 | 1/10000000 | 1/1000000 | 1/100000 |
|---|---|---|---|---|
| A_diagnostic | +3.809 [+3.228, +4.570] | +3.795 [+3.214, +4.555] | +3.671 [+3.061, +4.455] | +2.435 [+1.137, +3.673] |
| B_complementary | +0.037 [+0.000, +0.075] | +0.037 [-0.001, +0.074] | +0.029 [-0.008, +0.067] | -0.043 [-0.076, -0.005] |
| C_competing | +0.030 [+0.000, +0.089] | -0.052 [-0.096, +0.019] | -0.792 [-0.960, -0.625] | -8.187 [-9.658, -6.786] |
| D_failure_aware | +0.597 [+0.344, +0.876] | +0.590 [+0.337, +0.869] | +0.527 [+0.270, +0.809] | -0.096 [-0.419, +0.232] |
| E_irreversible | +0.000 [+0.000, +0.000] | -0.001 [-0.002, -0.001] | -0.014 [-0.017, -0.011] | -0.140 [-0.168, -0.112] |
| F_computational | +1.680 [+1.421, +1.938] | +1.662 [+1.403, +1.919] | +1.494 [+1.239, +1.748] | -0.187 [-0.402, +0.030] |

## A_diagnostic: well-specified world

| policy | exact value | planned | MC value (SE) | commit | incorrect | selective risk | actions | plan units | online units | plan s | online ms | retained B | K | route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_acquisition | 0.000 | - | 0.000 (0.000) | 0.000 | 0 | - | 0.0 | 0 | 0 | 0.000 | 0.00 | 14 | {'1': 20} | {'': 20} |
| direct_threshold | -7.100 | - | -7.100 (0.035) | 0.000 | 0 | - | 3.9 | 0 | 0 | 0.000 | 0.09 | 197 | {'1': 20} | {'': 20} |
| fixed_sequence | 1.391 | - | 1.438 (0.095) | 0.889 | 0 | 0.0 | 3.6 | 0 | 0 | 0.000 | 0.07 | 179 | {'1': 20} | {'': 20} |
| cheapest_first | -7.100 | - | -7.100 (0.035) | 0.000 | 0 | - | 3.9 | 0 | 0 | 0.000 | 0.09 | 197 | {'1': 20} | {'': 20} |
| entropy | -2.250 | - | -2.250 (0.027) | 0.000 | 0 | - | 1.0 | 0 | 0 | 0.000 | 0.03 | 59 | {'1': 20} | {'': 20} |
| greedy | 0.000 | 0.000 | 0.000 (0.000) | 0.000 | 0 | - | 0.0 | 512 | 0 | 0.001 | 0.00 | 14 | {'1': 20} | {'ADAPTIVE': 20} |
| r10d_design_necessary | -2.266 | 5.500 | -2.312 (0.158) | 0.219 | 0 | 0.0 | 2.0 | 17 | 0 | 0.000 | 0.05 | 107 | {'1': 20} | {'': 20} |
| design_exact | 5.200 | 5.200 | 5.200 (0.043) | 1.000 | 0 | 0.0 | 2.0 | 64355 | 0 | 0.256 | 0.05 | 102 | {'1': 20} | {'': 20} |
| oc_exact | 5.200 | 5.200 | 5.200 (0.043) | 1.000 | 0 | 0.0 | 2.0 | 137425 | 0 | 0.896 | 0.06 | 102 | {'1': 20} | {'BLIND': 20} |
| robust | 5.200 | 5.200 | 5.200 (0.043) | 1.000 | 0 | 0.0 | 2.0 | 135864 | 0 | 0.957 | 0.06 | 102 | {'1': 20} | {'BLIND': 20} |
| bounded | 5.200 | 5.200 | 5.200 (0.043) | 1.000 | 0 | 0.0 | 2.0 | 12290 | 30 | 0.020 | 0.05 | 102 | {'2': 20} | {'ADAPTIVE': 20} |

## B_complementary: well-specified world

| policy | exact value | planned | MC value (SE) | commit | incorrect | selective risk | actions | plan units | online units | plan s | online ms | retained B | K | route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_acquisition | 0.000 | - | 0.000 (0.000) | 0.000 | 0 | - | 0.0 | 0 | 0 | 0.000 | 0.00 | 14 | {'1': 20} | {'': 20} |
| direct_threshold | 7.594 | - | 7.607 (0.028) | 1.000 | 0 | 0.0 | 2.0 | 0 | 0 | 0.000 | 0.06 | 102 | {'1': 20} | {'': 20} |
| fixed_sequence | 4.170 | - | 4.051 (0.100) | 1.000 | 16 | 0.02 | 3.3175 | 0 | 0 | 0.000 | 0.06 | 166 | {'1': 20} | {'': 20} |
| cheapest_first | 7.594 | - | 7.607 (0.028) | 1.000 | 0 | 0.0 | 2.0 | 0 | 0 | 0.000 | 0.06 | 102 | {'1': 20} | {'': 20} |
| entropy | 6.950 | - | 6.950 (0.016) | 1.000 | 0 | 0.0 | 1.0 | 0 | 0 | 0.000 | 0.03 | 59 | {'1': 20} | {'': 20} |
| greedy | 6.950 | 6.950 | 6.950 (0.016) | 1.000 | 0 | 0.0 | 1.0 | 1197 | 0 | 0.001 | 0.03 | 59 | {'1': 20} | {'ADAPTIVE': 20} |
| r10d_design_necessary | 7.275 | 7.584 | 7.343 (0.064) | 0.958 | 0 | 0.0 | 1.5575 | 27 | 0 | 0.001 | 0.04 | 85 | {'1': 20} | {'': 20} |
| design_exact | 7.631 | 7.631 | 7.654 (0.025) | 1.000 | 0 | 0.0 | 1.85 | 3890 | 0 | 0.007 | 0.05 | 97 | {'1': 20} | {'': 20} |
| oc_exact | 7.631 | 7.631 | 7.654 (0.025) | 1.000 | 0 | 0.0 | 1.85 | 8039 | 0 | 0.022 | 0.06 | 97 | {'1': 20} | {'BLIND': 20} |
| robust | 7.631 | 7.631 | 7.654 (0.025) | 1.000 | 0 | 0.0 | 1.85 | 8039 | 0 | 0.021 | 0.06 | 97 | {'1': 20} | {'BLIND': 20} |
| bounded | 7.425 | 7.425 | 7.425 (0.021) | 1.000 | 0 | 0.0 | 1.4 | 4462 | 16 | 0.009 | 0.04 | 78 | {'1': 11, '2': 9} | {'ADAPTIVE': 20} |

## C_competing: well-specified world

| policy | exact value | planned | MC value (SE) | commit | incorrect | selective risk | actions | plan units | online units | plan s | online ms | retained B | K | route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_acquisition | 7.953 | - | 8.040 (0.200) | 0.670 | 0 | 0.0 | 0.0 | 0 | 0 | 0.000 | 0.00 | 48 | {'1': 20} | {'': 20} |
| direct_threshold | 7.953 | - | 8.040 (0.200) | 0.670 | 0 | 0.0 | 0.0 | 0 | 0 | 0.000 | 0.02 | 48 | {'1': 20} | {'': 20} |
| fixed_sequence | 4.297 | - | 4.250 (0.102) | 1.000 | 10 | 0.0125 | 3.0 | 0 | 0 | 0.000 | 0.06 | 189 | {'1': 20} | {'': 20} |
| cheapest_first | 7.953 | - | 8.040 (0.200) | 0.670 | 0 | 0.0 | 0.0 | 0 | 0 | 0.000 | 0.02 | 48 | {'1': 20} | {'': 20} |
| entropy | 7.953 | - | 8.040 (0.200) | 0.670 | 0 | 0.0 | 0.0 | 0 | 0 | 0.000 | 0.01 | 48 | {'1': 20} | {'': 20} |
| greedy | 8.980 | 8.980 | 9.024 (0.149) | 0.869 | 0 | 0.0 | 0.2775 | 56562 | 0 | 0.179 | 0.02 | 61 | {'2': 16, '1': 4} | {'ADAPTIVE': 20} |
| r10d_design_necessary | 7.953 | 12.000 | 8.040 (0.200) | 0.670 | 0 | 0.0 | 0.0 | 47 | 0 | 0.001 | 0.01 | 48 | {'1': 20} | {'': 20} |
| design_exact | 8.166 | 8.166 | 8.305 (0.179) | 0.746 | 0 | 0.0 | 0.15 | 400717 | 0 | 2.293 | 0.02 | 55 | {'1': 20} | {'': 20} |
| oc_exact | 9.010 | 9.010 | 9.014 (0.144) | 0.877 | 0 | 0.0 | 0.3063 | 878223 | 0 | 7.869 | 0.02 | 62 | {'2': 15, '1': 5} | {'ADAPTIVE': 15, 'BLIND': 5} |
| robust | 6.550 | 6.550 | 6.550 (0.041) | 1.000 | 0 | 0.0 | 1.0 | 878717 | 0 | 9.293 | 0.04 | 94 | {'1': 20} | {'BLIND': 20} |
| bounded | 8.980 | 8.980 | 9.024 (0.149) | 0.869 | 0 | 0.0 | 0.2775 | 182446 | 91 | 0.686 | 0.02 | 61 | {'2': 16, '1': 4} | {'ADAPTIVE': 20} |

## D_failure_aware: well-specified world

| policy | exact value | planned | MC value (SE) | commit | incorrect | selective risk | actions | plan units | online units | plan s | online ms | retained B | K | route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_acquisition | 0.000 | - | 0.000 (0.000) | 0.000 | 0 | - | 0.0 | 0 | 0 | 0.000 | 0.00 | 14 | {'1': 20} | {'': 20} |
| direct_threshold | 6.847 | - | 6.686 (0.145) | 0.915 | 0 | 0.0 | 2.4638 | 0 | 0 | 0.000 | 0.06 | 97 | {'1': 20} | {'': 20} |
| fixed_sequence | 3.813 | - | 3.925 (0.043) | 1.000 | 3 | 0.00375 | 3.9 | 0 | 0 | 0.000 | 0.07 | 164 | {'1': 20} | {'': 20} |
| cheapest_first | 6.847 | - | 6.686 (0.145) | 0.915 | 0 | 0.0 | 2.4638 | 0 | 0 | 0.000 | 0.06 | 97 | {'1': 20} | {'': 20} |
| entropy | 6.847 | - | 6.686 (0.145) | 0.915 | 0 | 0.0 | 2.4638 | 0 | 0 | 0.000 | 0.06 | 97 | {'1': 20} | {'': 20} |
| greedy | 6.900 | 6.900 | 6.900 (0.027) | 1.000 | 0 | 0.0 | 1.0 | 1641 | 0 | 0.002 | 0.04 | 59 | {'1': 20} | {'ADAPTIVE': 20} |
| r10d_design_necessary | 5.556 | 7.654 | 5.724 (0.152) | 0.726 | 0 | 0.0 | 1.3562 | 107 | 0 | 0.003 | 0.04 | 64 | {'1': 20} | {'': 20} |
| design_exact | 7.497 | 7.497 | 7.515 (0.069) | 0.999 | 0 | 0.0 | 1.8525 | 32855 | 0 | 0.077 | 0.06 | 82 | {'1': 20} | {'': 20} |
| oc_exact | 7.497 | 7.497 | 7.515 (0.069) | 0.999 | 0 | 0.0 | 1.8525 | 70881 | 0 | 0.345 | 0.06 | 82 | {'1': 20} | {'BLIND': 20} |
| robust | 7.497 | 7.497 | 7.515 (0.069) | 0.999 | 0 | 0.0 | 1.8525 | 70881 | 0 | 0.345 | 0.06 | 82 | {'1': 20} | {'BLIND': 20} |
| bounded | 7.423 | 6.967 | 7.410 (0.080) | 0.986 | 0 | 0.0 | 1.7263 | 10170 | 36 | 0.031 | 0.05 | 79 | {'2': 16, '1': 4} | {'ADAPTIVE': 20} |

## E_irreversible: well-specified world

| policy | exact value | planned | MC value (SE) | commit | incorrect | selective risk | actions | plan units | online units | plan s | online ms | retained B | K | route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_acquisition | -1.817 | - | -0.637 (0.872) | 1.000 | 151 | 0.18875 | 0.0 | 0 | 0 | 0.000 | 0.00 | 30 | {'1': 20} | {'': 20} |
| direct_threshold | -1.817 | - | -0.637 (0.872) | 1.000 | 151 | 0.18875 | 0.0 | 0 | 0 | 0.000 | 0.01 | 30 | {'1': 20} | {'': 20} |
| fixed_sequence | -0.061 | - | 0.475 (0.369) | 0.839 | 35 | 0.052161 | 2.75 | 0 | 0 | 0.000 | 0.06 | 163 | {'1': 20} | {'': 20} |
| cheapest_first | -1.817 | - | -0.637 (0.872) | 1.000 | 151 | 0.18875 | 0.0 | 0 | 0 | 0.000 | 0.01 | 30 | {'1': 20} | {'': 20} |
| entropy | -1.817 | - | -0.637 (0.872) | 1.000 | 151 | 0.18875 | 0.0 | 0 | 0 | 0.000 | 0.01 | 30 | {'1': 20} | {'': 20} |
| greedy | 6.450 | 6.450 | 6.713 (0.147) | 0.814 | 2 | 0.003072 | 0.95 | 1907 | 0 | 0.004 | 0.03 | 82 | {'1': 20} | {'ADAPTIVE': 20} |
| r10d_design_necessary | -1.817 | 10.000 | -0.637 (0.872) | 1.000 | 151 | 0.18875 | 0.0 | 10 | 0 | 0.000 | 0.01 | 30 | {'1': 20} | {'': 20} |
| design_exact | 6.450 | 6.450 | 6.713 (0.147) | 0.814 | 2 | 0.003072 | 0.95 | 7609 | 0 | 0.027 | 0.03 | 82 | {'1': 20} | {'': 20} |
| oc_exact | 6.450 | 6.450 | 6.713 (0.147) | 0.814 | 2 | 0.003072 | 0.95 | 15892 | 0 | 0.064 | 0.03 | 82 | {'1': 20} | {'BLIND': 20} |
| robust | 0.000 | 0.000 | 0.000 (0.000) | 0.000 | 0 | - | 0.0 | 15888 | 0 | 0.070 | 0.01 | 30 | {'1': 20} | {'BLIND': 20} |
| bounded | 6.450 | 6.450 | 6.713 (0.147) | 0.814 | 2 | 0.003072 | 0.95 | 6643 | 90 | 0.014 | 0.03 | 82 | {'1': 20} | {'ADAPTIVE': 20} |

## F_computational: well-specified world

| policy | exact value | planned | MC value (SE) | commit | incorrect | selective risk | actions | plan units | online units | plan s | online ms | retained B | K | route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_acquisition | 0.000 | - | 0.000 (0.000) | 0.000 | 0 | - | 0.0 | 0 | 0 | 0.000 | 0.00 | 30 | {'1': 20} | {'': 20} |
| direct_threshold | 6.367 | - | 6.638 (0.136) | 0.819 | 0 | 0.0 | 2.0 | 0 | 0 | 0.000 | 0.09 | 126 | {'1': 20} | {'': 20} |
| fixed_sequence | 6.540 | - | 6.650 (0.070) | 1.000 | 7 | 0.00875 | 3.8 | 0 | 0 | 0.000 | 0.08 | 219 | {'1': 20} | {'': 20} |
| cheapest_first | 6.367 | - | 6.638 (0.136) | 0.819 | 0 | 0.0 | 2.0 | 0 | 0 | 0.000 | 0.09 | 126 | {'1': 20} | {'': 20} |
| entropy | -0.775 | - | -0.775 (0.009) | 0.000 | 0 | - | 1.0 | 0 | 0 | 0.000 | 0.04 | 78 | {'1': 20} | {'': 20} |
| greedy | 0.000 | 0.000 | 0.000 (0.000) | 0.000 | 0 | - | 0.0 | 5102 | 0 | 0.007 | 0.01 | 30 | {'1': 20} | {'ADAPTIVE': 20} |
| r10d_design_necessary | 6.367 | 8.450 | 6.638 (0.136) | 0.819 | 0 | 0.0 | 2.0 | 8 | 0 | 0.000 | 0.06 | 126 | {'1': 20} | {'': 20} |
| design_exact | 8.081 | 8.081 | 8.075 (0.041) | 1.000 | 2 | 0.0025 | 2.15 | 89441 | 0 | 0.242 | 0.08 | 140 | {'1': 20} | {'': 20} |
| oc_exact | 8.220 | 8.220 | 8.264 (0.038) | 0.996 | 1 | 0.001255 | 2.1587 | 186698 | 0 | 0.712 | 0.08 | 138 | {'1': 14, '2': 6} | {'BLIND': 14, 'ADAPTIVE': 6} |
| robust | 8.135 | 8.028 | 8.136 (0.043) | 0.993 | 1 | 0.001259 | 2.1675 | 186298 | 0 | 0.720 | 0.09 | 139 | {'1': 17, '2': 3} | {'BLIND': 17, 'ADAPTIVE': 3} |
| bounded | 6.872 | 6.872 | 7.190 (0.100) | 0.899 | 0 | 0.0 | 1.925 | 151114 | 444 | 0.444 | 0.09 | 129 | {'2': 18, '1': 2} | {'ADAPTIVE': 20} |

## Misspecification (Monte Carlo, paired per task, net at the primary price)

| family | world | oc_exact - strongest | oc_exact - design_exact | robust - strongest | incorrect commitments (policies with any) |
|---|---|---|---|---|---|
| A_diagnostic | well_specified | +3.625 [+3.044, +4.395] | -0.073 [-0.135, -0.024] | +3.627 [+3.045, +4.396] | - |
| A_diagnostic | wrong_noise | +2.175 [+1.474, +2.767] | -0.073 [-0.135, -0.024] | +2.177 [+1.477, +2.767] | fixed_sequence 130, r10d_design_necessary 32, design_exact 188, oc_exact 188, robust 188 |
| A_diagnostic | wrong_availability | +4.048 [+3.718, +4.365] | -0.073 [-0.135, -0.024] | +4.049 [+3.721, +4.365] | - |
| A_diagnostic | costlier_actions | +4.950 [+4.440, +5.565] | -0.073 [-0.135, -0.024] | +4.952 [+4.442, +5.565] | - |
| A_diagnostic | unmodeled_dependence | +3.100 [+2.036, +4.046] | -0.073 [-0.135, -0.024] | +3.102 [+2.038, +4.048] | fixed_sequence 273, r10d_design_necessary 34, design_exact 294, oc_exact 294, robust 294, bounded 93 |
| A_diagnostic | family_omits_truth | +2.200 [+0.405, +3.680] | -0.073 [-0.135, -0.024] | +2.202 [+0.406, +3.683] | fixed_sequence 684, r10d_design_necessary 269, design_exact 736, oc_exact 736, robust 736, bounded 612 |
| A_diagnostic | different_consequences | +3.625 [+3.044, +4.395] | -0.073 [-0.135, -0.024] | +3.627 [+3.045, +4.396] | - |
| A_diagnostic | prior_shift | +3.663 [+3.063, +4.435] | -0.073 [-0.135, -0.024] | +3.664 [+3.066, +4.437] | - |
| B_complementary | well_specified | +0.039 [-0.008, +0.092] | -0.004 [-0.005, -0.004] | +0.039 [-0.008, +0.092] | fixed_sequence 16 |
| B_complementary | wrong_noise | +0.014 [-0.157, +0.159] | -0.004 [-0.005, -0.004] | +0.014 [-0.157, +0.159] | direct_threshold 119, fixed_sequence 146, cheapest_first 119, entropy 197, greedy 197, r10d_design_necessary 129, design_exact 120, oc_exact 120, robust 120, bounded 64 |
| B_complementary | wrong_availability | +0.026 [-0.024, +0.097] | -0.004 [-0.005, -0.004] | +0.026 [-0.024, +0.097] | fixed_sequence 8 |
| B_complementary | costlier_actions | +0.062 [-0.008, +0.143] | -0.004 [-0.005, -0.004] | +0.062 [-0.008, +0.143] | fixed_sequence 16 |
| B_complementary | unmodeled_dependence | -0.311 [-0.699, -0.008] | -0.004 [-0.005, -0.004] | -0.311 [-0.699, -0.008] | direct_threshold 169, fixed_sequence 383, cheapest_first 169, entropy 319, greedy 319, r10d_design_necessary 203, design_exact 183, oc_exact 183, robust 183, bounded 151 |
| B_complementary | family_omits_truth | +1.414 [-0.008, +2.927] | -0.004 [-0.005, -0.004] | +1.414 [-0.008, +2.927] | direct_threshold 632, fixed_sequence 305, cheapest_first 632, r10d_design_necessary 446, design_exact 577, oc_exact 577, robust 577, bounded 320 |
| B_complementary | different_consequences | +0.039 [-0.008, +0.092] | -0.004 [-0.005, -0.004] | +0.039 [-0.008, +0.092] | fixed_sequence 16 |
| B_complementary | prior_shift | not applicable | | | |
| C_competing | well_specified | -0.832 [-0.969, -0.697] | +0.231 [-0.082, +0.563] | -3.296 [-3.988, -2.630] | fixed_sequence 10 |
| C_competing | wrong_noise | -0.797 [-0.960, -0.633] | +0.386 [-0.047, +0.863] | -3.161 [-3.886, -2.465] | no_acquisition 29, direct_threshold 29, fixed_sequence 75, cheapest_first 29, entropy 29, greedy 9, r10d_design_necessary 29, design_exact 27, oc_exact 10, robust 33, bounded 9 |
| C_competing | wrong_availability | -0.817 [-0.966, -0.675] | -0.294 [-0.598, +0.028] | -3.441 [-4.241, -2.690] | fixed_sequence 7 |
| C_competing | costlier_actions | -0.889 [-1.054, -0.733] | -0.202 [-0.630, +0.267] | -5.320 [-6.299, -4.380] | fixed_sequence 10 |
| C_competing | unmodeled_dependence | -0.862 [-0.997, -0.722] | +2.931 [+1.939, +3.902] | -3.806 [-4.523, -3.089] | no_acquisition 157, direct_threshold 157, fixed_sequence 298, cheapest_first 157, entropy 157, greedy 62, r10d_design_necessary 157, design_exact 153, oc_exact 63, robust 79, bounded 62 |
| C_competing | family_omits_truth | -1.432 [-2.669, -0.736] | -0.864 [-2.892, +1.571] | -20.801 [-22.783, -18.893] | fixed_sequence 512, greedy 112, design_exact 87, oc_exact 125, robust 648, bounded 112 |
| C_competing | different_consequences | -0.832 [-0.969, -0.697] | +0.231 [-0.082, +0.563] | -3.296 [-3.988, -2.630] | fixed_sequence 10 |
| C_competing | prior_shift | -0.702 [-0.957, -0.350] | +1.200 [+0.581, +1.878] | -0.835 [-1.524, -0.174] | fixed_sequence 10 |
| D_failure_aware | well_specified | +0.546 [+0.222, +0.917] | -0.038 [-0.042, -0.034] | +0.546 [+0.222, +0.917] | fixed_sequence 3 |
| D_failure_aware | wrong_noise | +0.396 [-0.357, +1.115] | -0.038 [-0.042, -0.034] | +0.396 [-0.357, +1.115] | direct_threshold 192, fixed_sequence 117, cheapest_first 192, entropy 192, greedy 198, r10d_design_necessary 153, design_exact 204, oc_exact 204, robust 204, bounded 39 |
| D_failure_aware | wrong_availability | -0.284 [-0.849, +0.303] | -0.038 [-0.042, -0.034] | -0.284 [-0.849, +0.303] | - |
| D_failure_aware | costlier_actions | +0.860 [+0.374, +1.414] | -0.038 [-0.042, -0.034] | +0.860 [+0.374, +1.414] | fixed_sequence 3 |
| D_failure_aware | unmodeled_dependence | -4.829 [-5.865, -3.736] | -0.038 [-0.042, -0.034] | -4.829 [-5.865, -3.736] | direct_threshold 276, fixed_sequence 196, cheapest_first 276, entropy 276, r10d_design_necessary 180, design_exact 215, oc_exact 215, robust 215, bounded 88 |
| D_failure_aware | family_omits_truth | -5.004 [-7.460, -2.733] | -0.038 [-0.042, -0.034] | -5.004 [-7.460, -2.733] | direct_threshold 341, fixed_sequence 165, cheapest_first 341, entropy 341, r10d_design_necessary 222, design_exact 222, oc_exact 222, robust 222, bounded 208 |
| D_failure_aware | different_consequences | +0.546 [+0.222, +0.917] | -0.038 [-0.042, -0.034] | +0.546 [+0.222, +0.917] | fixed_sequence 3 |
| D_failure_aware | prior_shift | not applicable | | | |
| E_irreversible | well_specified | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | -6.726 [-7.113, -6.375] | no_acquisition 151, direct_threshold 151, fixed_sequence 35, cheapest_first 151, entropy 151, greedy 2, r10d_design_necessary 151, design_exact 2, oc_exact 2, bounded 2 |
| E_irreversible | wrong_noise | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | +3.249 [+1.035, +5.836] | no_acquisition 307, direct_threshold 307, fixed_sequence 139, cheapest_first 307, entropy 307, greedy 158, r10d_design_necessary 307, design_exact 158, oc_exact 158, bounded 158 |
| E_irreversible | wrong_availability | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | -6.726 [-7.113, -6.375] | no_acquisition 151, direct_threshold 151, fixed_sequence 72, cheapest_first 151, entropy 151, greedy 2, r10d_design_necessary 151, design_exact 2, oc_exact 2, bounded 2 |
| E_irreversible | costlier_actions | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | -6.051 [-6.526, -5.614] | no_acquisition 151, direct_threshold 151, fixed_sequence 35, cheapest_first 151, entropy 151, greedy 2, r10d_design_necessary 151, design_exact 2, oc_exact 2, bounded 2 |
| E_irreversible | unmodeled_dependence | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | +7.949 [+5.260, +11.024] | no_acquisition 378, direct_threshold 378, fixed_sequence 336, cheapest_first 378, entropy 378, greedy 230, r10d_design_necessary 378, design_exact 230, oc_exact 230, bounded 230 |
| E_irreversible | family_omits_truth | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | -6.726 [-7.113, -6.375] | no_acquisition 151, direct_threshold 151, fixed_sequence 153, cheapest_first 151, entropy 151, greedy 2, r10d_design_necessary 151, design_exact 2, oc_exact 2, bounded 2 |
| E_irreversible | different_consequences | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | -6.626 [-6.951, -6.302] | no_acquisition 151, direct_threshold 151, fixed_sequence 35, cheapest_first 151, entropy 151, greedy 2, r10d_design_necessary 151, design_exact 2, oc_exact 2, bounded 2 |
| E_irreversible | prior_shift | -0.014 [-0.017, -0.011] | -0.008 [-0.010, -0.007] | -2.626 [-3.263, -1.775] | no_acquisition 445, direct_threshold 445, fixed_sequence 60, cheapest_first 445, entropy 445, greedy 19, r10d_design_necessary 445, design_exact 19, oc_exact 19, bounded 19 |
| F_computational | well_specified | +1.427 [+1.185, +1.675] | +0.091 [-0.035, +0.238] | +1.300 [+1.033, +1.552] | fixed_sequence 7, design_exact 2, oc_exact 1, robust 1 |
| F_computational | wrong_noise | -0.320 [-1.202, +0.683] | +0.970 [+0.242, +1.825] | -0.711 [-1.667, +0.332] | direct_threshold 40, fixed_sequence 68, cheapest_first 40, r10d_design_necessary 40, design_exact 166, oc_exact 121, robust 141, bounded 20 |
| F_computational | wrong_availability | +1.658 [+1.352, +1.971] | -0.052 [-0.195, +0.080] | +1.527 [+1.169, +1.885] | fixed_sequence 7, design_exact 2, oc_exact 1, robust 1 |
| F_computational | costlier_actions | +2.178 [+1.828, +2.546] | +0.192 [-0.001, +0.416] | +2.006 [+1.613, +2.392] | fixed_sequence 7, design_exact 2, oc_exact 1, robust 1 |
| F_computational | unmodeled_dependence | +0.186 [-0.949, +1.401] | +1.800 [+0.361, +3.313] | -0.566 [-1.945, +0.901] | direct_threshold 34, fixed_sequence 138, cheapest_first 34, r10d_design_necessary 34, design_exact 250, oc_exact 169, robust 204, bounded 126 |
| F_computational | family_omits_truth | -0.089 [-0.752, +0.614] | +0.850 [+0.083, +1.684] | -0.443 [-1.423, +0.508] | direct_threshold 40, fixed_sequence 49, cheapest_first 40, r10d_design_necessary 40, design_exact 125, oc_exact 87, robust 103, bounded 14 |
| F_computational | different_consequences | +1.577 [+1.292, +1.868] | +0.116 [-0.032, +0.283] | +1.450 [+1.166, +1.735] | fixed_sequence 7, design_exact 2, oc_exact 1, robust 1 |
| F_computational | prior_shift | +1.545 [+1.203, +1.919] | -0.004 [-0.079, +0.084] | +1.486 [+1.156, +1.845] | fixed_sequence 14 |

## Other hypotheses

* H2 (C14): R10D bench exact_dp - no_acquisition at u_max 3 -5.460 [-5.773, -5.125]; r10d planned - exact value +4.687 [+4.098, +5.318]; design_exact below r10d on 0 tasks.
* H3 (C15): identity violations 0, bound violations 0, Monte Carlo outside 4 SE: none.
* H4: adaptivity refusals (well-specified) 0, by world {'well_specified': 0, 'wrong_noise': 0, 'wrong_availability': 24, 'costlier_actions': 0, 'unmodeled_dependence': 0, 'family_omits_truth': 0, 'different_consequences': 0, 'prior_shift': 0}; episodes over budget 0; worst scope-valid miss rate 0.0200.
* H6 (C17): exhausted runs at 50 nodes {'design_exact': 99, 'oc_exact': 351, 'robust': 351, 'bounded': 351} of 360 each; violations 0; bounded bounds exact on 120 tasks, failures 0, positive gap on 76.
* H7: C12 tasks [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019]; C13 tasks [2001, 2002, 2003, 2004, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2018, 2019].
* H8: Pareto oracle exact on 92 tasks, exhausted on 28; chain violations none; positive rectangular gap on 7 (max 0.2786458333333333).

## Planning memory (first seed per family, tracemalloc peak during planning)

| family | no_acquisition | direct_threshold | fixed_sequence | cheapest_first | entropy | greedy | r10d_design_necessary | design_exact | oc_exact | robust | bounded |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_diagnostic | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 17 KiB | 5 KiB | 88 KiB | 267 KiB | 392 KiB | 243 KiB |
| B_complementary | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 45 KiB | 11 KiB | 186 KiB | 837 KiB | 808 KiB | 212 KiB |
| C_competing | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 4376 KiB | 13 KiB | 47991 KiB | 191736 KiB | 241083 KiB | 21881 KiB |
| D_failure_aware | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 51 KiB | 21 KiB | 1815 KiB | 14024 KiB | 13759 KiB | 853 KiB |
| E_irreversible | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 110 KiB | 5 KiB | 793 KiB | 4206 KiB | 4921 KiB | 778 KiB |
| F_computational | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 1 KiB | 243 KiB | 5 KiB | 5482 KiB | 23907 KiB | 24796 KiB | 12421 KiB |
