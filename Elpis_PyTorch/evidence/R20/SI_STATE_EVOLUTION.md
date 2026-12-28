# R20B: the recurrent state over internal events

Probes are linear classifiers on detached states of the screen suite (even rows train, odd rows test);
exchanges swap one representation between the two members of matched pairs (`tools/r20_state.py`).

## r19-40001

| probe | accuracy | majority | first event |
|---|---|---|---|
| objective | 0.952 | 0.155 | 0.995 |
| operand_identity | 0.081 | 0.049 | 0.340 |
| relation | 0.981 | 0.883 | 1.000 |
| current_operation | 1.000 | 0.496 | 1.000 |
| progress | 0.974 | 0.327 | 1.000 |
| next_operation | 0.932 | 0.306 | 0.896 |

| event | norm | variance | between-example cosine | cosine to first event | effective rank | first-operand probe |
|---|---|---|---|---|---|---|
| 1 | 5.081 | 3.159 | 0.879 | 1.0 | 1.08 | 0.5938 |
| 2 | 6.27 | 5.708 | 0.855 | 0.759 | 1.03 | 0.2969 |
| 4 | 6.067 | 11.593 | 0.704 | 0.632 | 1.01 | 0.4375 |
| 8 | 5.896 | 14.15 | 0.611 | 0.561 | 1.01 | 0.2203 |
| 16 | 7.08 | 0.046 | 0.999 | 0.529 | 2.87 | 0.2188 |

Operation-loss gradient norm reaching the state after each event (teacher forced): 1: 9e-06, 2: 0.000279, 4: 0.003057, 8: 5.2e-05, 16: 0.000148

| pair differs in | none | state | latch | observe_publication | decide_publication | orient_publication | slots | state_and_latch |
|---|---|---|---|---|---|---|---|---|
| second_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| transformation | 1.00 / 0.00 | 0.23 / 0.19 | 0.95 / 0.00 | 1.00 / 0.00 | 0.00 / 0.35 | 1.00 / 0.00 | 0.97 / 0.00 | 0.27 / 0.36 |
| first_operand | 1.00 / 0.00 | 0.99 / 0.00 | 0.99 / 0.00 | 0.72 / 0.06 | 0.99 / 0.00 | 1.00 / 0.00 | 0.99 / 0.00 | 0.98 / 0.00 |
| chain_start | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.22 / 0.05 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |

Exchange cells: fraction following their own behaviour / the partner's answer, over pairs whose behaviour differs.

## r19-7

| probe | accuracy | majority | first event |
|---|---|---|---|
| objective | 0.944 | 0.151 | 0.950 |
| operand_identity | 0.085 | 0.037 | 0.391 |
| relation | 0.981 | 0.862 | 1.000 |
| current_operation | 0.997 | 0.567 | 1.000 |
| progress | 0.982 | 0.301 | 1.000 |
| next_operation | 0.918 | 0.390 | 0.899 |

| event | norm | variance | between-example cosine | cosine to first event | effective rank | first-operand probe |
|---|---|---|---|---|---|---|
| 1 | 6.097 | 4.439 | 0.881 | 1.0 | 1.17 | 0.3438 |
| 2 | 6.035 | 14.224 | 0.61 | 0.683 | 1.22 | 0.2344 |
| 4 | 6.123 | 16.021 | 0.571 | 0.358 | 1.26 | 0.1587 |
| 8 | 6.213 | 16.094 | 0.578 | 0.412 | 1.02 | 0.1724 |
| 16 | 6.245 | 16.053 | 0.585 | 0.375 | 1.02 | 0.1552 |

Operation-loss gradient norm reaching the state after each event (teacher forced): 1: 5e-06, 2: 0.000246, 4: 0.001691, 8: 7.5e-05, 16: 6e-05

| pair differs in | none | state | latch | observe_publication | decide_publication | orient_publication | slots | state_and_latch |
|---|---|---|---|---|---|---|---|---|
| second_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| transformation | 1.00 / 0.00 | 0.18 / 0.08 | 1.00 / 0.00 | 1.00 / 0.00 | 0.50 / 0.30 | 1.00 / 0.00 | 0.77 / 0.02 | 0.19 / 0.08 |
| first_operand | 1.00 / 0.00 | 0.98 / 0.00 | 1.00 / 0.00 | 0.93 / 0.02 | 0.98 / 0.00 | 1.00 / 0.00 | 0.98 / 0.00 | 0.98 / 0.00 |
| chain_start | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.14 / 0.06 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |

Exchange cells: fraction following their own behaviour / the partner's answer, over pairs whose behaviour differs.

## r19-123

| probe | accuracy | majority | first event |
|---|---|---|---|
| objective | 0.987 | 0.145 | 1.000 |
| operand_identity | 0.098 | 0.059 | 0.425 |
| relation | 0.972 | 0.839 | 0.987 |
| current_operation | 0.983 | 0.523 | 1.000 |
| progress | 0.974 | 0.315 | 1.000 |
| next_operation | 0.917 | 0.346 | 0.904 |

| event | norm | variance | between-example cosine | cosine to first event | effective rank | first-operand probe |
|---|---|---|---|---|---|---|
| 1 | 5.765 | 8.486 | 0.746 | 1.0 | 1.07 | 0.5781 |
| 2 | 5.705 | 9.156 | 0.718 | 0.762 | 1.2 | 0.5312 |
| 4 | 6.026 | 10.008 | 0.725 | 0.191 | 1.04 | 0.2951 |
| 8 | 6.006 | 10.023 | 0.722 | 0.282 | 1.12 | 0.2833 |
| 16 | 6.009 | 6.316 | 0.824 | 0.276 | 1.31 | 0.2245 |

Operation-loss gradient norm reaching the state after each event (teacher forced): 1: 1.3e-05, 2: 0.000369, 4: 0.00282, 8: 0.000168, 16: 0.00011

| pair differs in | none | state | latch | observe_publication | decide_publication | orient_publication | slots | state_and_latch |
|---|---|---|---|---|---|---|---|---|
| second_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| transformation | 1.00 / 0.00 | 0.00 / 0.08 | 1.00 / 0.00 | 1.00 / 0.00 | 0.76 / 0.17 | 1.00 / 0.00 | 0.97 / 0.00 | 0.00 / 0.06 |
| first_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.99 / 0.00 | 0.97 / 0.00 | 1.00 / 0.00 | 0.98 / 0.00 | 1.00 / 0.00 |
| chain_start | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.17 / 0.01 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |

Exchange cells: fraction following their own behaviour / the partner's answer, over pairs whose behaviour differs.

## act_compute_s8-40001

| probe | accuracy | majority | first event |
|---|---|---|---|
| objective | 0.998 | 0.152 | 1.000 |
| operand_identity | 0.083 | 0.052 | 0.311 |
| relation | 1.000 | 0.853 | 1.000 |
| current_operation | 0.997 | 0.516 | 1.000 |
| progress | 0.965 | 0.301 | 1.000 |
| next_operation | 0.938 | 0.341 | 0.939 |

| event | norm | variance | between-example cosine | cosine to first event | effective rank | first-operand probe |
|---|---|---|---|---|---|---|
| 1 | 4.69 | 4.05 | 0.82 | 1.0 | 1.05 | 0.5781 |
| 2 | 5.401 | 4.508 | 0.846 | 0.751 | 1.03 | 0.4375 |
| 4 | 5.296 | 7.083 | 0.772 | 0.558 | 1.02 | 0.375 |
| 8 | 5.292 | 8.918 | 0.698 | 0.524 | 1.04 | 0.3125 |
| 16 | 6.211 | 0.026 | 0.999 | 0.565 | 2.86 | 0.3125 |

Operation-loss gradient norm reaching the state after each event (teacher forced): 1: 1e-06, 2: 2.7e-05, 4: 0.000108, 8: 9e-06, 16: 2.9e-05

| pair differs in | none | state | latch | observe_publication | decide_publication | orient_publication | slots | state_and_latch |
|---|---|---|---|---|---|---|---|---|
| second_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| transformation | 1.00 / 0.00 | 0.03 / 0.12 | 0.59 / 0.01 | 1.00 / 0.00 | 0.10 / 0.15 | 1.00 / 0.00 | 0.99 / 0.01 | 0.02 / 0.15 |
| first_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.99 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 |
| chain_start | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.22 / 0.09 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |

Exchange cells: fraction following their own behaviour / the partner's answer, over pairs whose behaviour differs.

## act_compute_s8-7

| probe | accuracy | majority | first event |
|---|---|---|---|
| objective | 0.995 | 0.151 | 1.000 |
| operand_identity | 0.096 | 0.036 | 0.386 |
| relation | 1.000 | 0.859 | 1.000 |
| current_operation | 1.000 | 0.583 | 1.000 |
| progress | 0.966 | 0.286 | 1.000 |
| next_operation | 0.921 | 0.407 | 0.915 |

| event | norm | variance | between-example cosine | cosine to first event | effective rank | first-operand probe |
|---|---|---|---|---|---|---|
| 1 | 4.58 | 2.852 | 0.865 | 1.0 | 1.12 | 0.375 |
| 2 | 4.703 | 3.698 | 0.837 | 0.8 | 1.12 | 0.4375 |
| 4 | 5.156 | 6.413 | 0.75 | 0.475 | 1.04 | 0.25 |
| 8 | 5.4 | 0.645 | 0.976 | 0.66 | 1.06 | 0.303 |
| 16 | 5.441 | 0.041 | 0.999 | 0.644 | 1.97 | 0.4375 |

Operation-loss gradient norm reaching the state after each event (teacher forced): 1: 0, 2: 8e-06, 4: 2.8e-05, 8: 1.2e-05, 16: 1.7e-05

| pair differs in | none | state | latch | observe_publication | decide_publication | orient_publication | slots | state_and_latch |
|---|---|---|---|---|---|---|---|---|
| second_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| transformation | 1.00 / 0.00 | 0.50 / 0.06 | 1.00 / 0.00 | 1.00 / 0.00 | 0.45 / 0.07 | 1.00 / 0.00 | 1.00 / 0.00 | 0.50 / 0.04 |
| first_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| chain_start | 1.00 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 | 0.11 / 0.13 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.99 / 0.00 |

Exchange cells: fraction following their own behaviour / the partner's answer, over pairs whose behaviour differs.

## act_compute_s8-123

| probe | accuracy | majority | first event |
|---|---|---|---|
| objective | 0.989 | 0.159 | 1.000 |
| operand_identity | 0.117 | 0.058 | 0.492 |
| relation | 0.999 | 0.837 | 1.000 |
| current_operation | 0.998 | 0.533 | 1.000 |
| progress | 0.972 | 0.318 | 1.000 |
| next_operation | 0.943 | 0.338 | 0.942 |

| event | norm | variance | between-example cosine | cosine to first event | effective rank | first-operand probe |
|---|---|---|---|---|---|---|
| 1 | 4.801 | 1.173 | 0.949 | 1.0 | 1.52 | 0.7656 |
| 2 | 4.969 | 2.672 | 0.892 | 0.763 | 1.21 | 0.5625 |
| 4 | 4.903 | 6.36 | 0.737 | 0.409 | 1.28 | 0.3594 |
| 8 | 4.916 | 8.215 | 0.661 | 0.365 | 1.08 | 0.375 |
| 16 | 4.832 | 6.366 | 0.739 | 0.437 | 1.14 | 0.2093 |

Operation-loss gradient norm reaching the state after each event (teacher forced): 1: 0, 2: 1e-05, 4: 4.9e-05, 8: 1.2e-05, 16: 2.4e-05

| pair differs in | none | state | latch | observe_publication | decide_publication | orient_publication | slots | state_and_latch |
|---|---|---|---|---|---|---|---|---|
| second_operand | 1.00 / 0.00 | 0.96 / 0.01 | 0.99 / 0.00 | 1.00 / 0.00 | 0.97 / 0.02 | 1.00 / 0.00 | 1.00 / 0.00 | 0.96 / 0.01 |
| transformation | 1.00 / 0.00 | 0.00 / 0.14 | 1.00 / 0.00 | 1.00 / 0.00 | 0.30 / 0.16 | 1.00 / 0.00 | 0.91 / 0.01 | 0.00 / 0.20 |
| first_operand | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.98 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 |
| chain_start | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.17 / 0.08 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |

Exchange cells: fraction following their own behaviour / the partner's answer, over pairs whose behaviour differs.
