# R16 protocol amendment 5: preserving the representation interfaces

Dated 2026-12-26. Written after the three-seed confirmation of `c_all2` and before
the arm below was run.

## What was seen

On the test split `c_all2` misses several capabilities it had earlier in training.
`works` is 91-97% on the dev battery after `s3_harp_apra` and 8% and 0% at the end for
seeds 40001 and 123. Two diagnoses on the saved stage checkpoints (dev split, no
training):

- **Oracle boundaries.** Oracle query keys restore `works`, `lives` and the held-out
  register chain to 1.00 for seed 40001. For seed 123, `works` is restored by oracle
  engagement instead.
- **Weight transplant between adjacent stage checkpoints.** Advancing only `observe`
  reproduces the loss (seed 40001, `s3_apra_decode`: 0.78 to 0.11; seed 123,
  `s4_compose`: 0.83 to 0.03). For seed 123, advancing only `orient` also does
  (0.83 to 0.16). These two interfaces produce what the query composer and the
  operation router read.

## Hypothesis

Later stages retrain the representation interfaces on other families and change what
the downstream interfaces learned to read. Fixing `orient` and `observe` once the pair
stages have trained them preserves those capabilities.

## Arm `c_preserve` (exploratory)

`c_all2` with `preserve` (`train.ROUND4`):

1. `s2_harp` also draws `negq` and `conflict`, so `observe` has seen negated and
   flagged records before it is fixed.
2. `orient` and `observe` are not updated in `s3_apra_decode`, `s4_compose`, `s5_auto`
   or `s6_joint`.

Steps, seeds, data and optimizer are unchanged.

## Evaluation

- **Not eligible for promotion.** Amendment 4 fixed the selection, and this arm was
  designed after test results had been seen.
- Seeds 40001, 7 and 123 at full scale.
- `c_preserve` and `c_all2` are both evaluated on the **sealed** split, which no arm
  has been evaluated on.
- Reported: paired per-entry differences.

## Success criterion

Preservation is supported only if, on the sealed split:

- the mean over `works`, `lives`, `owned`, `owner`, `register_chase` and
  `r14_register_chain` rises by at least 0.10, and
- no battery entry falls by more than 0.10 on average over the three seeds.

Otherwise it is reported as not supported.
