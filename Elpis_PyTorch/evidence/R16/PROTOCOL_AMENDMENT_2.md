# R16 protocol amendment 2 (2026-12-26)

Written after the development results of `c_all` and `c_compute` (amendment 1) and before any confirmation run or
test-split evaluation. Gates and the selection rule are unchanged.

## What the corrective calibration showed (seed 1, development graphs)

- `c_all` against `native`: `join` 0.02 to 0.97, `sum` 0.16 to 0.70, `conflict` 0.64 to 1.00, `counted_c6` 0.05 to 0.52.
  Still failing: `live` 0.42, `register_lookup` 0.89 to 0.67, `erase` 0.68; `chase` 1.00 to 0.86-0.88.
- `live` is a supervision defect. After a remembered key, `!` is taught two ways: `live` reads the key back and
  queries its current value (48 labelled reads in a sample), `register_lookup` reads the value stored at write time
  (768). The observations are the same; only the hidden page edit differs. The memory writes are learned (gate
  recall 1.00); the read address follows the majority (0.34 right on `live`).
- `erase`: the erased marker is not a visible byte, so only the computed latent can produce it, and the compute
  loss added by amendment 1 did not cover it. Amendment 1 says "rows only the computation can answer"; the first
  implementation covered only program-computed rows. That was a defect of the implementation.
- Counting still fails mostly at the output router when the reads are right (with operations and operands
  supplied, `counted_c6` 0.14 for `native`).

## Changes

1. `register_lookup` follows the current-value protocol (key kept at position 1, read at `!`, queried). It is the
   same answer on its unchanged pages. This changes the training labels of every arm run from this commit on; arms
   run before keep the conflicting labels (recorded per arm by commit). Scoring of answers is unaffected.
2. The compute loss covers every row only the computation can answer.
3. New arm `c_all2`: `c_all` plus an isolation stage for the output router (`s3_output`: inputs captured with
   supplied operations and operands from every family that finishes; 3,000 updates x scale) and a sampling floor of
   0.25 instead of 0.1 (the chain families lost accuracy when sampled rarely).

`c_all2` is eligible under the unchanged rule. If it is selected, confirmation runs `c_all2`, the matched
`c2_joint` and `c2_depth4`.
