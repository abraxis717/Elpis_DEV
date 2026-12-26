# R16 protocol amendment 4: confirmation (2026-12-26)

Written after calibration and before any confirmation run or test-split evaluation.

## Selection (rule of `PROTOCOL.md`, unchanged)

`c_all2` passes 8 of the 9 calibration floors (it misses `sum`, 0.75 against 0.80) and is selected. `c_all3` passes 7
(`sum` 0.77, missing support 0.92 against 0.95) with a higher macro mean (0.955 against 0.897) and it is the only arm
that counts (`counted_c6` 0.95, `walk_c4` 0.95). The rule ranks floors first.

## Runs (seeds 40001, 7, 123, scale 1.0, test graphs once)

- Selected: `c_all2` with `c2_joint` and `c2_depth4`, from commit `34f3e2c`, the code `c_all2` was calibrated with.
- Secondary, for information only: `c_all3`, from commit `658966e`. It cannot be promoted by these results. Gates
  are applied to it separately and reported as such.

The gates are unchanged and are applied to each arm per seed. Promotion requires the selected arm to pass every gate
on every seed; otherwise R13 compact stays selected.
