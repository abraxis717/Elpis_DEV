# R16 protocol amendment 3 (2026-12-26)

Written after the development results of `c_all2` (8 of 9 floors, `sum` 0.75 the miss) and before any confirmation
run or test-split evaluation. Gates and the selection rule are unchanged. This is the last calibration round.

## Causes found (seed 1, development graphs, `c_all2`)

- `accum_d3` 0.42 with every label supplied: its answer comes from the APRA hypothesis, but the compute isolation
  stage ran before APRA had been trained, so the head learned to ignore it (joint from scratch reaches 0.75).
- `r14_erase`: the computed answer is right (1.00 with the output choice supplied); the router copies a visible
  byte instead. The erased rows sat in the same loss class as ordinary copies.
- `counted_c6` 0.06, `walk_c4` 0.00: the router stops after 4.6 of 6 reads and reads 8.6 of 4. The count is a byte
  in the window and the reads a counter; nothing compares them.

## Changes

- The compute isolation stage runs after `s3_apra_decode` (`s3_compute`).
- The output loss is balanced by whether only the computed latent is right (all arms from this commit).
- `NativeConfig(counter=True)`: the decide and output routers also see, for each window byte, its similarity to a
  learned code of the number of reads made (about 3,100 parameters; off by default).

Arm `c_all3` = `c_all2` with these. If it is selected, confirmation runs `c_all3`, `c3_joint` and `c3_depth4`.
