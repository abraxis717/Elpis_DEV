# R16 protocol amendment 1 (2026-12-26)

Written after reading the development results of three calibration arms (`native`, `anchored`, `recursive`) and
before any confirmation run or test-split evaluation. `PROTOCOL.md` and `predeclared_gates.json` are unchanged.

## What the calibration showed (seed 1, development graphs)

1. **Computed answers.** `sum` 0.16, `join` 0.02, `accum_d3` 0.44 for the `native` checkpoint, unchanged when every
   operation, operand, engagement, status and output choice is supplied: the computed latent is wrong. Fitting
   only the compute parameters on inputs captured with supplied operands gives `sum` 0.99 and `join` 1.00 on
   held-out graphs (`three` memorises 1,536 examples: train 1.00, held-out 0.12). The interface can express the
   two-operand relations; its share of end-to-end credit and data was the limit.
2. **Memory protocol.** On `live` (the current value of a remembered key) the labelled second write, the key itself
   at position 1, fires on 23% of rows and the query-time read addresses the value cell. The held family is one
   update in 38 of the composition mix.
3. **Forgetting.** The pair stages `s3_ersa` and `s3_apra_decode` lower the `chase`, `multi` and `works` probes that
   `s3_harp_apra` had reached.
4. **Counting.** `counted_c6` stays at or below 0.09 after every stage.

## Corrective regime (`train.corrective_plan`; opt-in, the original plan is unchanged)

- A `compute` loss on the rows only the computation can answer, independent of the output router's choice.
- Isolation stages on each interface's own inputs: `s2_memory` (400 episodes' positions, 3,000 updates x scale) after
  `s2_route`; `s2_compute` (600 episodes' inputs captured with supplied operands, 4,000 updates x scale) after
  `s2_bind`. Nothing upstream changes during such a stage.
- Replay: every third update of the `s2_*` and `s3_*` stages draws from all families.
- Composition stages draw families in proportion to their recent loss (moving average; floor 0.1).

## Arms and rule

Calibration arms at seed 1, scale 0.5, on the same development battery: `c_all` (all corrections), `c_compute`,
`c_memory`, `c_sampling`. They are eligible for selection under the unchanged rule (floors passed, then worst
family, then macro mean; ties within 0.01 to the smaller, then fewer reads).

If a corrective arm is selected, confirmation (seeds 40001, 7, 123, scale 1.0, test graphs once) runs that arm, the
matched joint-from-scratch `c_joint` (as many end-to-end updates as the corrective plan has updates, with the
compute loss and sampling) and `c_depth4`. Otherwise confirmation is as declared in `PROTOCOL.md`.
