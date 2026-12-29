# Growing a model (R21)

| path | how | status |
|---|---|---|
| fresh larger model | plan a new target and train it | available |
| exact resume | `--resume` (same configuration) | checked: identical losses and weights |
| compatible warm start | `--warm-start CHECKPOINT` into any plan | available; report below |
| function-preserving expansion | — | not implemented |
| distillation | — | not implemented |

## Warm start

`scale.growth.warm_start` copies by tensor name: identical shapes are **reused**; tensors that only grew keep the
source in their leading block (**expanded**: router rows when experts are added); new tensors stay fresh (**new**);
shape conflicts stay fresh (**incompatible**); unmatched source tensors are reported **unused**. The run writes
`growth.json` with counts per category and, for every router present in both, how often it still picks the same expert
on random probes.

Adding experts at the same width keeps every existing expert's weights. It does **not** preserve the function: new
experts can win routing for inputs the old router sent elsewhere, which is what the routing report measures. Changing
the SI width changes most shapes, so growth across presets mostly reuses nothing from the interface; train the larger
model fresh or plan it with the same width (`overrides={'width': ...}`).
