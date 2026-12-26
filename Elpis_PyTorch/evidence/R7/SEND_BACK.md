# R7 SEND BACK

- PHASE: R7 controlled training and component utilization
- STATUS: PASS (harness and assay gates). Component use is partial: see NEGATIVE_RESULTS. CPU, deterministic synthetic fixtures: optimization evidence only, not generalization
- SOURCE_CONSERVATION: PASS; no predecessor file modified
- CHANGED_FILES: src/elpis_unified/{training.py, assays.py (new)}, tools/train.py (new), qualification/suites/q7_training.py (new)
- QUALIFICATION_GATES: `q7_training.json` 43/43, 0 blocked, clean run at 171fdfd (dirty=false)
- PASS_COUNT / FAIL_COUNT: 43 / 0
- HARNESS: same-seed runs identical; resume bit-identical including loss history; two micro-batch accumulation equals one batch; runner writes config, metrics and checkpoint
- TRAINING: AdamW, TBPTT 16, rows 8, 400 steps per task and seed (40001, 7), mixed runs 2000 steps (seed 40001); RSS growth <= 0.2 MB, peak RSS 779 MB
- UTILIZATION (held-out accuracy: trained with / component removed after training / trained without it):

| task (component) | seed 40001 | seed 7 | verdict |
|---|---|---|---|
| local (APRA) | 0.245 / 0.221 / 1.000 | 1.000 / 0.997 / 1.000 | unused, unused |
| retrieval (HARP) | 1.000 / 0.064 / 0.051 | 1.000 / 0.043 / 0.039 | used, used |
| retention (state) | 1.000 / 0.031 / 0.031 | 1.000 / 0.031 / 0.156 | used, used |
| temporal (coupling) | 1.000 / 0.486 / 0.497 | 1.000 / 0.523 / 0.505 | used, used |
| evidence (refinement) | 0.844 / 0.062 / 0.094 | 0.031 / 0.000 / 0.094 | used, unused |

- MIXED (accuracy: local / retrieval / retention / temporal / evidence):
  - integrated, experts on all six sites (1,288,123 parameters, 262 s): 0.999 / 0.992 / 0.938 / 1.000 / 0.062
  - without experts (1,089,723 parameters, 132 s): 0.979 / 0.937 / 1.000 / 0.999 / 0.062
  - neutral, trained without retrieval, temporal and refinement (80 s): 0.834 / 0.070 / 1.000 / 0.132 / 0.062
- INTEGRATED_ABLATIONS (accuracy lost when removed): retrieval -> retrieval 0.947; temporal -> temporal 0.949; geometry code -> temporal 0.933; retention -> retention 0.875; APRA -> retrieval 0.951; experts and refinement -> nothing above 0.02
- READING: retrieved evidence enters the byte logits only through APRA's inputs, so removing APRA costs retrieval and nothing else; the local byte task does not need APRA
- EXPERT_USE (integrated): all 8 experts used at every site; normalized load entropy 0.75-0.80; contribution RMS ratio 0.05-0.125, capped on every row at observe and geometry
- EXPERT_COMPARISON_IS_NOT_RESOLVED: one seed. An earlier run at 505bf56 (per-row page encoding, evidence at fa8642f) differs only by float32 rounding in the retrieval path, and it ordered the two mixed models the other way on retrieval (0.968 with experts, 0.984 without) with equal retention. Verdicts above did not change between the runs
- NEGATIVE_RESULTS:
  - no consistent expert benefit in the mixed runs, at about twice the training time; removing the experts from the integrated model after training costs nothing
  - APRA is unused on the local byte task in both seeds; at seed 40001 the model containing it learned that task far more slowly (0.245 against 1.000)
  - evidence refinement learned in 1 of 2 single-task seeds and not at all in the mixed runs (chance, with path recall 1.0 on one page)
  - harder variants stay at chance: retrieval with 16 keys 0.075; evidence with 2 pages 0.062 and with 8 pages 0.031
- COMMIT_SHA: implementation 505bf56; evidence re-recorded at 171fdfd (includes R8 batched page encoding); see DEV_STATE.json
- NEXT_PHASE: R8 profiling and execution specialization
