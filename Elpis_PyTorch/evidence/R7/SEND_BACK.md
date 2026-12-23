# R7 SEND BACK

- PHASE: R7 controlled training and component utilization
- STATUS: PASS (harness and assay gates). Component use is partial: see NEGATIVE_RESULTS. CPU, deterministic synthetic fixtures: optimization evidence only, not generalization
- SOURCE_CONSERVATION: PASS; no predecessor file modified
- CHANGED_FILES: src/elpis_unified/{training.py, assays.py (new)}, tools/train.py (new), qualification/suites/q7_training.py (new)
- QUALIFICATION_GATES: `q7_training.json` 43/43, 0 blocked, 1324 s
- PASS_COUNT / FAIL_COUNT: 43 / 0
- EVIDENCE_NOTE: the record says git dirty=true. R8 files and a retrieval batching edit in tower.py were written while the suite ran; it had already imported the 505bf56 code and starts no subprocesses. The final full run re-records it on a clean commit
- HARNESS: same-seed runs identical; resume bit-identical including loss history; two micro-batch accumulation equals one batch; runner writes config, metrics and checkpoint
- TRAINING: AdamW, TBPTT 16, rows 8, 400 steps per task and seed (40001, 7), mixed runs 2000 steps (seed 40001); RSS growth <= 0.4 MB, peak RSS 770 MB
- UTILIZATION (held-out accuracy: trained with / component removed after training / trained without it):

| task (component) | seed 40001 | seed 7 | verdict |
|---|---|---|---|
| local (APRA) | 0.245 / 0.221 / 1.000 | 1.000 / 0.997 / 1.000 | unused, unused |
| retrieval (HARP) | 1.000 / 0.066 / 0.051 | 0.996 / 0.089 / 0.039 | used, used |
| retention (state) | 1.000 / 0.031 / 0.031 | 1.000 / 0.031 / 0.156 | used, used |
| temporal (coupling) | 1.000 / 0.486 / 0.497 | 1.000 / 0.523 / 0.505 | used, used |
| evidence (refinement) | 0.844 / 0.062 / 0.094 | 0.031 / 0.000 / 0.094 | used, unused |

- MIXED (accuracy: local / retrieval / retention / temporal / evidence):
  - integrated, experts on all six sites (1,288,123 parameters, 303 s): 0.999 / 0.968 / 1.000 / 1.000 / 0.062
  - without experts (1,089,723 parameters, 147 s): 0.995 / 0.984 / 1.000 / 0.997 / 0.062
  - neutral, trained without retrieval, temporal and refinement (73 s): 0.834 / 0.070 / 1.000 / 0.132 / 0.062
- INTEGRATED_ABLATIONS (accuracy lost when removed): retrieval -> retrieval 0.924; temporal -> temporal 0.949; geometry code -> temporal 0.933; retention -> retention 0.953; APRA -> retrieval 0.911; experts -> retrieval 0.049; refinement -> none (evidence is at chance)
- READING: retrieved evidence enters the byte logits only through APRA's inputs, so removing APRA costs retrieval and nothing else; the local byte task does not need APRA
- EXPERT_USE (integrated): all 8 experts used at every site; normalized load entropy 0.73-0.87; contribution RMS ratio 0.04-0.125, capped on every row at observe and geometry
- NEGATIVE_RESULTS:
  - experts give no measurable benefit over training without them in the mixed run, at about twice the training time
  - APRA is unused on the local byte task in both seeds; at seed 40001 the model containing it learned that task far more slowly (0.245 against 1.000)
  - evidence refinement learned in 1 of 2 single-task seeds and not at all in the mixed runs (chance, with path recall 1.0 on one page)
  - harder variants stay at chance: retrieval with 16 keys 0.083; evidence with 2 pages 0.062 and with 8 pages 0.031
- COMMIT_SHA: implementation 505bf56; see DEV_STATE.json
- NEXT_PHASE: R8 profiling and execution specialization
