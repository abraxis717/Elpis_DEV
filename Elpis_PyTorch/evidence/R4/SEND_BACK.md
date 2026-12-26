# R4 SEND BACK

- PHASE: R4 differentiable execution and gradient ownership
- STATUS: PASS (CPU, synthetic data: structural and optimization qualification)
- SOURCE_CONSERVATION: PASS; no predecessor file modified
- CHANGED_FILES: src/elpis_unified/{training.py (new), tower.py}, qualification/suites/q4_gradients.py
- QUALIFICATION_GATES: `q4_gradients.json` 35/35; full run 176/176, 8 blocked
- GRADIENTS: every trainable tensor finite and non-zero on default and full configurations; frozen tensors receive none
- PARAMETER_COUNT / TRAINABLE: default 652,972 / 487,724; full 1,257,083 / 1,090,804 (frozen list with reasons in `q4_gradients.json`)
- FROZEN_POLICY: core.correction (unless joint), writer, qatt (lineage); evidence head local_bias and select_scale, special rows (unreachable); support/stop heads (no supervision)
- CONTINUITY: late-position loss reaches first-chunk inputs; no gradient crosses truncation boundaries; windowing leaves numerical state unchanged
- DISCRETE_CONTRACT: training forward takes the hard inference path; straight-through gradient reaches the page proposal bank
- RESUME: bit-exact after save/load; altered checkpoint rejected
- FINDING: CPU `__getitem__`/`index_put` accumulation is order dependent (1e-7 run-to-run drift in the full configuration); the trainer scopes `torch.use_deterministic_algorithms(True)`
- MEMORY: live tensor count constant over 30 steps; RSS growth < 2 MiB
- LIMITATIONS: CUDA unverified; HARP trains through the soft 16-page readout while resident sessions use exact-cue hard lookup (different lineage operators)
- LATENCY_METRICS: NOT_MEASURED (R8)
- COMMIT_SHA: see DEV_STATE.json
- NEXT_PHASE: R5 Sophontic geometry and temporal coupling
