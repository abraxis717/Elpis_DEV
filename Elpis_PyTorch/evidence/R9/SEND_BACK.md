# R9 SEND BACK

- PHASE: R9 consolidated delivery
- STATUS: PASS (deliverables). Programme: PARTIAL, with R6 on HOLD
- SOURCE_CONSERVATION: PASS; no predecessor file modified; every change is inside Elpis_PyTorch/
- CHANGED_FILES: README.md, CONTINUATION.md, examples/{fresh_init, session_demo, checkpoint_demo}.py (new), tools/inventory.py, qualification/harness.py (the dirty flag now covers sources, not the run's own receipts), DEV_STATE.json, SEND_BACK.md, evidence/
- QUALIFICATION_GATES: full `qualification/run_all.py` on clean commit 171fdfd (1688 s): 374/377 checks, 9 blocked gates, one failing suite (q6_experts, expert contribution)
- PASS_COUNT / FAIL_COUNT: 374 / 3
- BLOCKERS: unpublished assets (see DEV_STATE.json); no GPU
- PARAMETER_COUNT: 652,972 default; 1,257,083 full; 1,455,483 full with experts
- TRAINABLE_PARAMETER_COUNT: 652,972; 1,257,082; 1,455,482
- LATENCY_METRICS: evidence/R8/ (CPU only)
- COMMIT_SHA: code 171fdfd; see DEV_STATE.json
- NEXT_PHASE: CONTINUATION.md item 1 (GPU placement and hardware qualification)
