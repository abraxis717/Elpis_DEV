# SEND BACK (final receipt)

HEAD_COMMIT below is the commit holding the final evidence; this file is one commit on top of it.

```
===== SEND BACK =====

PROGRAMME=ELPIS_PYTORCH_TOWER_DEV
STATUS=PARTIAL

===== REPOSITORY =====
BRANCH=pytorch/claude-dev
BASE_COMMIT=742710fe02a3a03040fc244ae40f0ae6f576e4a4
HEAD_COMMIT=eaadfdf7fc58e7f18530efa302afe02a566f37c2
REMOTE_COMMIT=eaadfdf7fc58e7f18530efa302afe02a566f37c2
REMOTE_PARITY=true
WORKTREE_CLEAN=true
COMMITS_CREATED=21

===== PHASE STATUS =====
R0_INFRASTRUCTURE=PASS
R1_DEPENDENCY_CLOSURE=PASS
R2_TOWER_OWNERSHIP=PASS (CPU; CUDA placement BLOCKED)
R3_OODA_EXECUTION=PASS (W5C4D4 historical counts BLOCKED)
R4_GRADIENT_OWNERSHIP=PASS
R5_GEOMETRY_TEMPORAL=PASS (live Chronos serving BLOCKED)
R6_EXPERT_INTEGRATION=HOLD (mechanism gates pass; predeclared contribution gate unmet)
R7_CONTROLLED_TRAINING=PASS (some components unused; see NEGATIVE_RESULTS)
R8_PERFORMANCE=PASS (CPU only)
R9_CONSOLIDATION=PASS

===== IMPLEMENTATION =====
IMPLEMENTED=unified Tower (one parameter hierarchy) over conserved ERSA/APRA/Decode/HARP; dependency-driven sessions with exactly-once commitment and W5C4D4 successor checks; differentiable training path; Sophontic successor operators and TEMP/TBCC coupling; shared routed expert substrate; ablation trainer and synthetic assays; profiler; batched page encoding; opt-in batched admission
CANONICAL_ENTRY_POINT=Elpis_PyTorch/src/elpis_unified (UnifiedTower, TowerConfig, TowerSession)
MAJOR_CHANGED_FILES=src/elpis_unified/*, qualification/*, tools/*, examples/*, README.md, CONTINUATION.md (paths under Elpis_PyTorch/)
ADDED_FILES_COUNT=78
MODIFIED_FILES_COUNT=1 (pyproject.toml)
REMOVED_FILES_COUNT=0
BASELINE_CONSERVATION=PASS (q0 byte identity of predecessor files; files changed outside Elpis_PyTorch/: 0; main and pytorch-dev untouched)
DUPLICATE_PARAMETER_OWNERSHIP=none (inventory: 0 duplicate names, 0 shared-storage groups)

===== COMPONENT STATUS =====
HARP=PASS in sessions; retrieval learned with 4 keys, chance with 16
ERSA=PASS (gradients, chunked/stepwise parity)
APRA=PASS; sole path for retrieved evidence; refinement learned in 1/2 seeds
DECODE=PASS (tied readout, exactly-once)
OODA=PASS (no phase barrier; revisions; rejection accounting)
SOPHONTIC=PASS (conserved suites pass against the successor)
TBCC=PASS (causal geometric coupling on untrained weights; never gates bytes)
TEMP=PASS (native==shadow==torch differential on rebuilt oracle)
CHRONOS=BLOCKED (bounded publication slot passes with stand-in forecaster)
EXPERT_BANK=PASS mechanism (ownership, routing, neutrality, bounds)
MOE=HOLD (contribution below gate)
TRAINING=PASS harness (deterministic, bit-exact resume, accumulation, ablations)

===== QUALIFICATION =====
TESTS_EXECUTED=377
TESTS_PASSED=374
TESTS_FAILED=3
TESTS_SKIPPED=9 gates BLOCKED (never counted as passes)
PREDECESSOR_REGRESSION=9/9 UCB suites PASS; 6 BLOCKED on unpublished assets or sealed paths
SERIALIZATION=PASS (strict round trip, tensor digest, trainer resume)
GRADIENT_CONTINUITY=PASS (q4 35/35; recurrent gradient crosses chunks, detaches at windows)
RESIDENT_CONTEXT=PASS (one full admission per session; incremental pages only afterwards)
EXACTLY_ONCE_COMMITMENT=PASS (stale, repeated and foreign tickets rejected and counted)
TEMPORAL_NONBLOCKING=PASS (all bytes complete while forecaster stalled; submit p50 1.5 us)
GEOMETRIC_RETENTION=PASS (protected columns bit-exact over conditioned cycles)
EXPERT_CONTRIBUTION=FAIL (>=5% held-out gain in 1/4 cells; unmet: smallsum/seed40001 4.3%, delay4/seed40001 2.6%, delay4/seed7 4.3%)

===== RUNTIME =====
PYTHON_VERSION=3.11.18
TORCH_VERSION=2.8.0+cu128
DEVICE=cpu (4 threads; no GPU)
DTYPE=float32
ENVIRONMENT_SPEC=Elpis_PyTorch/environment/{README.md,requirements-lock.txt,setup_env.sh}

===== PARAMETERS =====
TOTAL_PARAMETERS=652972 default; 1257083 full; 1455483 full+experts
TRAINABLE_PARAMETERS=652972; 1257082; 1455482 (same order)
ACTIVE_PARAMETERS=429196 default, 662092 full+experts receive gradient from one direct byte (tensor granularity); experts 50304 per row per site
PERSISTENT_BUFFER_BYTES=0 (non-persistent 4740)
PARAMETER_INVENTORY_PATH=Elpis_PyTorch/evidence/R9/parameter_inventory_{default,full,full_experts}.json

===== TRAINING =====
STEPS_EXECUTED=15200 counted q7 optimizer steps (synthetic fixtures)
INITIAL_LOSS=held-out byte CE seed 40001: local 5.56, retrieval 5.58, retention 5.57, temporal 5.57, evidence 5.49
FINAL_LOSS=local 1.487, retrieval 0.004, retention 0.001, temporal 0.001, evidence 0.542
GRADIENT_STATUS=finite; every intended trainable tensor receives gradient; frozen tensors unchanged
ABLATION_RESULTS=integrated model, accuracy lost on removal (component->task): retrieval->retrieval 0.95, temporal->temporal 0.95, geometry_code->temporal 0.93, retention->retention 0.88, apra->retrieval 0.95; experts and refinement <0.02; mixed local/retrieval/retention/temporal/evidence integrated 1.00/0.99/0.94/1.00/0.06, without experts 0.98/0.94/1.00/1.00/0.06, neutral 0.83/0.07/1.00/0.13/0.06
CHECKPOINT_RESUME=PASS (bit-identical, including loss history)

===== PERFORMANCE =====
CONTEXT_ADMISSION_MS=122 (512 pages + 64-byte prefix); 26 opt-in batched
OBSERVE_P50_US=8712 (64 new bytes)
HARP_RETRIEVAL_P50_US=75
ERSA_P50_US=1098 (traced 363)
APRA_P50_US=63
DECODE_P50_US=79
TEMPORAL_UPDATE_P50_US=245 (off the byte path)
COMPLETE_BYTE_P50_US=2056 canonical; 1178 traced; 3875 with experts
COMPLETE_BYTE_P95_US=2451; 1436; 5553
COMPLETE_BYTE_P99_US=2606; 1675; 10725
PEAK_MEMORY_BYTES=1024966656 benchmark process; serving-only RSS 559624192

===== BLOCKERS =====
MISSING_DEPENDENCIES=OODA R4A/R4C weights, HARP prefix8 weights, SciFact corpus, Chronos3 model/config/source, Sophontic authority source, historical TEMP binding fixture (SHA256 pins in elpis_unified.assets)
FAILED_GATES=R6 q6_experts 37/40: expert contribution >=5% (smallsum/seed40001, delay4/seed40001, delay4/seed7)
UNEXECUTED_TESTS=any GPU execution or hardware qualification; historical checkpoint parity; W5C4D4 historical counts; live Chronos serving; 6 UCB suites
LIMITATIONS=synthetic fixtures and fresh weights only; shared VM latencies vary up to about 1.7x between runs; byte indices are CPU-only by contract; batched admission equals per-byte admission only to float32 rounding
NEGATIVE_RESULTS=1 ms complete-byte target not met (traced p50 1178 us); no demonstrated expert benefit (gate unmet; mixed-run comparison unresolved: one seed, and it reverses under float rounding); APRA unused on the local byte task; evidence refinement unlearned in 1/2 seeds, in mixed training and with 2 or 8 pages (null-slot collapse); 16-key retrieval at chance (HARP cosine selectivity); grouped expert dispatch and deferred accounting give no CPU speedup; predecessor L1/L2 expert negatives reproduced

===== EVIDENCE =====
QUALIFICATION_COMMANDS=python -B qualification/run_all.py ; python -B tools/benchmark.py (from Elpis_PyTorch/)
EVIDENCE_PATHS=Elpis_PyTorch/evidence/<phase>/ ; per-phase SEND_BACK.md
EVIDENCE_SHA256=summary.json 894fd231cfc6f532; R6/q6_experts.json b5777f3a90c65fed; R7/q7_training.json 6670d8513457af0b; R8/profile.json e77839cd88677578; R8/q8_performance.json 26f7affa88256c25; R9/parameter_inventory_full_experts.json 4eabcdc65e5e5ef1 (first 16 hex)
DEV_STATE_PATH=Elpis_PyTorch/DEV_STATE.json

===== DISPOSITION =====
LAST_COMPLETED_PHASE=R9
CURRENT_PHASE=delivery complete; R6 on HOLD
NEXT_IMPLEMENTATION_BOUNDARY=Elpis_PyTorch/CONTINUATION.md item 1: CUDA placement of the CPU-only byte indices, then run_all on the target GPU
REMAINING_WORK=hardware qualification; unpublished assets; expert contribution with a new predeclared assay; multi-page evidence read; HARP selectivity
PRODUCTION_QUALIFIED=false

===== END SEND BACK =====
```
