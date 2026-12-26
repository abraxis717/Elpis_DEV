# R10 receipt

Figures are CPU-only measurements from `evidence/R10/`; `RESULTS.md` holds the
full tables. The receipt commit follows the implementation head named below.

```
===== SEND BACK =====
PROGRAMME=ELPIS_SWARM_RUNTIME_R10
STATUS=PARTIAL

===== REPOSITORY =====
BRANCH=pytorch/claude-dev
BASE_COMMIT=38aa74fc399a035d94e846ad63a8065db4c0f578
HEAD_COMMIT=dafc65dfc59438970c074a3c00f752adea3a30b7 (implementation and evidence; this receipt follows it)
REMOTE_COMMIT=dafc65dfc59438970c074a3c00f752adea3a30b7 (git ls-remote)
REMOTE_PARITY=yes
WORKTREE_CLEAN=yes
COMMITS_CREATED=24 before this receipt

===== PHASE STATUS =====
R10A_OWNERSHIP=PASS
R10B_BASELINE=PASS
R10C_SHARED_RUNTIME=PASS
R10D_COMPONENT_SHARING=PASS
R10E_OPERATION_BATCHING=PASS (multi-byte chunks and recurrence hops unbatched: not reliably exact)
R10F_SCHEDULING=PASS
R10G_CONTEXT_MEMORY=PASS (a diverged drone copies its whole context)
R10H_SINGLE_DRONE_LATENCY=PARTIAL (sub-millisecond not reliably met)
R10I_SWARM_THROUGHPUT=PASS
R10J_OUTPUT_CONSERVATION=PASS
R10K_MEMORY_MINIMIZATION=PASS
R10L_DEVICE_PLACEMENT=PARTIAL (contract and runner; CUDA blocked, no device)
R10M_QUALIFICATION=PASS except the prior q6 expert-contribution gates
R10N_CONSOLIDATION=PASS

===== COMPONENT SHARING =====
HARP=one instance: page encoding and query projection batched and concurrent; resident retrieval per drone (concurrent-safe)
ERSA=one instance, batched and concurrent, exact (T=1; chunks per drone)
APRA=one instance: decision and refinement batched; evidence recurrence per drone (concurrent-safe)
DECODE=one instance, batched and concurrent
SOPHONTIC=one instance, batched and concurrent
TBCC=one instance, batched conditioning; publication per drone channel
TEMP=one policy, per-drone state; concurrent-safe, not batched
FORECASTING_INTERFACE=one interface, publication per channel; stand-in forecaster only (Chronos blocked)
EXPERT_BANK=one bank, batched and concurrent; usage tallies are process totals
OODA=one session and carrier per drone over one tower; batched, one executor
INDEPENDENT_RUNTIME_REQUIRED=none (per-drone session state and carrier; no per-drone parameters)
SHARED_SERIAL_ONLY=none
SHARED_BATCHED=HARP encoding and projection, ERSA, APRA decision and refinement, Decode, Sophontic/TBCC, experts, OODA
SHARED_CONCURRENT=every component (exact), 3-12x slower per item than serial, so one executor serves OODA
SHARING_MATRIX_PATH=Elpis_PyTorch/evidence/R10/COMPONENT_SHARING_MATRIX.json

===== MEMORY =====
DEVICE=cpu (4 vCPU Xeon 2.3 GHz VM, 15 GB; no GPU)
DTYPE=float32
SHARED_PARAMETER_BYTES=2611888 (core; one copy for all drones)
DUPLICATED_PARAMETER_BYTES=0 (starting runtime: 2611888 per extra drone)
SHARED_RUNTIME_BYTES=153632 (byte-code table and shared context; 4 drones, identical 128 pages)
PRIVATE_STATE_BYTES_PER_DRONE=18496
PRIVATE_CONTEXT_BYTES_PER_DRONE=0 identical; 22528 distinct 128 pages; +164472 (bank and index) once an evidence drone has recurred
MARGINAL_IDLE_DRONE_BYTES=18496 tensor storage; 39048 RSS (256 vs 1); ~10200 Python heap of that
MARGINAL_ACTIVE_DRONE_BYTES=143392 peak RSS in full rounds (256 vs 1)
PEAK_TEMPORARY_BYTES=4523520 (64-drone round)
RSS_BASELINE_BYTES=1298255872 (starting runtime, 256 drones)
RSS_OPTIMIZED_BYTES=552488960 (256 drones)
CONTEXT_SHARING_SAVINGS=1024 pages: 198720 to 18496 private B per drone (-91%); with address banks 1509436 to 18504 (-99%)
MAX_QUALIFIED_DRONES=256 (end-to-end conservation and benchmarks; larger not measured)

===== SWARM SCALING =====
# N, RSS_BYTES, PEAK_BYTES, AGGREGATE_BPS,
# PER_DRONE_P50_US, PER_DRONE_P99_US
N1=1, 542531584, 542457856, 1353, 707, 1284
N2=2, 542752768, 543166464, 1587, 1188, 2775
N4=4, 542674944, 543268864, 3160, 1196, 2080
N8=8, 542826496, 544284672, 4099, 1900, 2803
N16=16, 543117312, 545660928, 7071, 2170, 2532
N32=32, 543551488, 547835904, 7014, 4463, 5994
N64=64, 544768000, 552271872, 8043, 7580, 9027
N128=128, 547237888, 561135616, 9453, 12847, 34259
N256=256, 552488960, 579022848, 10336, 23564, 26798

===== LATENCY =====
BASELINE_BYTE_P50_US=1735 (starting canonical path, 1 thread; 2293 at 4; starting commit, one drone: 2431)
OPTIMIZED_BYTE_P50_US=1004 (exact, 1 thread; 1264 at 4; 707 in the scaling run)
OPTIMIZED_BYTE_P95_US=1254
OPTIMIZED_BYTE_P99_US=1336
OPTIMIZED_BYTE_MAX_US=1436
OBSERVE_PUBLICATION_US=5120 (64 bytes)
ERSA_P50_US=492 (exact ERSA step kernel)
APRA_P50_US=184 (APRA decision and Decode kernel)
EXPERT_OVERHEAD_US=1531 per byte, of which usage accounting 727
SCHEDULER_OVERHEAD_US=73 per byte at 1 drone, 24 at 256 (batch formation 2-5 per batch)
BATCH_WAIT_P50_US=107 (open loop, 50% load); ~900 (closed loop, 256 drones)
BATCH_WAIT_P99_US=2646 (open loop, 50% load); 1100 (closed loop, 256 drones)

===== OUTPUT CONSERVATION =====
REFERENCE_COMMIT=38aa74fc399a035d94e846ad63a8065db4c0f578 (starting_parity) and the current TowerSession
EXACT_DISCRETE_PARITY=yes (bytes, routes, evidence paths, revisions, rejections, protected columns)
LOGIT_MAX_ABS_ERROR=0.0 (exact mode; non-exact modes about 5e-7, gated at 1e-4)
TOP1_AGREEMENT=1.0 (11249 compared actions)
DISTRIBUTION_DIVERGENCE=0.0 (max KL)
RECURRENT_STATE_ERROR=0.0
LONG_HORIZON_STEPS=1500 per drone (4 drones)
AUTOREGRESSIVE_AGREEMENT=1.0 (autoregressive and teacher-forced)
BATCH_PERMUTATION_PARITY=exact
BATCH_COMPOSITION_PARITY=exact (drones added, retired and reordered; queued mixed scripts; 4 client threads)
EXISTING_UTILITY_REGRESSION=none (local, retention, evidence assays equal the reference; q7 results unchanged)
QUALITY_LIMITATIONS=fresh or reduced-scale synthetic weights only; conservation, not quality, is qualified

===== QUALIFICATION =====
TESTS_EXECUTED=475
TESTS_PASSED=472
TESTS_FAILED=3 (the q6 contribution gates, unchanged from the start)
TESTS_BLOCKED=14 gates
PARAMETER_SHARING=PASS
SESSION_INDEPENDENCE=PASS
CONTEXT_CONSERVATION=PASS
EXACTLY_ONCE_COMMITMENT=PASS
TEMPORAL_NONBLOCKING=PASS
RESOURCE_RECLAMATION=PASS (weak-reference reclamation over 60 create/retire cycles; 1600-drone churn 522 to 524 MiB)
CUDA_READINESS=device contract and q10_device runner; unverified
GPU_EXECUTION=BLOCKED (no CUDA device)

===== BLOCKERS =====
FAILED_GATES=q6_experts: held-out expert contribution below 5% (smallsum/40001, delay4/40001, delay4/7)
UNEXECUTED_TESTS=CUDA gates; predecessor and historical gates needing unpublished assets
NEGATIVE_RESULTS=batched chunk ingestion and cross-drone evidence encoding not reliably exact; vmap inexact and no faster than explicit batching; concurrency 3-12x slower; compiled kernels inexact (10-20% faster byte in the runtime, 13 s compile); immediate dispatch collapses under load; 3 ms bounded delay halves capacity; per-batch thread switching tried, not adopted (no consistent gain); temporal update not batchable exactly
LIMITATIONS=predecessor seal() leaves 0/48 pages readable (runs automatically at 4096 pending pages); open-loop p99 80-183 ms without freeze_heap (7-21 ms with); VM latency varies up to 2x; exactness verified on this host at 4 threads; experts force eager decisions and serial observes

===== EVIDENCE =====
CANONICAL_ENTRY_POINT=elpis_unified.swarm.SwarmRuntime (Elpis_PyTorch/SWARM.md)
QUALIFICATION_COMMANDS=python -B qualification/run_all.py; python -B tools/starting_parity.py --start <38aa74f worktree>/Elpis_PyTorch
BENCHMARK_COMMANDS=python -B tools/swarm_benchmark.py; tools/kernel_study.py; tools/scheduler_profile.py; tools/runtime_ownership.py --runtime swarm; tools/component_sharing.py; tools/swarm_report.py
EVIDENCE_PATHS=Elpis_PyTorch/evidence/R10/{RESULTS.md, swarm_benchmark.json, baseline.json, baseline_rehost.json, q10_swarm.json, q10_device.json, starting_parity.json, COMPONENT_SHARING_MATRIX.json, RUNTIME_OWNERSHIP.json, kernel_study.json, scheduler_profile.json, seal_defect.json}; Elpis_PyTorch/evidence/summary.json
EVIDENCE_SHA256=
  evidence/R10/RESULTS.md=e286c8a2facf78d77a01834e93ba64a5c6408a5c12a61d396cb37539984bfd6e
  evidence/R10/swarm_benchmark.json=3f4f989e5631f3837732fc850ffc2b138c0ed51d66e7771cbf8e6618f0650928
  evidence/R10/baseline.json=837d84a83b9cc844e01f618ed1f4aea6b795bde5746f16f3b8d2d3bb9c2f0de0
  evidence/R10/baseline_rehost.json=7173fdc80e234578b180aa71d2b0bce220c935af6c1911b3a5620fe46877b18b
  evidence/R10/q10_swarm.json=78d9e775c5ac25074a895af2f7f1bb7cb49c4640868024c9830c2e1a2147d024
  evidence/R10/q10_device.json=d9d69ad06a040bae7fac3539a3c8f36ae950705afdb4bb1c0f07fd356eb1c66a
  evidence/R10/starting_parity.json=0d20d410cb06ed5f182b04708d3f2a5b1b6e7a6c8d02a72c0686bab84a63eaaa
  evidence/R10/COMPONENT_SHARING_MATRIX.json=12509b0d4e4c8cd9c18d877e4bfd87308ae7d9fe77a6545c02a8f9a7bd548086
  evidence/R10/RUNTIME_OWNERSHIP.json=93052b8d6c4c64650326472d1700d40c0aeede22b52bba3fcc4911a49789ce57
  evidence/R10/kernel_study.json=203f818af8e510fe7ed21bf8e3bccb64cfad91c36249d42a0d3a022b30a60b2a
  evidence/R10/scheduler_profile.json=1c27b9ea1c589f26a576c78c1b7c6bef407ca01870bbd3a717f18cd5cc9e4f8c
  evidence/R10/seal_defect.json=f62039a0c9f244f56f3fd3ef60002fb33d88bd0520f78e0ec9bc188215301244
  evidence/summary.json=f68d219a3e2e52d2ecda73b8757e336715fb6622fdf9f7e0185ac33bfd3d61e8
DEV_STATE_PATH=Elpis_PyTorch/DEV_STATE.json

===== DISPOSITION =====
LAST_COMPLETED_PHASE=R10N
CURRENT_PHASE=none (delivered)
NEXT_IMPLEMENTATION_BOUNDARY=CUDA qualification on the RTX PRO 4000 Blackwell (q10_device)
REMAINING_WORK=GPU execution; exact sub-millisecond byte; segmented context storage for diverged drones; successor fix for seal(); R6 expert contribution (held)
PRODUCTION_QUALIFIED=false

===== END SEND BACK =====
```
