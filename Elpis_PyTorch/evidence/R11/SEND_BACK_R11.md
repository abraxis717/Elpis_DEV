# R11 receipt

Figures are CPU-only measurements from `evidence/R11/`; `RESULTS.md` holds the
full tables. The receipt commit follows the implementation head named below.

```
===== SEND BACK =====
PROGRAMME=ELPIS_SWARM_RUNTIME_R11
STATUS=PARTIAL

===== REPOSITORY =====
BRANCH=pytorch/claude-dev
BASE_COMMIT=66e0c0494eff996288e8efd54ef2c8f36092d9c1
HEAD_COMMIT=7a62e9f37994d5e4cf9664b2edf10ab09b9b4350 (implementation and evidence; this receipt follows it)
REMOTE_COMMIT=7a62e9f37994d5e4cf9664b2edf10ab09b9b4350 (git ls-remote)
REMOTE_PARITY=yes
WORKTREE_CLEAN=yes
COMMITS_CREATED=26 before this receipt

===== PHASE STATUS =====
R11A_SEAL_CORRECTION=PASS
R11B_SEGMENTED_CONTEXT=PARTIAL (64 B and 1 KiB appends save >=96.8% at 1,024 and 8,192 pages; 4-16 KiB appends on short prefixes save less than 95%)
R11C_PERSISTENT_ADDRESSING=PASS (exact; split bank product costs more at 32,768 pages)
R11D_APRA_RECURRENCE=PARTIAL (1.72x at 128 pages, 1 thread; 2x target unmet; 0.90x at 32,768 pages)
R11E_ERSA_SPECIALIZATION=PARTIAL (core targets met in the recorded run, as by R10; no faster bit-exact kernel found; full direct above 1 ms)
R11F_EXPERT_RUNTIME=PARTIAL (synchronous accounting -94%, met; expert overhead -44%, 50% target unmet)
R11G_ALLOCATION_TAIL_LATENCY=PASS
R11H_ADAPTIVE_SCHEDULER=PARTIAL (head-of-line blocking removed; open-loop p99 <5 ms not reliably met)
R11I_DIVERGENT_SWARM=PASS
R11J_OUTPUT_CONSERVATION=PASS
R11K_ACCELERATOR_READINESS=PARTIAL (CPU contract and entry points; CUDA blocked, no device)
R11L_CONSOLIDATION=PASS except the prior q6 expert-contribution gates

===== CONTEXT INTEGRITY =====
ORIGINAL_SEAL_DEFECT_REPRODUCED=yes (48 pages after seal(): 0 correct, 37 wrong page, 11 absent)
CORRECTED_RETRIEVAL=48/48
WRONG_PAGE_COUNT=0
UNEXPECTED_ABSENT_COUNT=0
AUTOMATIC_SEAL_QUALIFICATION=PASS at the 4,096 pending-page threshold (4264/4264; predecessor 104/4264)
REPEATED_SEAL_QUALIFICATION=PASS (10 seal cycles)
EVICTION_PARITY=PASS (110/110 after seal and eviction)
LOGICAL_ADDRESS_PARITY=PASS (pages in logical order; directory a permutation with matching cues)
AUTHORIZED_REFERENCE_DIVERGENCES=reads after seal() only (123 differences from R10 in the seal runs, all after a seal and equal to the corrected reference)

===== PERSISTENT MEMORY =====
SHARED_PARAMETER_BYTES=2611888 (core tower; full tower 5028332)
DUPLICATED_PARAMETER_BYTES=0
PRIVATE_STATE_BYTES_PER_DRONE=18496
MARGINAL_IDLE_RSS_BYTES=25716 (R10 on this host 26150)
MARGINAL_ACTIVE_PEAK_BYTES=123860 (R10 on this host 124791)
SHARED_PREFIX_BYTES=5242880 (pages and keys, 32,768 pages, 16 drones)
SHARED_ADDRESS_BANK_BYTES=33554432 (same cell)
SHARED_INDEX_BYTES=8912744 (cue directories 524288, lexical postings 8388456)
PRIVATE_METADATA_BYTES=3560 at 128 pages to 9658 at 325,632 pages (Python objects per drone)
FULL_PREFIX_COPY_COUNT=0 (64-byte increment identical at every prefix length)
FULL_BANK_MATERIALIZATION_COUNT=0
RESOURCE_RECLAMATION=PASS (pools empty after retirement; 10,000 lifecycle operations per variant; retired drones freed by reference counting)

===== DIVERGENCE SCALING =====
# PAGES, APPENDED_BYTES, R10_PRIVATE_BYTES (contiguous storage),
# R11_PRIVATE_BYTES, R11_INCREMENTAL_BYTES
P128_APPEND64=128,64,194192,21408,2904
P1024_APPEND64=1024,64,1387664,21408,2904
P8192_APPEND64=8192,64,10935440,21408,2904
P32768_APPEND64=32768,64,43670672,21408,2904
P1024_APPEND1024=1024,1024,1470160,64848,46344
P8192_APPEND1024=8192,1024,11017936,64848,46344
P32768_APPEND1024=32768,1024,43753168,64848,46344
P8192_APPEND16384=8192,16384,12333134,759886,741382

PREFIX_LENGTH_DEPENDENCE=none (fitted slope 0.0 B per prefix page, 128 to 325,632 pages)
INCREMENTAL_BYTES_PER_APPENDED_BYTE=45.25 (bank rows, keys, cues and postings of the appended pages)
MAX_QUALIFIED_CONTEXT_BYTES=10420224 (325,632 pages; mechanical integrity, not learned quality)
MAX_QUALIFIED_RESIDENT_DRONES=1024
MAX_QUALIFIED_ACTIVE_DRONES=1024

===== LATENCY =====
DEVICE=CPU (Intel Xeon 2.30 GHz virtual machine, 4 vCPU)
DTYPE=float32
CPU_THREADS=1 (single drone); 4 (swarm)
REFERENCE_CORE_P50_US=734 (R10, same run)
CORE_P50_US=709
CORE_P95_US=777
CORE_P99_US=826
CORE_MAX_US=1056
FULL_DIRECT_P50_US=1218
FULL_DIRECT_P99_US=1434
EVIDENCE_REFINED_P50_US=1191
EVIDENCE_RECURRENT_P50_US=8378 (R10 15030)
EVIDENCE_RECURRENT_P99_US=9057
ERSA_P50_US=222 (traced graph alone)
APRA_DECISION_P50_US=109 (decision and Decode, one row)
EXPERT_OVERHEAD_US=801 per byte (R10 1426)
EXPERT_ACCOUNTING_US=42 synchronous (R10 680)
OBSERVE_PUBLICATION_US=8817 for 64 bytes (evidence tower, 8,192 pages, unloaded)
SCHEDULER_OVERHEAD_US=8.3 per byte (selection and bookkeeping; R10 10.1)

===== SWARM SCALING =====
# RESIDENT, ACTIVE, RSS_BYTES, PEAK_BYTES,
# AGGREGATE_BPS, P50_US, P99_US
# (closed-loop rounds of all active drones; latency is per round)
N1=1,1,540233728,539602944,1163,832,1111
N16=16,16,547004416,546406400,6649,2095,3262
N64=64,64,549093376,553525248,8597,7023,8669
N128=128,128,552226816,562257920,9415,12827,14469
N256=256,256,558993408,579571712,9643,24996,26793
N512=512,512,581599232,592654336,10175,46171,51490
N1024=1024,1024,596434944,612757504,9904,80211,111460

===== HETEROGENEOUS EXECUTION =====
DIRECT_P50_US=6530 (16 direct drones open loop beside 8 continuous recurrences)
DIRECT_P99_US=19648
REFINED_P50_US=5860 (8 continuous refined drones beside direct)
REFINED_P99_US=6888
RECURRENT_P50_US=247996 (8 continuous recurrences)
RECURRENT_P99_US=262357
OPEN_LOOP_50_PERCENT_P99_US=4371 (6368 with settle; single runs 4299-7706)
OPEN_LOOP_80_PERCENT_P99_US=7960 (53719 with settle; noisy)
BACKPRESSURE_REFUSALS=34321 of 87103 offered at 1.5x (queue limit 2, 128 pending; p99 21 ms)
FAIRNESS=Jain 0.9998 homogeneous; 0.998 direct drones beside recurrences
HEAD_OF_LINE_BLOCKING=direct p99 beside recurrences 19.6 ms (R10 923 ms); recurrences finish in arrival order, 20% fewer per second

===== OUTPUT CONSERVATION =====
REFERENCE_COMMIT=66e0c0494eff996288e8efd54ef2c8f36092d9c1 (R10); corrected contiguous storage for seal and segmented comparisons
EXACT_DISCRETE_PARITY=yes
LOGIT_MAX_ABS_ERROR=0.0
RECURRENT_STATE_ERROR=0.0
TOP1_AGREEMENT=1.0 (27,244 compared actions)
AUTOREGRESSIVE_AGREEMENT=1.0 (autoregressive and teacher-forced)
LONG_HORIZON_STEPS=4096 per drone (4 drones, direct); 1500 per drone (3 drones, mixed)
BATCH_PERMUTATION_PARITY=exact
BATCH_COMPOSITION_PARITY=exact
CONTEXT_RETRIEVAL_PARITY=exact (segmented against contiguous; 160 differential trials, 10,121 checks)
EXISTING_UTILITY_REGRESSION=none (q6 metrics identical; q7 losses and utilization identical, only run time and memory differ)
QUALITY_LIMITATIONS=fresh synthetic weights only; conservation is qualified, not quality

===== QUALIFICATION =====
TESTS_EXECUTED=565
TESTS_PASSED=562
TESTS_FAILED=3 (the q6 contribution gates, unchanged from the start)
TESTS_BLOCKED=21 gates
SOURCE_CONSERVATION=PASS
PARAMETER_SHARING=PASS
SESSION_INDEPENDENCE=PASS
EXACTLY_ONCE_COMMITMENT=PASS
TEMPORAL_NONBLOCKING=PASS
RESOURCE_RECLAMATION=PASS
LIFECYCLE_OPERATIONS_TESTED=10000 per variant (R10, R11, R11 with settle)
CUDA_READINESS=device contract and entry points (q11_device, device_entry); unverified
GPU_EXECUTION=BLOCKED (no CUDA device)

===== BLOCKERS =====
FAILED_GATES=q6_experts: held-out expert contribution below 5% (smallsum/40001, delay4/40001, delay4/7), unchanged
UNMET_PERFORMANCE_TARGETS=recurrence 2x R10 (1.72x, or 1.79x in the latency study; <5 ms stretch: 8.4 ms); expert overhead -50% (-44%); full direct <1 ms (1.22 ms); open-loop p99 <5 ms at 50% (4.4 ms median, not reliable); 95% divergence saving for 4-16 KiB appends on short prefixes (73-89% at 1,024 pages, 94% at 8,192)
UNEXECUTED_TESTS=CUDA gates and entry points; predecessor and historical gates needing unpublished assets
NEGATIVE_RESULTS=cross-drone encoder batching not bit-exact; no faster bit-exact ERSA kernel; recurrence about 10% slower than R10 at 32,768 pages (1 thread); recurrence throughput -20% under continuous direct load; a tight latency budget raised p99 near capacity; settle() erratic at 80% load in this run
LIMITATIONS=virtual machine with two speed states (latency varies up to about 2x); exactness verified on this host (calibration depends on thread count; encoding cache only at 1-2 threads); equal-key ties depend on admission history (inherited); per-drone Python metadata grows with block count

===== EVIDENCE =====
CANONICAL_ENTRY_POINT=elpis_unified.swarm.SwarmRuntime (Elpis_PyTorch/SWARM.md, CONTEXT_STORAGE.md)
QUALIFICATION_COMMANDS=python -B qualification/run_all.py
BENCHMARK_COMMANDS=python -B tools/{segmented_study, seal_correction, segmented_differential, geometry_study, recurrence_study, ersa_study --repeats 7, expert_study, scheduler_study, allocation_study, divergent_scaling, conservation_study, device_entry, runtime_ownership --runtime swarm, component_sharing}.py; tools/r11_report.py
EVIDENCE_PATHS=Elpis_PyTorch/evidence/R11/ (RESULTS.md and JSON), evidence/summary.json, evidence/R0..R11 receipts
EVIDENCE_SHA256=
  evidence/R11/RESULTS.md=14c966883aaf35a68062674eb806baf6e90a8007aef640171170325277834517
  evidence/R11/seal_correction.json=91c5a409f58d930ad136e0a3661b60385c1a3ee39c56a2bb74f9854f362875cf
  evidence/R11/segmented_context.json=27192ce9d797f13bf99c1d84fb72487317c8018b27f5c1a4c9e6275087d820df
  evidence/R11/persistent_addressing.json=0ecd4d106b4a62a08947d2c95e14b6c9a90d45b59f989f626ba24c2fd1bd64fb
  evidence/R11/segment_geometry.json=d4cf4b910bb36cf16681ac9b5f03994116cf2f3e311d57fd37e5cb1e9411484c
  evidence/R11/segmented_differential.json=1c1edd1e81c2ebf3555690c850aaad58888cf6eb91d0907128248ca176939f84
  evidence/R11/apra_recurrence_performance.json=59cb1dd4054488527d07dfa6bb28618466efd5225c6dc1c3751489e1da3e3458
  evidence/R11/ersa_specialization.json=65dbd84625080bb08229b35d77d57bbf6e1754c4a7022d3aaa36d25bdff11a25
  evidence/R11/expert_runtime.json=1b62b04bdedbc600935b2ab75ef2310ce7527c2cfb4b96b06dd7893ad68715a3
  evidence/R11/allocation_and_tail_latency.json=32410b99540c27b006614472d5768ae93c7496c39b6c72aa4a9f5a260fd0fa68
  evidence/R11/adaptive_scheduler.json=a4c3feccc46b931bbd04e1ff88e918c9ce7f36cf7d5d87f66198e3a4a879947d
  evidence/R11/divergent_swarm_scaling.json=f62a363e3c64f6577cfd78828efcb4a1de5603d1c410beedffd4e297a544cbb9
  evidence/R11/output_conservation.json=b31fd5df4cc13707f93462650ea958d0349fedcc80bee67a91629882a89ffa94
  evidence/R11/device_readiness.json=b0c4715c24d99189ebaa393ca21fc151dcc0f6683ccff8592fff9e2c739a5b88
  evidence/R11/RUNTIME_OWNERSHIP.json=d8f0edeb2d8c72e9ea9edc29d5facd0fd7b98d137238a3efab5e4808e5a061ff
  evidence/R11/COMPONENT_SHARING_MATRIX.json=71f46951c23329e2c4973c66699223818a0e6c71c32c6d4384d3e6fb8a23ab32
  evidence/summary.json=eeb291713859cfecfed7d08e47f29358930b189d0ae224c9a71d797c3b9b6add
DEV_STATE_PATH=Elpis_PyTorch/DEV_STATE.json

===== DISPOSITION =====
LAST_COMPLETED_PHASE=R11L
CURRENT_PHASE=none (delivered)
NEXT_IMPLEMENTATION_BOUNDARY=CUDA qualification on the RTX PRO 4000 Blackwell (tools/device_entry.py)
REMAINING_WORK=GPU execution; exact cross-drone encoding for recurrence 2x; a faster bit-exact ERSA step; expert overhead; shared block chains; R6 expert contribution (held)
PRODUCTION_QUALIFIED=false

===== END SEND BACK =====
```
