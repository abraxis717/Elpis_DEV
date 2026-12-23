# Continuation

Start: branch `pytorch/claude-dev`, `environment/setup_env.sh`,
`python -B qualification/run_all.py`, then `DEV_STATE.json`. The one failing
suite is expected: `q6_experts` (expert contribution gate, below). Do not relax
it; a different question needs a new, predeclared assay.

## Open objectives

1. **Hardware.** Nothing ran on a GPU. Byte indices (lexical base, trigram
   index, resident carrier) are CPU-only by contract, so CUDA execution needs a
   placement decision first. Targets on the RTX PRO 4000 Blackwell are
   unmeasured.
2. **Unpublished assets.** With the pinned files (`elpis_unified.assets`):
   historical checkpoint reproduction, W5C4D4 counts, live Chronos serving.
3. **Expert contribution (R6 failed).** Held-out gain under 5% in 3 of 4 cells.
   The post hoc probe shows growth with residual cap and step budget. In R7 the
   mixed-run comparison with and without experts is unresolved: one seed, and two
   runs differing only by float32 rounding ordered the models both ways. A
   comparison needs several seeds. The observe site routes near-constant codes to
   the same two experts.
4. **Evidence over several pages.** With a distractor page, the null-aware read
   of the conserved `Interpretation`
   (`Tower/src/elpis_tower/components/apra/__init__.py`) collapses onto its null
   slot and accuracy stays at chance; one page learns in 1 of 2 seeds. A fix
   belongs in a successor in `elpis_unified`, with parity tests.
5. **HARP keyed selectivity.** Query and page keys are both L2-normalized
   (`OODA/Hermes/src/ooda_dev/harp.py`), so each four-way softmax of cosines
   peaks near 0.71 and their product near 0.5 on one page. Four keys learn;
   sixteen stay at chance. A temperature would be a successor change.
6. **APRA on the byte path.** It carries retrieved evidence, but the local byte
   task is learned without it.
7. **Latency.** The byte path is dominated by the ERSA step (depthwise
   convolution, chunked scan, RMS norm). The swarm runtime (R10) runs it as the
   exact traced specialization; on this VM a single-drone byte is about 1.0 ms
   p50 exact, with 0.6 to 1.5 ms between processes, so the 1 ms target is not
   reliably met. Compiled kernels are faster but equal only to float rounding.
   Expert accounting costs about a quarter to a third of an expert-enabled byte
   (`experts.instrument = False` turns it off).
8. **Batched admission** is opt-in because its state differs from per-byte
   admission at float32 rounding. Making it the default is a contract decision.

## Swarm runtime (R10)

Start with `SWARM.md`, then `evidence/R10/RESULTS.md`. Requalify after any
change under `src/elpis_unified/` with `qualification/suites/q10_swarm.py`; its
exact-equality checks are the contract, do not loosen them to tolerances.

1. **GPU.** `q10_device.py` on the RTX PRO 4000 Blackwell: placement, CPU-to-CUDA
   agreement, batched against one-at-a-time, latency and memory. If the row-exact
   self check fails on CUDA, the runtime refuses exact mode there; decide whether
   tolerance-qualified batching is acceptable.
2. **Unbatched work.** Multi-byte observation chunks and evidence-recurrence hops
   run one drone at a time because no batched form is reliably bit-exact. Chunk ingestion
   dominates observe-heavy loads.
3. **Diverged contexts** copy the whole context (about 1 KB per page, mostly the
   address bank). Segmented storage would need exact segmented scoring.
4. **Single-byte latency** is bounded by the exact ERSA block; compiled kernels
   are faster but equal only to float rounding.
5. **Predecessor `seal()` defect** (`evidence/R10/seal_defect.json`): after a seal,
   resident reads select wrong pages or miss. `ingest_resident` seals on its own
   once 4096 pages (128 KiB) are pending; only an eviction rebuilds the index. Fixing it changes behaviour, so
   it belongs in a successor with parity tests, not a silent change.
6. **Scale.** Measured to 256 drones on 4 CPU cores.

## Boundaries to keep

- New behavior goes in `src/elpis_unified/`; conserved trees stay byte-identical.
- No parameter mutation outside an explicit offline optimizer step.
- TBCC and Chronos never gate byte execution.
- Full-context page encoding happens at initial admission only.
- Exact-mode swarm execution stays bit-identical to single-session execution
  (`q10_swarm.py`); the single-session path stays the reference.
