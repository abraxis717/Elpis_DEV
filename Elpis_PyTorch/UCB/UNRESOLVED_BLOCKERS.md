# UNRESOLVED BLOCKERS — Elpis PyTorch UCB Consolidation (HOLIDAY_DEV_FREEZE)

Generated: 2026-12-21 (UTC). Companion to `COMPONENT_INVENTORY.json`,
`CONTINUATION_PLAN.md` and `HOLIDAY_DEV_HANDOVER.md`.

Nothing in this document prevents `TRANSFER_READY=true`: every item below is
either (a) an honest measurement/window constraint, (b) a recorded negative or
partial scientific result, or (c) a declared relocation constraint. None is a
code defect in the consolidated tree, and none is a hidden dependency.

## A. Measurement-window blockers (not code defects)

1. **Contended-machine latency metrics deferred.** During the consolidation
   window the host carried loadavg ~3.7 and the Blackwell GPU at ~99%
   utilization (reserved for the model server; must not be touched). The
   ARMS committed-byte latency distribution (p50/p95/p99/max), per-component
   costs and refinement depths are therefore **honestly deferred**, not
   fabricated. `reports/ARMS_RECEIPT.json` records 32 structural checks and
   explicitly defers the latency metrics. Next action: rerun
   `tests/ARMS_QUAL.py` + `benchmarks/TEMP_PERF.py` in a quiet window.

2. **Benchmark figures are not reported while contended.** Same constraint:
   no latency/throughput claims are made in this freeze beyond what the
   receipts already recorded under the conditions noted in each receipt.

## B. Open scientific / integration objectives (recorded, not blockers)

3. **TEMP PyTorch/native performance disparity (~76x).** PyTorch `predict`
   p50 218.66 us vs native 2.87 us (`reports/TEMP_PERF_RECEIPT.json`).
   Dominant cost profiled: vectorized lag search 66.35 us. PyTorch semantic
   ownership is preserved (R2 constraint); an equivalent execution
   specialization was profiled but **not implemented or tested**. Continuation
   item, not a defect.

4. **CHX is a research seam, not an integrated component.** The R10B authority
   carries `chx.c`/`chx.h` (recovered into `dependencies/`), but no qualified
   successor Python implementation exists, and the TEMP/CHX typed mapping is
   recorded as a known integration blocker in
   `SOPHONTIC_AUTHORITY_RECOVERY.md` section 4. No placeholder was substituted.

5. **Sophontic wholesale shared cognitive geometry remains HOLD.** The
   qualified operators (orthogonal projection, protected replacement, typed
   carrier re-entry) are re-expressed faithfully and qualified; the larger
   hypothesis that a shared cognitive geometry underlies the whole backbone
   is explicitly unverified. Related open question: whether geometric
   conditioning **causally modulates core logits** — the qualification proves
   the typed transition is admissible, not causal influence (intervention
   study needed; see CONTINUATION_PLAN.md).

6. **Chronos forecast slot is a bounded typed stand-in in the backbone.** The
   publication/expiration contract is qualified (never gates cognition), but
   the live Chronos serving path is not wired into `CognitiveBackbone`.
   Predictive utility is mixed and recorded honestly: periodic +0.606 and
   modulated +1.144 beat persistence; AR -0.119 and regime-shift -0.097 lose
   (`reports/CHRONOS_QUAL_RECEIPT.json`). Active learned forecasting remains
   conditional on demonstrated utility and freshness (R2 constraint).

7. **P3 expert training: honest negative result.** Expert causal contribution
   is real (dependence L1-L4 = 0.4526-0.4675, L0 exactly 0.000000) but
   marginal and seed-sensitive; bounded training did not reduce loss under the
   recorded seeds (L1 first 1.5549 -> last 1.6391; L2 first 1.4040 -> last
   1.4980; seed 1, 80 steps; `reports/BOUNDED_TRAINING_RECEIPT.json`). Per
   R3 section 8 this is valuable evidence, not a programme terminator.

8. **D4 transfer utility remains a separate scientific objective.** The
   execution-fault qualification proves mechanical closure and 128/128 live
   transfer (`reports/W5C4D4_R2_receipt.json`); whether transferred bytes
   improve downstream utility is a distinct experiment not yet run.

## C. Declared relocation constraints (resolved by design, documented here)

9. **Runtimes are environment dependencies and were deliberately not
   duplicated** (multi-GB platform-specific virtualenvs):
   - `ELPIS_PY_RUNTIME` — pinned qualification interpreter (Python 3.11.9 /
     torch 2.8.0+cu128, ~6.6 GB).
   - `ELPIS_CPY_RUNTIME` — Chronos CPU-reference interpreter (Python 3.12.13 /
     torch 2.9.1+cpu + einops/safetensors/numpy, ~1.1 GB). Required only for
     `tests/CHRONOS_QUAL.py` (PY lacks einops).
   A relocated host must supply both (env vars or an identical `$ELPIS_ROOT`
   layout) or rebuild equivalent environments. This is a declared constraint,
   not a defect.

10. **`binding_fixture.so` is a compiled x86-64 Linux artifact.** Relocation
    hosts need a compatible glibc, or the R10B C sources (recovered into the
    mirror) must be rebuilt. TEMP differential qualification loads it via
    ctypes and verifies all `tp_*` exports.

11. **`tests/W5C4D4_R1.py` retains hardcoded roots by directive.** It is the
    sealed accounting-conservation diagnostic (R2 constraint: preserve the
    existing runner). It runs in place; after relocation its successor
    `tests/W5C4D4_R2.py` is fully relocatable. Documented limitation, not a
    migration target.

12. **pytest is unavailable in the pinned runtime.** The verification path is
    the standalone runner `tools/run_qualifications.py` (15/15 in place).

## D. Explicitly NOT blocking transfer readiness

- No experiments were running at freeze time (process census: only unrelated
  user processes).
- All dependency authorities are identified, pinned and available (in the
  original layout and/or the workspace `dependencies/` mirror).
- The source manifest is internally consistent (rebuilt at freeze; no file
  carries its own hash).
- The relocated-root execution check passed under both root configurations
  (assembled tree via `ELPIS_ROOT`, and workspace-only via the mirror
  fallback) — see `reports/RELOCATION_CHECK_RECEIPT.json`.
