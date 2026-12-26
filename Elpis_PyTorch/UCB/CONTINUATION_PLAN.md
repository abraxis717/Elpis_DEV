# CONTINUATION PLAN — Elpis PyTorch UCB (post-freeze)

Generated: 2026-12-21 (UTC). This plan lets a future development session
continue without the current conversation. Order is recommended, not
mandatory; items are independent except where noted.

## 0. Orientation (read first)

- `HOLIDAY_DEV_HANDOVER.md` — mission, layout, runtimes, launch commands.
- `COMPONENT_INVENTORY.json` — every component, its implementation location,
  authorities, status, evidence and boundaries.
- `UNRESOLVED_BLOCKERS.md` — what is open and why nothing blocks transfer.
- `reports/P1_COVERAGE_MATRIX.md` — R3 section 1 coverage per objective.
- `SOPHONTIC_AUTHORITY_RECOVERY.md` — recovered mathematical authority.

## 1. Quiet-window latency measurement (first, cheapest)

Prerequisite: host load low; Blackwell GPU untouched.

- Rerun `tests/ARMS_QUAL.py` under PY to capture committed-byte latency
  p50/p95/p99/max, component costs, refinement depths (currently deferred in
  `reports/ARMS_RECEIPT.json`).
- Rerun `benchmarks/TEMP_PERF.py` for a clean PyTorch vs native profile.
- Update the receipts; do not overwrite the contended-window figures without
  recording both conditions.

## 2. TEMP execution specialization (closes the ~76x disparity)

Constraint: PyTorch semantic ownership is preserved; the R10B native `.so`
remains the differential oracle.

- Candidate directions (profiled cost centers: lag search 66.35 us,
  vals_softmax 43.18 us, index build 25.42 us, AR(1) rho 20.56 us):
  batched/segmented lag search, precomputed mask tables, fused index build,
  or a compiled specialization kept behind the same `TempPolicy` interface.
- Qualification path: the existing differential harness
  (`tests/TEMP_DIFF_QUAL.py`, `tests/TEMP_EXT_DIFF_QUAL.py`) must stay green
  against the native oracle before/after; never weaken it.

## 3. Causal modulation intervention study (Sophontic integration)

Open question: does `condition_from_temporal` causally change core decisions,
or merely record admissible typed state?

- Design: frozen-conditioning vs active-conditioning arms over identical
  stimulus streams; compare decision sequences and ticket serials; the
  existing `src/learning/dependence.py` machinery is the natural tool.
- Boundary: do not conflate CHX Boolean relations with typed carrier
  semantics or the 768 neural coordinates.

## 4. Live Chronos serving path into the forecast slot

- Wire a bounded, nonblocking serving path behind the qualified
  publication/expiration contract (`ForecastState`); cognition must never
  gate on it (R3 directive: the expensive forecast must never become a
  mandatory byte-level dependency).
- Utility gate first: Chronos beat persistence on periodic (+0.606) and
  modulated (+1.144) streams but lost on AR (-0.119) and regime-shift
  (-0.097). Serve only where utility is demonstrated; record negative
  streams honestly.
- Runtime note: serving requires einops (CPY runtime), not PY.

## 5. CHX typed-mapping spike (research-gated)

- Source: R10B `chx.c`/`chx.h` (in `dependencies/` mirror).
- Deliverable of the spike: a typed mapping document (CHX relations -> typed
  carrier semantics) before any implementation. No placeholder module is to
  be created to claim completion.

## 6. Expert placement / learning substrate (R3 section 7)

- Seed-robust dependence study across L0-L4 (current result: real but
  marginal, seed-sensitive; negative training ledger recorded).
- Compare candidates under a quiet budget; consider residual-scaled expert
  updates (`h = cue + bank(cue)` is the qualified bounding form).
- Qualification path: `tests/EXPERT_BANK_QUAL.py`, `tests/DEPENDENCE_QUAL.py`,
  `tests/BOUNDED_TRAINING_QUAL.py` (validity/honesty framing per R3 section 8).

## 7. D4 transfer utility (separate scientific objective)

- Mechanical closure and 128/128 live transfer are qualified
  (`reports/W5C4D4_R2_receipt.json`). The open question is whether
  transferred bytes improve downstream utility — a distinct experiment.

## 8. Relocated-host verification (after Joe's USB transfer)

On the target host:

```bash
export ELPIS_ROOT=<assembled root containing Elpis_PyTorch/...>   # optional
export ELPIS_PY_RUNTIME=<python 3.11.9, torch 2.8.0+cu128>        # or identical layout
export ELPIS_CPY_RUNTIME=<python 3.12.13, torch 2.9.1+cpu, einops>
cd <workspace>/UCB_OVERNIGHT_20261220
$ELPIS_PY_RUNTIME tools/run_qualifications.py
```

Expected: 15/15 pass. If `ELPIS_ROOT` is unset or points at a tree without
authorities, resolution falls back to the workspace `dependencies/` mirror
(proven by configuration C of `tools/relocation_check.py`).

## Continuation interfaces (independently executable components)

| Component | Standalone entry point | State |
|---|---|---|
| Unified backbone | `tools/launch_backbone.py` | qualified (structural) |
| OODA session | `src/backbone/backbone.py` -> `OODASession` | qualified (sealed authority) |
| Typed state | `src/backbone/typed_state.py` | qualified |
| TEMP policy | `src/temporal/temp_policy.py` | qualified differential |
| Sophontic ops | `src/geometry/sophontic_ops.py` | qualified operators |
| Expert bank | `src/learning/expert_bank.py` | qualified substrate |
| Chronos assay | `tests/CHRONOS_QUAL.py` | qualified (CPY) |
| CHX | none (research seam only) | NOT implemented by design |
