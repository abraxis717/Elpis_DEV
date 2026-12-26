# ELPIS UNIFIED COGNITIVE BACKBONE — Phase 0/1 status and blocker ledger

Generated: 2026-12-20 (overnight dev). Workspace: `/mnt/primesauce/Elpis_PyTorch/UCB_OVERNIGHT_20261220/`.

## Phase dispositions

| Phase | Disposition | Evidence |
|---|---|---|
| 0 — Authority recovery | **COMPLETE** | `PHASE0_PREDECESSOR_MANIFEST.json` (hash-verified) |
| 1 — OODA mechanical closure | **Mechanical contracts GREEN; W5C4D4 HOLD on one gate-accounting check** | ~80 gates green; D4_dispatch adjudicated below |
| 2 — Unified dev workspace | **NOT STARTED** (skeleton pending component adjudication) | — |
| 3 — TBCC optimization | **BLOCKED / re-scoped** (see blockers B1–B2) | — |
| 4 — Multirate integration | **BLOCKED** (depends on 2–3 admission) | — |
| 5–7 — Recurrent substrate / learning topology / cognitive assay | **NOT STARTED** (depend on 2–4) | — |

## Phase 0 — recovered authorities (all hash-verified)

- **W5C4 lineage**: 20 archives in the `W5C4_TARGETED_AUDIT_20261220T010853Z` bundle, **20/20 SHA-256 verified**. Endpoint = W5C4D4 (single 62 KB `__main__.py`, process-local HARP diagnostic, `status=HOLD`).
- **Consolidated OODA (`ooda_dev`)**: 13 modules, **13/13 hashes match W5C4D4's pins — no drift**. This is last night's HARP+ERSA+APRA+Decode+Session+scheduler package.
- **Canonical OODA**: `r4a_unified` checkpoint + Tower pins (verified in the prior directive; unchanged).

## Phase 1 — D4_dispatch adjudication

W5C4D4 ran ~80 mechanical gates green (parity, exactly-once commit, bounded refinement, lazy observe, no recompute, resident bounds, retirement, rejection), then failed **one** gate:

```
check('D4_dispatch', uses[0]>=8704 and uses[1]>=8192 and hotplan.uses>=8704)
observed: uses=[8896, 4129]  hotplan.uses=21217
```

- `uses[0]=8896 ≥ 8704` ✓, `hotplan.uses=21217 ≥ 8704` ✓, **`uses[1]=4129 < 8192` ✗**.
- **Root cause (executed probe, not speculation):** `usage[1]` counts *direct* `core.decision('one',None)` calls. With the qualified inference plan installed, `model.decision(h,'one',None)` dispatches to the plan's traced graph (captured from the **original** `core.decision` at install, `inference_plan.py:48`), bypassing the Python-level `core.decision` that W5C4D4's `bind` wrapped. Probe: with plan `usage[1]=0, plan.uses=1`; without plan `usage[1]=1`.
- Therefore the 8192 per-position baseline decisions are counted in `hotplan.uses`, **not** `usage[1]`; `usage[1]=4129` is the direct-call residue.
- **Classification:** gate-accounting mismatch with the qualified plan-dispatch mechanism — **not** an ooda_dev mechanical defect.
- **Action taken:** gate **not** weakened; qualified plan dispatch **not** removed; HOLD preserved (per directive: "do not weaken dispatch gates simply to obtain PASS").

## Subsystem reality (Phase 0 inventory — honest PyTorch-implementation status)

| Subsystem | PyTorch implementation? | Location / nature |
|---|---|---|
| OODA (HARP/ERSA/APRA/Decode/Session/scheduler) | **Yes** | `OODA/Hermes/src/ooda_dev` (13 modules, qualified) |
| **TBCC** | **Partial — core is C** | C library `tbcc.c`/`tbcc.h` under `Elpis_Experiments/TBCC/research/TBCC_R*`; PyTorch seam `OODA/DEV/R5A_TBCC_SEAM_*/coupled.py` binds it via **ctypes** |
| **Chronos** | **External model** | `models/Chronos3` = Amazon Chronos forecasting (PyTorch). **Real installed checkpoints + Chronos forecasting require Ouroboros** |
| **Sophontic geometry** | **Unclear** | `models/Sophontic_AI/DEV` = population/`semantic_train`/`apra_contract` experiment runs; plus `Geometric-Reasoner-124M`, `Quantitative-Symbolic-Dynamics`. No clean standalone geometry module located yet |

## Unresolved blocker ledger

- **B1 — Ouroboros dependency (hard).** The R5A TBCC seam README states actual installed checkpoints and Chronos forecasting **require Ouroboros**; the sandbox used random weights + a substitute forecast callback. The directive forbids rebooting/disturbing Ouroboros. → Phase 3's real forecaster and Phase 4's live Chronos conditioning cannot be exercised against the real backend tonight.
- **B2 — TBCC is C-native, not PyTorch.** Phase 3 asks for "vectorized and fused PyTorch operations" / "incremental recurrent state," but the TBCC core is a C library bound via ctypes. Optimizing it means either C-level work or re-expressing semantics in PyTorch (risking the "preserve established function" constraint). Needs a scoping decision.
- **B3 — Chronos vs TBCC naming/architecture ambiguity.** The directive treats Chronos as the cheap temporal layer and forecasting as the expensive separate stage, but the filesystem has Chronos = the forecasting model and TBCC = the native byte-clock/temporal library. The exact intended decomposition needs confirmation before Phase 3/4.
- **B4 — Sophontic geometry implementation not pinned.** No clean PyTorch "geometry module" / modulation interface located; Phase 4 depends on it ("preserve existing Sophontic geometric laws and establish the actual available modulation interfaces"). Needs deeper adjudication of `SOPHONTIC_*` DEV runs, `Geometric-Reasoner-124M`, and QSD.
- **B5 — W5C4D4 D4_dispatch HOLD.** Preserved as a gate-accounting mismatch (see above). Not a mechanical defect; mechanical closure stands.

## What was NOT done (honest)

- No Phase 2 workspace materialized beyond this manifest.
- No TBCC optimization, no multirate integration arms, no MoE/learning-topology work, no cognitive-dependence assay.
- Nothing promoted, published, or production-qualified. Ouroboros untouched. No canonical source modified. Downloads used read-only (recovery only).

## Exact continuation instructions

1. **Confirm B3** (Chronos/TBCC decomposition) and **B2** (C-vs-PyTorch TBCC optimization scope) before Phase 3.
2. **Adjudicate B4** — read `SOPHONTIC_P2C3E`/`Geometric-Reasoner-124M`/QSD to locate the geometry laws + modulation interfaces.
3. **Phase 2** — materialize the successor workspace referencing (not duplicating) the admitted authorities; classify components as immutable machinery / frozen transform / volatile state / trained predictor / candidate interface.
4. **Phase 3** — profile the *cheap* temporal ops (logical clock, pressure, temporal state) via the ctypes seam with the sandbox substitute (Ouroboros-independent), establishing the before-baseline; defer the real forecaster until B1 is resolved.