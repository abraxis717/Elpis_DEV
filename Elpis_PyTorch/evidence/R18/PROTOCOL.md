# R18 protocol (dated 2026-12-27, committed before any R18 training)

Base: `main` at b1e61ba (R17.1 merged). Branch `pytorch/si-orchestration-r18`. CPU only (4 cores),
Python 3.11, torch 2.8.0, one thread per run, deterministic algorithms.

## Design of the experiment

Continuation arms start from the trained R17 parent (R16 `c_all2`, 475,169 native parameters over the frozen core and
R13) and all receive the same continuation schedule (`si.training.continuation`: 1,500 alignment, 3,000 autonomous
with observation frozen, 1,500 joint, teaching 1.0 to 0), the same families (the R16 mix plus `again`,
`compare_prev`, `multibyte`) and the same data order. The continuation control `ct` uses the unchanged ordinary
stage permission. This isolates each mechanism against matched training compute, keeps the R17 parent's trained
pathways intact under every additive module (all residual adapters start at zero) and makes removal a clean
intervention. A from-scratch comparison of the combined architecture on the parent's own full schedule follows.

Every SI arm persists its state across positions (except `si_transient`); training carries state on the persistence
families and every eighth step, serving and evaluation always carry it.

## Seeds and splits

Screen: seed 1, parent-1 (half schedule), continuation at half scale (3,000 updates), development split.
Confirmation: seeds 40001, 7, 123, their parents, full continuation (6,000 updates), the R16/R17 test split plus the
sealed split (new graphs, fresh identity bytes) and new R18 sealed families. Earlier test graphs are reused only as
regression cells; no R18 decision is tuned on test or sealed results.

## Identity study (before the end-to-end identity arms)

`tools/r18_identity.py`: the composer alone trains on inputs collected from parent-1 under supplied operations.
Variants: learned (baseline), R17 full segment, exact, position-aware, ordered, role-conditioned, pointer-only,
parameter-matched dense. Selection rule for the end-to-end arms: the highest fresh-identity both-segment accuracy
among variants whose familiar both-segment accuracy is within 0.005 of the baseline; if none qualifies, the highest
mean of familiar and fresh.

## Advancement from screen to confirmation

Screen macro = mean joint score over the screen entries. An arm advances if its macro is at least ct's + 0.01, or it
raises a target cell (works, lives, owned, owner, tchain_d12, tchain_d16, again, compare_prev) by at least 0.10, in
both cases with no cell that ct holds at >= 0.98 falling by more than 0.02. At most four arms advance (highest macro
first), besides ct and the combined arm.

`combined` (ARM_17) takes each mechanism whose arm advanced (selective, preservation, identity mode, sufficiency,
SI and its options); if no SI arm advanced, the best SI arm by macro is still confirmed, as the assignment requires a
full confirmation of the architecture claim. `dense_matched` matches combined's added parameter count and
`compute_matched` its step time, both with the dense controller. These three and `scratch_combined` are fixed in a
dated amendment before they train.

## Causal tests

Each confirmed arm is evaluated with `tools/r18_experiments.py interventions`: the inherited R16 removals, evidence
and operand swaps, and for SI: removal of SI, of its cross-token attention, recurrence, depth, history, persistence,
pair dispatch, each destination query, one publication (HARP), all publications but APRA, state reset between events
and state shuffled between examples; identity and sufficiency removals where present.

## Gates

`PREDECLARED_GATES.json`: R16's gates unchanged, the restated targets, conservation requirements (qualified by
`qualification/suites/q18_si.py`), the protected-cell rule and the causal requirements. No gate or threshold moves
after results are seen.
