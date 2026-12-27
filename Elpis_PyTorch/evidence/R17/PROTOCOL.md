# R17 protocol (ELPIS_RELATIONAL_CONTROL_R17)

Declared 2026-12-27, before any R17 training. The machine-readable plan is `PLAN.json` (arms, splits, schedules,
waves, primary targets, viability rule, confirmation and gates); this file only states how it is applied.

- Parent: R16 `c_all2`. Base: merged `main` c5686817. R13 compact stays selected whatever the outcome.
- R17 options live in a separate `R17Config`; with every option off the tower is bit-identical to R16
  (checked on an R16 checkpoint and on training from scratch before the first run).
- Screens: seed 1, half schedule, development graphs. A screen ranks arms; it cannot show that a mechanism
  is unable to learn. Finalists run the full schedule on seeds 40001, 7, 123 and are scored on the R16 test
  battery (seen by design) and on a new sealed battery (new identities, depths and cycle sizes).
- Every arm sees the same data in the same order, except where the arm itself changes it (replay,
  preservation, joint).
- Gates: the R16 predicates unchanged per seed, plus the R17 floors in `PLAN.json`. Cells that are not run are
  listed with the reason. No threshold changes after results.
