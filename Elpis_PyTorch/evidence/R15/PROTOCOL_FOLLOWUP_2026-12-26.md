# R15 follow-up protocol, 2026-12-26 (declared before the runs below)

## Trigger

All seven predeclared calibration runs failed four of the five hard floors (`calibration.json`; only register
recall passes). Lookup answers reach 0.27 at best, against 0.96 when the lookup family was trained alone.
The predeclared ordering picks `lr1e-3`. No predeclared result is changed, re-run or removed.

## Diagnosis (seed 1, training batches, `calibration_diagnosis.json`, `tools/r15_diagnose.py`)

- The training forward and the hard evaluator give identical source logits, so this is not a parity fault.
- The orient source head answers directly on 23 of the query positions of a lookup batch; which ones depends
  on the key byte.
- Non-memory gradient norms span 0.3 (local, temporal) to 2,173 (delayed), largest on the R13
  publication-gate weights. With one global clip at 1.0 and one family per step, a family with a large norm
  has every one of its updates scaled down with it, the retrieval families among them.
- R15G item 4 asks for losses normalized per category (local, necessary retrieval, necessary memory). The
  predeclared trainer averages answer, source and next losses over all positions instead, so direct positions
  outnumber query positions about three to one. That is a shortfall of the predeclared trainer.

## Runs

Seed 1, dev split, 12,000 steps, lr 1e-3, oracle labels, anchored base, the same data generators.

| name | balanced losses | clipping | curriculum |
|---|---|---|---|
| `f_balanced` | yes | global 1.0 | full mix |
| `f_tensor` | no | each tensor 1.0 | full mix |
| `f_balanced_tensor` | yes | each tensor 1.0 | full mix |
| `f_staged` | yes | each tensor 1.0 | first third on `STAGE_MIX` (single decisions), then the full mix |

"Balanced" means: answer loss is the mean of the local, memory-recall and retrieval means; source loss the mean
of the query and no-query means; next loss the mean over the next-operation classes present. `f_staged` is
the staged sequence of R15G (weights carried across stages); the other runs are the joint-from-scratch arms
with the same step budget.

## Selection and confirmation

The predeclared floors and ordering, applied to the seven original and these four runs together
(`calibration_followup.json`). The confirmation arms of `PROTOCOL.md` then use the selected settings; an arm's
named factor (`r15_d2`, `r15_d4`, `r15_annealed`, `r15_nolabels`, `r15_copy`, `r15_entangled`) overrides them.
`r14_balanced` keeps R14's own trainer and supervision on the same data and curriculum: its losses are not
rebalanced by these options, which is an asymmetry to report. Gates, thresholds, seeds and budgets are
unchanged. Floors that stay failed stay failed; no further calibration runs are planned.

## Also fixed

Answer-only training (`r15_nolabels`) crashed on a batch with no answerable position. It now skips the answer
term for such a batch. No recorded run used that path.
