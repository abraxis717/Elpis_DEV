# Training SI and selective learning (R18)

Code: `src/elpis_unified/si/training.py`, `si/credit.py`, `si/ownership.py`, `si/tasks.py`,
`tools/r18_experiments.py`. Protocol and gates: `evidence/R18/PROTOCOL.md` (with its amendments) and
`PREDECLARED_GATES.json`, all dated before the results they govern.

## Schedule

Every arm continues the same trained R17 parent (R16 `c_all2`) with the same data stream:

| stage | updates (full) | teaching | owners |
|---|---|---|---|
| c1_align | 1,500 | 1.0 -> 0.5 | all |
| c2_auto | 3,000 | 0.5 -> 0 | all but observe |
| c3_joint | 1,500 | 0, learning rate to 0.1x | all |

depth <= 16, adaptive sampling with a 0.25 floor, 8 rows per step, one AdamW (lr 1e-3, weight decay 0, gradient
norm clipped per tensor). The task mix is the R16/R17 mix plus `again`, `compare_prev` and `multibyte`. The R16
parent schedule, unchanged, plus SI is the from-scratch comparison (`scratch_combined`).

Persistent SI: a session's engaged positions run in order, so the state accepted at one byte reaches the next. To
bound cost, training carries it on the three persistence families and every eighth step; serving and evaluation
always carry it.

## Parameter permission

```
frozen (conserved core, R13 direct)        never in the optimizer
stage owners                               requires_grad only for the stage's owners
selective=True                             each loss item -> only the owners its signal permits (+ delayed credit)
```

| loss | permitted | delayed |
|---|---|---|
| engage | orient | |
| memory gates, memory operand | memory | |
| status | observe | |
| operand | composer, si | |
| operation, pair | decide, si | |
| output | output, si | |
| compute | compute, si | |
| answer | output, compute, si | apra, revision, observe |
| ponder | si | |

A parameter an example never used has no gradient path, so participation needs no extra mask; an owner no loss in a
batch permits keeps `grad is None`, so AdamW moves neither its values, moments nor step counts. Mixed batches are
handled per loss item; `credit.backward_per_item` is the reference the grouped routine is checked against
(`q18_si` learning group: max relative difference 1e-5; isolation: 0 unauthorized updates with weight decay 0.1;
checkpoint resume bit-identical).

## Decision preservation

`preserve=True` stores, after each stage, the operation/operand/status/output decisions that are then correct, per
family, and adds KL(stored || current) on a replayed family every fourth step. It compares decisions, not latent
representations.

## Identity study

`tools/r18_identity.py` trains the composer alone on inputs collected from the parent under supplied operations,
and compares variants on familiar and fresh identity bytes. The selected variant (`pointer`, amendment 1) replaces
the candidate content embedding by the candidate kind plus equality relations to the request window, recalled
byte, record, operands and earlier queries. Numbers: `evidence/R18/IDENTITY_STUDY.json`.

## Results

On the seed-1 screen, selective training scored 0.740 (0.774 with SI) against 0.812 for ordinary stage training on
the same data; decision preservation did not recover the difference. Isolation itself held exactly. Numbers and the
reading are in `evidence/R18/FINDINGS.md`; per-stage accuracy and drift in `RETENTION_MATRIX.json`.

## Running

```bash
python -B tools/r18_experiments.py run ARM SEED --cache DIR --r13 DIR --base DIR --scale 1.0
```

```bash
python -B tools/r18_experiments.py eval ARM SEED --cache DIR --r13 DIR --base DIR --suite full
```

`queue` runs a list of `arm seed scale steps` lines with several workers; `run` resumes from its state file.
Trained checkpoints and datasets are not published; their SHA-256 values are recorded in the evidence.
