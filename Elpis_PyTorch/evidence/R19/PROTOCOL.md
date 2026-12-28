# ELPIS_SI_AUTHORITATIVE_CONTROL_R19 — evaluation protocol

Dated 2026-12-28 (UTC), written and committed before any R19 training run that is evaluated below. Earlier runs
(the reference task, overfit probes, mechanics) do not use the confirmation episodes.

## Arms

| arm | controller | notes |
|---|---|---|
| `base` | SI attention controller (64 wide, 2 blocks, 4 query / 2 KV heads, SwiGLU, retained-objective latch) | seeds 40001, 7, 123 |
| `gru_controller` | GRU over the same publications, linear destination queries (113k vs 101k controller parameters) | recurrent control, seed 40001 |

Banks, frozen components, data, supervision and budget are identical across arms.

## Training (tools/r19_experiments.py train --scale 1.3)

Stages B (interfaces, 780 steps), C (pairs, 1820), D (recurrent depths 1–4, 3900, teacher 0.9→0.5), E (schedule,
3900, teacher 0.5→0), F (joint, autonomous, 2600, learning rate to 10%). Batches of 8 episodes; 25% of unscored
positions are trained; identity bytes relabeled in half the batches; AdamW 3e-3, weight decay 0.01, betas
(0.9, 0.98), gradient clipping per owner; one thread. Tower seed = training seed (the R16–R18 frozen weights).
Training depth is at most 4; the depth is never supplied at evaluation.

## Evaluation

Autonomous, no teacher constructed, the R16–R18 scorer and entries (r18 `entries_of`): `full` (118 entries, 256
rows, split `test`) for confirmation, `screen` (split `dev`) only for monitoring, `sealed` (split `sealed`) once,
after confirmation. Test and sealed episode seeds are disjoint from training. R13, R16 (parent), R17 (factored)
and R18 arms were evaluated on the same test episodes in R18, so differences are paired by episode.

## Criteria, carried forward unchanged

* R16 gates on records (`evidence/R16/predeclared_gates.json`, `tools/r16_gates.py` functions): composition,
  preservation against the R13 direct path, autonomous depth, faculty selection/termination, causal contributions.
  Where a gate needs an R16-specific intervention, the R19 analogue is used and named in the report: oracle_all →
  supplied operations and arguments; oracle_supported → supplied operands, output left to the bank; supplied_count →
  supplied stopping; no_evidence → HARP results removed; no_memory → ERSA reads removed; no_slots → operands
  removed; no_apra → APRA removed; no_feedback → revision removed. Gates with no analogue are BLOCKED, not passed.
* R18 restated targets (`evidence/R18/PREDECLARED_GATES.json`): operand selection ≥ 0.95, autonomous depth 4 ≥ 0.85,
  depth 8 ≥ 0.80, depth 16 ≥ 0.70, held-out register chain ≥ 0.70, supplied count 16 ≥ 0.95, missing support
  unresolved ≥ 0.95.
* R18 protected cells: a test cell where the R16 parent scores ≥ 0.98 (joint) must not fall by more than 0.01.

## R19 diagnostics (reported, no new pass marks)

A routing (initial operation accuracy, engagement precision/recall, per-operation confusion, invalid or
unnecessary operations), B operand selection (seen, unseen, distractors, register-derived), C memory publication,
delayed recall, retention, overwrite, erasure, register chains, D composition, E termination, F controller state
evolution, G generalization (held-out identities, combinations, depths, renamed inputs, relevant and irrelevant
edits).

## Causal interventions (trained checkpoints, 15 entries × 64 rows)

State reset, state permutation, no latch, publication removal per component, destination query replacement,
identity permutation, identity features removed, HARP/ERSA/APRA/revision/operands removed or exchanged between
rows, supplied operations, arguments, operands and stopping.

## Failure localization

Every failed scored transaction of the screen suite is classified by its first divergence from the labelled
program (`dispatch/localize.py`), with the expert observing only (execution identical to autonomous).

## Promotion

The selected production/reference configuration (R13 direct path) is not changed by R19 in any outcome. R19 is
recommended for further promotion only if all three confirmation seeds meet the restated targets and protected
cells; otherwise HOLD, with the first failed causal dependency named.
