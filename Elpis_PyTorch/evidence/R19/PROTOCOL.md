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

## Amendment 1 (2026-12-28, before any R19 evaluation on test or sealed episodes)

Iteration 1 (13,000 steps per arm, code at 870109a) was examined on development data only
(`ITERATION_1_DEV.json`): the Act head had to relearn the direct path over the unstimulated frozen orientation and
failed on 39% of `r13_local` and 72% of `r13_temporal` scored positions (screen, three seeds pooled), and interference
lowered local probes from 0.98 to about 0.6 during the later stages; the controller answered directly on many fresh
identities. `walk`/`counted` misses come from count bytes above the trained depth and a request format the two
families share; they are not changed.

Changes, applied to every arm, then retrained:

1. The selected R13 direct path (frozen; it reads no label) is one more source the Act bank may gather; it is never
   taught for questions. Cause removed: an unstimulated orientation cannot reproduce the direct path.
2. Identity relabeling in every training batch (was half), so routing cannot key on identity bytes.

Added intervention: the direct byte removed. Schedule, seeds, entries, criteria and promotion rule are unchanged.

## Amendment 2 (2026-12-28, before any R19 evaluation on test or sealed episodes)

Iteration 2 (amendment 1, 13,000 steps), development data only (`ITERATION_2_DEV.json`): the `local` probe fell from
1.0 after stage C to 0.10–0.72 at the end, with the Act bank choosing its computed latent on direct positions although
the direct byte was right on every one of them. Cause: `geometric`, which the selected direct path itself answers on
about 10% of positions, looks to the controller exactly like `local`/`temporal`; supervising its labels taught
computing in that context, and the adaptive sampler, seeing it unlearned, drew it in about 12% of batches.

Change, then retrain: on direct positions (no labelled operation) the Act bank is taught to gather the direct path's
byte, the selected configuration's answer, with no compute or answer loss there; retention is taught for question
answers only. Consequence: R19's direct capability is the selected path's by construction; the `direct removed`
intervention measures what the Act head computes without it. Everything else is unchanged.

## Correction (2026-12-28, after the first test-split evaluation of the amendment-2 models)

The R19 adapter to the R16 record format did not count a memory recall as engagement, so questions answered from the
ERSA bank were right (`correct`) but scored 0 on `joint`, which requires the control path to have been taken. R16's
`engaged` includes them. The adapter now counts recall (byte-level memory writes still do not count); every
evaluation was re-run with the same checkpoints. `correct` is unaffected.
