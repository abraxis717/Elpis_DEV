# R16 protocol (written before principal training)

## System

R13 compact (`RelationalConfig(dense_hidden=64)`, per-seed checkpoint from `evidence/R13` reproduction) is the
direct path and is never updated. `elpis_unified.native` adds faculty interfaces under
`tower.relational.native` and answers only the positions they engage. Frozen faculties and R13 are hash-checked.

The HARP query is assembled from operand bytes and encoded by HARP's own page-key encoder. The frozen encoder
weighs all byte positions of an 8-byte group alike, so permuted keys tie exactly; the identity route breaks an
exact tie by key bytes. `ranking_only` (no tie break) is a reported control, as are the ERSA addressing
variants (`ASSOCIATIVE_ADDRESSING.json`).

## Data

Families in `native/tasks.py`; legacy programs are derived from their own gold reads and memory annotations.
`register_chase` and R13/R14 `register_chain` are never trained. Splits by seed offset: train (index = update),
dev 600,000, test 700,000, sealed 900,000 (`tasks.episode_seed`). Every test condition of the new families uses
256 graphs with one question each.

## Training

Progressive plan `train.plan` (13,200 updates, 8 rows of 32 bytes, AdamW 2e-3, per-tensor clip 1.0): route and
memory, HARP query and evidence, decisions, operand binding from labelled operands, revision; pairs (HARP-APRA,
ERSA-HARP, APRA-Decode); composition with teaching annealed 1.0 to 0.3; self-generated trajectories read by the
labelled expert; joint consolidation (learning rate decayed linearly to a tenth). The answer loss uses logits times 8 in
training only, because the frozen decode scores an exact copy at cross-entropy 3.1 unscaled; served logits are
unchanged. `train.joint_plan` is the from-scratch comparison with the same updates.
A capability battery runs after every stage.

## Calibration (seed 1, development graphs; finite)

At scale 0.5 (6,600 updates): `native` (successor APRA, 16 slots, 4 operand slots, distributed size) against
`anchored`, `recursive`, `gated`, `interpretation` (conserved operator), `compact` (<= 275,203 trainable with R13),
`expanded` (<= 1.5M), `large` (~11M), `slots2`, `slots8`, `modulo`, `joint`, `joint_forced`, `joint_self`,
`joint_answer`, `joint_cf` (counterfactual operation labels). `xl` (~49M) is a feasibility probe at scale 0.1 and
cannot be selected. Capacity ceiling for this programme's tests: 50M trainable (user instruction, 2026-12-26).

Selection on the calibration entries, in order: calibration floors passed (lookup/chain .85, tchain_d4 .85,
register_lookup .85, live .85, equal .80, sum .80, missing .95, movedq .80), then worst-family accuracy, then
macro mean; arms within 0.01 macro of each other with equal floors tie, and the smaller tie wins; then fewer
reads. Only configuration arms (not training-regime arms) select the configuration; regime arms inform the
report. Failed floors stay failed. Evaluation seeds play no part.

## Confirmation (seeds 40001, 7, 123; test graphs; once)

The selected configuration with the progressive plan, the `joint` comparison and the `depth4` checkpoint (chains
up to four while training), each at scale 1.0. One checkpoint per seed, chosen before evaluation (the last).
Interventions on the selected configuration. Gates: `predeclared_gates.json`. Follow-ups need a new dated
protocol before they run.
