# R16 native faculty control (opt-in)

`elpis_unified.native` adds faculty-specific trainable interfaces beside the unchanged R13 compact direct path.
A tower without `interfaces.attach(tower, NativeConfig())` is exactly the predecessor. R13 stays selected unless
every predeclared gate passes (`evidence/R16/predeclared_gates.json`).

## One action

Per byte: the frozen ERSA orientation, then the memory interface writes, erases and reads the explicit bank
(the frozen delta recurrence, identity slots), and the orient router decides whether this position needs control
and summarizes the request `r`. Unengaged positions are answered by R13 alone.

An engaged position runs events until it finishes, reports unresolved or exhausts its budget:

| event | owner | what happens |
|---|---|---|
| decide | APRA (`decide`) | next operation among legal ones |
| query | HARP (`composer`) | two 8-byte key segments, each a visible segment or a literal; HARP encodes the key itself and the resident ranking selects the record (counted) |
| read | `observe` | record -> status (terminal, reference, moved, note, negated, flagged, missing), attributes, evidence |
| update | `apra` | evidence and hypothesis -> frozen APRA -> hypothesis |
| store | `decide` | the record's value bytes into one of S operand slots |
| revise | `revision` | a capped orientation change from orientation, hypothesis, evidence, correction and request |
| finish | `output` / `compute` | copy one visible byte (exact identity) or decode a computed latent |

Visible segments: the four window bytes, two- and three-byte window spans, the recalled byte, the accepted
record's value bytes and span, and the stored operands. The query composer reads the orientation and request
representation but not the hypothesis, so a late reinterpretation reaches it only through the revision or the
current record; the decide, output, compute and revision interfaces also read the hypothesis
(`evidence/R17/DEPENDENCY_GRAPH.md`).

## Training and serving share one engine

`engine.act` is the only implementation of these transitions. Teaching only chooses which legal option is
executed (the labelled program, read at every state as an expert: the next unmet goal, or unresolved when its
operand is no longer visible); forward values are always the executed hard ones. `session.NativeSession` and
`session.NativeSwarm` call the same engine, one perception per position.

Stages: `train.plan` (route and memory, query and evidence, decisions, binding, revision, pairs, composition,
self-generated trajectories, joint consolidation); `train.joint_plan` is the from-scratch comparison.

`train.corrective_plan` is the regime the dated protocol amendments added after calibration: isolation stages over
a harvested pool for memory, computation and output, a computation-head loss, replay inside the pair stages and
loss-proportional family sampling late. `NativeConfig(counter=True)` lets the decide and output heads compare the
read count with the window bytes (3,104 parameters). The selected arm is `c_all2` (no counter); `c_all3` (counter,
computation isolation after APRA) is reported and cannot be promoted.

Studies: `tools/r16_memory.py` (addressing; learned-controller measures), `tools/r16_evidence.py` (evidence
representations), `tools/r16_binding.py` (operand necessity and copy baselines).

## Identity

Exact operand keys score cosine one against their page. The frozen HARP page encoder weighs positions alike
within an 8-byte group, so permuted keys tie; the route breaks an exact tie by key bytes (`ranking_only` is the
control). ERSA cells are exact identity slots (16); the R14 modulo addressing is the reference.

## Sizes

Adapters scale by width and depth only: compact 275k trainable including R13's 250,185, distributed 725k,
expanded 1.19M, large 11.5M, xl 48.8M (`interfaces.BUDGETS`). Frozen core: 652,972.

## Result

Not promoted: the selected arm (`c_all2`) passes the mechanical and representation gates and fails faculty, depth
and composition gates on all three seeds, so R13 compact stays the selected configuration. Measured results,
failures and limits are in `evidence/R16/FINDINGS.md`; open items in `evidence/R16/REMAINING_BLOCKERS.json`.

## Reproduce

`evidence/R16/REPRODUCTION_COMMANDS.md`.

## R17 options (experimental, all off by default)

`interfaces.attach(tower, config, r17=R17Config(...))` adds opt-in adapters in their own seeded stream; with every
option off the tower is bit-identical to R16. They cover the composer's access to the hypothesis (`composer_z`) and to
the whole operand segment (`segment`), factored stopping (`stop`), an explicit recall-valid input, a value anchor,
a specialist pair, and a bounded event reader of at most eight width-64 rows read by the composer and decide
(`reader`, `mix`, gates, layouts, RMS placement). No option qualified: factored stopping holds depth 16 on all
seeds but fails other R16 gate groups, and every other option shows no established gain. Results and disposition:
`evidence/R17/FINDINGS.md`.

`packed.PackedNativeSwarm` is a contiguous executor of the same contract as `session.NativeSwarm` (bit-exact in its
default exact mode). Either runtime accepts an optional temporal publication (`condition`), applied once, forwards in
sequence, through the tower's protected geometric conditioning on the native orientation cells; the direct path is
not conditioned and nothing waits for a publication.
