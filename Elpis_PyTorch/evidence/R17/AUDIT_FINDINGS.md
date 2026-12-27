# R17 B: the R16 failures, reproduced and located

Checkpoints: R16 `c_all2` seeds 40001, 7, 123 (trained at `34f3e2c`), R17 code with every option off (bit-identical
to R16). Raw records: `audits/*.json`. Commands: `tools/r17_audit.py split|depth|works|causal|utility` (see its header).
Causes below are attributed by oracle rescue or transplant, not by the first-divergence label: a first divergence
can be harmless (seed 7 `owner`: the second key segment is wrong but retrieval still returns the right record;
the failure is the extra query that follows).

## B.1 What each destination can see

- The operand composer reads `r`, a projection of h0, the current attribute and status, and slot/read flags. It
  does not read APRA's `z`. `z` does reach decide, output, compute and revision (`DEPENDENCY_GRAPH.md`).
- A candidate is scored from its position kind and its first two bytes. Over 256 test rows per cell, the share
  of segment decisions where another distinct candidate has the same two bytes: `register_chase` 59-64%,
  `works` 9% (40001) and 63% (7), `lives` 5-9%, the other families 0. No decision was confusable on eight bytes.
- Permuting candidate positions changes the composer's choice on 10-65% of rows, so position is being used to
  separate what the two bytes cannot.

## B.2 Operand selection split (256 test rows per cell; joint score)

| Seed | Family | Parent | Main first divergence (rows) | Intervention that rescues |
|---|---|---|---|---|
| 40001 | works | .13 | key segment 1 (222) | gold segment 1: 1.00 |
| 40001 | lives | .25 | key segment 1 (192) | gold segment 1: 1.00 |
| 40001 | owned | .35 | key segment 1 (166) | gold segment 1: 1.00 |
| 40001 | owner | .07 | extra query for finish (147) | gold operations: .91 |
| 40001 | register_chase | .08 | key segment 1 (129), engagement (89) | engagement+memory+keys: 1.00; keys alone .65 |
| 7 | works | .94 | engagement (12) | gold engagement: .99 |
| 7 | lives | .01 | key segment 1 (253) | gold segment 1: 1.00 |
| 7 | owned | .00 | extra query for finish (256) | gold operations: 1.00 |
| 7 | owner | .00 | key segment 1 (256), harmless | gold operations: 1.00; gold keys: .00 |
| 7 | register_chase | .72 | engagement (52), operand not visible (20) | gold memory: 1.00 |
| 123 | works | .00 | engagement (256) | gold engagement: 1.00 |
| 123 | lives | .05 | key segment 1 (242) | gold segment 1: 1.00 |
| 123 | owned | .23 | key segment 1 (196) | gold segment 1: 1.00 |
| 123 | owner | .01 | key segment 1 (246) | gold operations+keys: 1.00; operations .44 |
| 123 | register_chase | .66 | operand not visible (61), key segment 1 (22) | gold memory: .88; keys .74 |

So there is no single cause. The second key segment (the composer writes the literal relation byte where a
single-key record needs the identity repeated), the stop/continue decision, engagement and memory each own some
cells, and which one differs by seed. The missing `z` edge into the composer does not explain them.

## B.3 Depth 16 (128 rows per seed)

| Case | 40001 | 7 | 123 |
|---|---|---|---|
| depth 15 resolved | 2 | 105 | 108 |
| depth 16 resolved | 5 | 34 | 81 |
| depth 16: first divergence | unresolved chosen over query at reads 9-11 | same, mostly read 15 | same, reads 14-15 |
| rows reaching read 16 that finished | 5/5 | 34/34 | 81/81 |
| 17-read chains: stopped before the limit | 123 | 96 | 37 |
| 17-read chains: reported unresolved at the limit | 5 | 32 | 91 |
| raw top choice was illegal | at most 0.3% of decisions | 1.6% | 4.3% |

- The failure is learned stopping: at the losing decision `unresolved` outscores `query` by a small margin
  (for example .51 against .49). Legality and scheduling are not at fault, and a valid result can still finish at
  the limit.
- **Correction to R16.** R16 read "17 reads against a 16-read limit: unresolved" as limit handling. Most of
  those rows stopped early (123, 96 and 37 of 128) and only happened to give the right status.
- Cycles end unresolved (correct) after redundant queries. Missing links and early terminals are correct.

### Delayed utility of the losing decision (`r17_audit.py utility`)

Each failed row is replayed exactly up to its first operation that departs from the labelled program, then
continued under one of three actions (share of failed rows then answered correctly; 40001 / 7 / 123):

| Entry | Unchanged | Labelled operation | Store instead (one event, no new evidence) |
|---|---|---|---|
| tchain_d16 | 0 / 0 / 0 | .04 / .78 / .58 | .68 / .97 / .52 |
| owner | 0 / 0 / 0 | .68 / .57 / .12 | .08 / .06 / .06 |
| counted_c6 | 0 / 0 / 0 | 1.00 / 1.00 / .67 | 1.00 / .26 / .00 |

At depth 16 an extra store recovers at least as often as the right query for two seeds. The store raises the slot
count the decide head reads, and that is enough to move a near-tied stop back to a query. So learned stopping there
is fragile to inputs unrelated to the evidence, and the query's own delayed utility cannot be separated from that.
For `owner` (stop after one read) only the labelled operation helps.

## B.4 Where `works` is lost (stage transplants)

| Seed | Stage step | Lost | Owner that reproduces or restores it | Producer drift (cos) | Gradient cos, lost family vs stage mix |
|---|---|---|---|---|---|
| 40001 | ersa to apra_decode | works .78 to .12, lives .25 to 0, tchain_d4 .98 to .73 | observe (restoring it: .80) | attr .52 | observe -.08, composer -.12 |
| 40001 | output to compose | tchain_d4 .73 to .02 | orient and decide; observe restores .95 | r -.26, attr .35 | |
| 40001 | auto to joint | works .42 to .12 | composer (restoring it: .42) | r .92 | |
| 7 | ersa to apra_decode | works .88 to .74, lives .20 to .02 | observe (restoring it: .88) | attr .44 | observe .07, composer -.29 |
| 123 | output to compose | works .82 to .09, lives .14 to .02 | observe and orient | r .08, attr .14 | observe .70, orient .87 |

- A producer (observe first) moves under later stages and its consumers are not retrained on the lost family.
  It happens with conflicting gradients (40001, 7) and without them (123), so conflict is not required.
- Preservation therefore has to be tested on its own, separately from any new component.

## B.5 What the R16 gains rest on (test split; 40001 / 7 / 123)

| Removal | Effect |
|---|---|
| APRA recurrence | three-read accumulation 1.00 to .41 / .39 / .42 |
| second slot | join 1.00 to .09 / .09 / .12; equal .29 / .18 / .32; sum .00 / .12 / .00 |
| ERSA memory | delayed, live and register lookup 1.00 to .00-.09 |
| revision payload zeroed or shuffled | no change on movedq, redirect, tchain_d4 |
| revision counter hidden | movedq .97 (40001), redirect .97 (123) |
| revision event removed | movedq .85 (40001), redirect .88 (123); otherwise 1.00 |

The first three reproduce R16. The revision correction itself has no measurable independent value here. R16's
`no_feedback` ablation zeroed the payload while the revision counter still advanced, so it could not separate
these. The revision event has a small value in two of six seed/family cells.

## Reproducing the R16 parent

`c_all2` and the joint control `c2_joint`, seed 40001, retrained from `34f3e2c` match R16's checkpoints byte for
byte (sha256 `17b84eb3a4838c61...`, `e1ec7964dcddd5c4...`). Retrained from `main` `c5686817`, `c_all2` does not
(`39be3a140d067270...`): `main` carries R16 amendment 3, which changed the class weighting of the output loss after
the confirmation runs. R17 therefore compares every arm against a parent trained on current code, and keeps the
R16 checkpoints as a labelled reference.
