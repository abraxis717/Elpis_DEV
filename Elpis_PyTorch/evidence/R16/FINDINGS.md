# R16 findings

All numbers are CPU measurements in the development container. Nothing here is a
production or hardware qualification.

## 1. Outcome
**R16 is not promoted. R13 compact stays the selected configuration**; the R16 native
control is opt-in (`elpis_unified.native`).

Predeclared gates, `c_all2`, seeds 40001 / 7 / 123 on test graphs (`gates.json`):

| Group | Result |
|---|---|
| Mechanical | PASS |
| Representation | PASS |
| Faculty | FAIL on all seeds (operand selection 0.75-0.83; revision has no causal effect; source selection 0.93 on seed 123) |
| Depth | FAIL on all seeds (autonomous 16 reads 0.03 / 0.25 / 0.60) |
| Composition | FAIL on all seeds (`works`, `lives` both-correct; held-out register chain; `works_missing`) |
| Preservation | PASS 40001; FAIL 7 and 123 (association recall, `works`) |

What does work on every seed: register-then-lookup, delayed, live and snapshot (0.99-1.00),
equality, sum, shared and join composition (at least 0.97), 16 reads when the count is
supplied (at least 0.98), autonomous depth 8 (at least 0.996), and "unresolved" for a
chain with missing support.

A follow-up that froze `observe` and `orient` after early training was not supported on the
sealed graphs (section 7).

Full qualification on the final implementation commit `c73f7b6` (`qualification/`): 1010 of
1012 checks pass, 36 gates are blocked (as in the baseline), and the only failing suite is
`q6_experts` (38/40, inherited: the expert contribution gate has not been met since R6).
The new suite `q16_native` passes 26/26.

## 2. What the R15 audit found
Six defects in the R15 control path, each reproduced by an executable check
(`ARCHITECTURE_AUDIT.json`, `FORCED_BRANCH_PARITY.json`, `INFORMATION_FLOW.json`):

1. **Revision differs between training and serving.** The trainer used the *next*
   address, serving used the *current* one. 0 of 26 matched revisions had identical
   inputs (mean address cosine -0.07; the next query page differed in 11.5%).
2. **Publication input differs between training and serving** (register chase 94% of
   positions with a read; local chase 6%).
3. **Anchored refinement keeps only the latest observation**, so it does not
   accumulate a hypothesis.
4. **The revision never sees evidence.**
5. **Annotations set every trajectory length, source and revision** in training.
6. **Local refinement and "unresolved" are served but never trained.**

Also: the evidence field drops identity and relation bytes and value bytes 26-31;
25,285 R15 parameters receive no gradient and 14,214 more have a negligible effect.

**Correction to R15.** The R15 report said training replay and serving agree. That
was not checked against the trainer and is wrong (items 1 and 2). R16 uses one engine
for training and serving, and `q16_native` checks forced train-versus-serve identity
for every operation.

## 3. Associative addressing (`ASSOCIATIVE_ADDRESSING.json`)
The frozen ERSA delta rule is not the limit. With one identity slot per key, recall is
1.0 through load 16 and 512-byte retention is 0.984-1.0; erasure and unrelated-binding
preservation are 1.0. Modulo-16 addressing falls to 0.665 at load 16; a learned key
reaches 0.93 (one byte) and 0.81 (two bytes). Load 24 exceeds the slot capacity
(recall 0.67).

## 4. Evidence representation (`EVIDENCE_REPRESENTATION.json`)
On identities never seen in training:

| Reader | Parameters | All fields correct |
|---|---|---|
| Two bytes (R15 style) | 77,190 | 0.00 |
| Complete value span | 86,406 | 0.00 |
| Dense selected record | 123,270 | 0.00 |
| Learned position selection, then copy | 131,542 | 0.72 (all fields except the second source 1.00) |
| Schema-assisted diagnostic | 0 | 1.00 |

The two-byte and value-span readers also cannot recover the source identity or the
relation on *seen* data. R16 therefore selects positions and copies bytes.

## 5. Calibration (seed 1, dev graphs) and the corrective rounds
Each round was written down as a dated amendment before it ran.

| Arm (half the training steps unless noted) | Floors passed (of 9) | Macro accuracy |
|---|---|---|
| Staged, first plan (`native`; successor APRA, 4 operand slots) | 7 | 0.833 |
| APRA anchored / recursive / gated / conserved Interpretation | 7 / 6 / 7 / 6 | 0.822 / 0.822 / 0.822 / 0.818 |
| ERSA modulo-16 addressing | 7 | 0.809 |
| Operand slots 2 / 8 | 6 / 7 | 0.834 / 0.839 |
| Parameters 275k / 940k / 11.2M (with R13: 525k / 1.19M / 11.5M) | 5 / 6 / 5 | 0.728 / 0.821 / 0.711 |
| Parameters 48.6M, a tenth of the steps | 0 | 0.304 |
| Joint from scratch, annealed supervision | 7 | 0.854 |
| Joint, explicit supervision only | 7 | 0.848 |
| Joint, self-generated trajectories only | 7 | 0.826 |
| Joint, counterfactual operation credit | 3 | 0.570 |
| Joint, answer loss only | 1 | 0.147 |
| `c_all` (amendment 1) / compute only / memory only / sampling only | 6 / 6 / 6 / 5 | 0.873 / 0.838 / 0.818 / 0.795 |
| **`c_all2` (amendment 2, selected)** | **8** | **0.897** |
| `c_all3` (amendment 3, secondary) | 7 | 0.955 |

The first parameter row is the native part only (24,817 / 940,257 / 11,243,425); the R13
substrate adds 250,185. Counterfactual credit and answer-only training are much weaker than
program-labelled supervision here. The APRA variants are indistinguishable at this budget.

Causes found and what changed:

- The compute head received too little signal; it now has its own loss and an
  isolation stage (amendment 1).
- The memory protocol was under-trained; pair stages forgot earlier skills; rare
  families were undersampled (amendment 1).
- **My converted labels conflicted:** the same observation demanded a value read in one
  family and a name read in another. Register lookup now follows the current-value
  protocol (amendment 2).
- **My amendment-1 loss covered only program-computed rows**, which erased the
  "missing" answer. Fixed (amendment 2).
- Compute isolation ran before APRA could accumulate; output loss classes were
  unbalanced; counting needed a count-to-byte comparison (amendment 3).

Selection used the predeclared rule (floors first, then worst floor, then macro):
`c_all2`. `c_all3` was confirmed as well but cannot be promoted (amendment 4).

The size arms were trained for the same number of steps as the small ones, so they are
under-trained. **This gives no evidence either way about 0.2B, 1B or 5B models.**

## 6. Confirmation (seeds 40001, 7, 123; test graphs)
| Gate (floor) | 40001 | 7 | 123 |
|---|---|---|---|
| Source selection (0.95) | 0.971 | 0.979 | **0.933** |
| Operand selection (0.95) | **0.756** | **0.826** | **0.753** |
| Terminal precision / recall (0.95) | 0.998 / 1.00 | 0.996 / 1.00 | 0.999 / 1.00 |
| Autonomous chain, 4 / 8 / 16 reads (0.85 / 0.80 / 0.70) | 1.00 / 0.996 / **0.03** | 1.00 / 1.00 / **0.25** | 1.00 / 1.00 / **0.60** |
| Held-out register chain (0.70) | **0.08** | 0.71 | **0.64** |
| Both counterfactuals correct, `works` (0.75) | **0.13** | 0.94 | **0.00** |
| Both counterfactuals correct, `lives` (0.75) | **0.27** | **0.00** | **0.04** |
| `works_missing` answered unresolved (0.95) | 0.95 | **0.87** | **0.00** |

Against the matched controls (test means over seeds, `results.json`):

| Entry | `c_all2` | joint from scratch | R13 direct path |
|---|---|---|---|
| Accumulation, 3 reads | 1.00 | 0.79 | n/a |
| Register chase, 16 | 0.99 | 0.89 | n/a |
| Chain, 16 reads | 0.29 | 0.06 | n/a |
| Three operands | 0.92 | 0.70 | n/a |
| `works` | 0.38 | 0.93 | n/a |
| `owned` / `owner` | 0.21 / 0.03 | 0.53 / 0.50 | n/a |
| Held-out register chain (R14 form) | 0.70 | 1.00 | 0.10 |
| Register then lookup (R14) | 1.00 | 1.00 | 0.08 |
| Overwrite | 0.96 | 0.87 | 0.05 |

Staged training beats joint training on accumulation, long chases and three operands and
loses to it on the relational entries. No single arm is good on everything.

The counter arm (`c_all3`, not promotable) reaches 1.00 on counted reads and 0.80 on
`works`, and falls to 0.02-0.07 on the register chains (`COMPARISON_c_all3_test.json`).

The depth-4 control is confounded: it lost its own trained depth in the late stages
(dev `tchain_d4` 0.80-0.88 after `s3_output`, 0.06-0.34 after `s6_joint`). It gives no
measure of depth extrapolation.

## 7. Where capability is lost
**Which boundary fails** (`c_all2`, dev graphs; each column supplies that decision from the program):

| Seed / entry | none | engage | memory | ops | keys | status | all but output |
|---|---|---|---|---|---|---|---|
| 123/lives | 0.07 | 0.07 | 0.07 | 0.10 | 1.00 | 0.07 | 1.00 |
| 123/r14_register_chain | 0.87 | 0.87 | 0.87 | 0.92 | 1.00 | 0.86 | 1.00 |
| 123/register_chase | 0.56 | 0.56 | 0.85 | 0.59 | 0.67 | 0.56 | 1.00 |
| 123/tchain_d16 | 0.67 | 0.67 | 0.67 | 1.00 | 0.67 | 0.67 | 1.00 |
| 123/works | 0.04 | 1.00 | 0.04 | 0.04 | 0.04 | 0.04 | 1.00 |
| 40001/lives | 0.30 | 0.30 | 0.30 | 0.35 | 1.00 | 0.27 | 1.00 |
| 40001/r14_register_chain | 0.29 | 0.29 | 0.29 | 0.30 | 1.00 | 0.29 | 1.00 |
| 40001/register_chase | 0.14 | 0.11 | 0.15 | 0.14 | 0.68 | 0.14 | 1.00 |
| 40001/tchain_d16 | 0.03 | 0.03 | 0.03 | 1.00 | 0.03 | 0.03 | 1.00 |
| 40001/works | 0.15 | 0.15 | 0.15 | 0.31 | 1.00 | 0.15 | 1.00 |
| 7/lives | 0.02 | 0.02 | 0.02 | 0.02 | 1.00 | 0.02 | 1.00 |
| 7/r14_register_chain | 0.96 | 0.96 | 0.96 | 0.94 | 1.00 | 0.96 | 1.00 |
| 7/register_chase | 0.72 | 0.71 | 1.00 | 0.72 | 0.72 | 0.72 | 1.00 |
| 7/tchain_d16 | 0.21 | 0.21 | 0.21 | 1.00 | 0.21 | 0.21 | 1.00 |
| 7/works | 0.94 | 0.98 | 0.94 | 0.94 | 0.96 | 0.94 | 1.00 |

`lives` is a query-construction failure on every seed, `tchain_d16` a continue-or-stop failure, and `works` differs by seed (query for 40001, engagement for 123).

**When it is lost.** `works` is 91-97% on the dev battery after `s3_harp_apra` and ends at 8%, 92% and 0% (seeds 40001, 7, 123). Weight transplant between adjacent stage checkpoints:

| Seed, transition | Before | After | Only `observe` advanced | Only `orient` advanced | All but `observe` advanced |
|---|---|---|---|---|---|
| 40001, APRA to Decode pairs | 0.78 | 0.11 | 0.11 | 0.78 | 0.79 |
| 123, composition | 0.83 | 0.16 | 0.03 | 0.16 | 0.16 |

Later stages retrain the two interfaces that produce what the query composer and operation router read. `PROTOCOL_AMENDMENT_5.md` tests fixing them.

**Preservation arm (`PROTOCOL_AMENDMENT_5.md`).**
**Not supported.** Both arms were evaluated on the sealed graphs (`PRESERVATION_STUDY.json`;
three-seed means):

| Entry | `c_all2` | `c_preserve` |
|---|---|---|
| `owned` / `owner` | 0.18 / 0.02 | 0.47 / 0.28 |
| `works` / `lives` | 0.38 / 0.14 | 0.33 / 0.16 |
| Register chase / held-out register chain | 0.47 / 0.70 | 0.20 / 0.33 |
| Chain, 8 reads / register chase, 16 | 1.00 / 0.99 | 0.41 / 0.22 |
| Counted, 6 reads | 0.67 | 0.04 |
| Three operands | 0.93 | 0.19 |

The mean over the six target entries fell by 0.02 (required: a rise of 0.10), and most
entries fell by more than 0.10. The late stages need to keep training `observe` and `orient`
to learn what they add, so freezing them trades one loss for a larger one.

The selected arm's sealed results match its test results (mean absolute difference per
entry 0.005, largest 0.056).

With `orient` and `observe` fixed, the loss at composition moves to the operation router.
`works` on dev graphs, `s3_output` to `s4_compose`:

| Seed | Before | After | Only `decide` advanced | All but `decide` advanced |
|---|---|---|---|---|
| 40001 | 0.91 | 0.17 | 0.19 | 0.84 |
| 7 | 0.69 | 0.46 | 0.80 | 0.71 |
| 123 | 0.90 | 0.64 | 0.68 | 0.86 |

For seed 7 no single interface accounts for it.


## 8. Causal interventions
Accuracy on the selected arm, mean of three seeds (`CAUSAL_INTERVENTIONS.json`):

| Removed | Entry | Before | After |
|---|---|---|---|
| Evidence | chain, 4 reads / sum | 1.00 / 1.00 | 0.00 / 0.00 |
| ERSA memory | register then lookup / delayed / live | 1.00 | 0.02-0.06 |
| Working operand slots | equality / sum / join | 1.00 | 0.26 / 0.04 / 0.10 |
| APRA recurrence (or anchoring it) | accumulation, 3 reads | 1.00 | 0.41 |
| Composed query (ranking only) | two / three-part keys | 1.00 | 0.30 / 0.17 |
| **Revision feedback** | moved query, redirect, chain | 1.00 | **1.00** |

**The revision interface has no measurable effect.** It is wired, trained and
train/serve-identical, but the other interfaces solve the revision tasks without it.

Headroom: supplying the continue-or-stop decision restores 16-read chains from 0.29 to
1.00. Visible-count walking needs every decision supplied to reach 1.00 (0.33 with
operation supplied).

Copy baseline: the best single visible field answers at most 0.57 (ordered comparison),
0.11 (sum) and 0.14 (three operands), and 0.00 for equality
(`RELATIONAL_BINDING.json`).

## 9. Runtime
CPU only, this container, idle, seed 40001 (`RUNTIME_PERFORMANCE.json`). One thread unless said.

| Reads in the byte | p50 ms | p99 ms |
|---|---|---|
| 0 | 11.1 | 23.5 |
| 1 | 24.1 | 38.8 |
| 2 | 33.2 | 49.9 |
| 4 (four-read workload) | 43.9 | 54.9 |
| 8 (eight-read workload) | 62.5 | 70.8 |
| 15 (sixteen-read workload) | 145 | 152 |

The R13 direct path on the same host takes 7-15 ms per byte at the median. A native byte with
no read is that path (5.6 ms) plus the memory and engagement routers (3.5 ms) plus commit
(2.2 ms). **The sub-millisecond byte target is not met by either path on this CPU.**

Swarm throughput levels off near 200 bytes/s (109 at 16 drones, 194 at 64, 218 at 1,024;
tick p50 4.4 s at 1,024). Tensor operators are 19% of wall time and the rest is Python
scheduling row by row. Four threads do not help. Private state is 34,064 bytes per drone;
process memory is 503 MB before drones and 766 MB with 1,024; peak temporary tensors are
0.42 MB per action. Only the direct, perceive, action and commit costs were separated, not
validation, gathering, dispatch and copying.

## 10. Limitations and next boundary
- Capability is lost during later stages. Freezing `orient` and `observe` is not the fix:
  it costs far more than it saves (section 7).
- APRA accumulation needs the full step count: 0.42-0.44 at calibration (half the steps) for
  the staged plans, 0.99-1.00 in confirmation.
- Python scheduling dominates runtime; no compiled or packed scheduler was built.
- Relational families with a removed operand often answer instead of saying unresolved.
- Erase handling is 0.66. A probable cause, not tested, is that the output router does not
  see whether memory returned anything.
- Using ERSA state itself as the operand store was not implemented; bounded slots were.
- Gradients from different task families barely agree on most interfaces (mean cosine
  0.00-0.16, 32-50% of family pairs negative; `ROUTER_OWNERSHIP.json`). That is the kind of
  interference that would justify sparse experts at those sites. None was built or tested.
- The size arms are under-trained. There is no evidence here about 0.2B, 1B or 5B.
- Sessions pass no temporal signal to the geometry.
- CPU only. No hardware qualification.

Next boundary: protect what a stage has learned (replay that covers every family in every
later stage, or per-interface preservation losses on the router and composer), and give
the revision interface a task that the other interfaces cannot solve without it.
