# R18 findings (SI, selective learning, identity)

**PARTIAL. Nothing is promoted; R13 stays the selected reference.** CPU only; `PRODUCTION_QUALIFIED=false`.

The cheaper mechanism wins: R17's factored stopping head (no SI, +20,496 parameters), evaluated as a reference on the
same suites, beats every R18 arm on the test suite (0.768 against 0.709 for the best R18 arm), about 90 % of that
margin on the traversal entries (chains, walks, counted reads, chases). It stays unselectable because it loses
register chains and protected cells.

Screens: seed 1, half schedule, development split (`SCREEN.md`). Confirmation: seeds 40001, 7 and 123, full
continuation of the R17 parent (6,000 updates) or the parent's own schedule from scratch (23,200), test, sealed and
intervention suites (`CONFIRMATION.md`, `CONFIRMATION_VS_PARENT.md`, `CAPABILITY_GATES.json`,
`INTERVENTIONS.json`). Confirmation training ran at commit 549bd8e.

## Disposition

| mechanism | verdict | basis |
|---|---|---|
| R17 factored stopping (reference, ARM_02) | strongest here, not selectable | depth 16 0.88/0.84/0.98, `works` 0.94-0.97; `r14_register_chain` 0.01/0.11/0.54; 4-12 protected cells lost |
| SI substrate (shared recurrent controller, three attentions, destination queries, pair dispatch) | rejected as a default | no SI arm beats `ct` or the matched controls on its target cells on every seed; inert or harmful after continuation; from scratch it is used but scores below the parent |
| Pointer identity features (`identity='pointer'`) | candidate, not established | beats `ct` on every fresh-identity target cell and seed; sealed macro 0.453 against 0.296; loses protected cells (as `ct` does) |
| Event-conditioned selective learning | mechanically qualified, not selected | zero unauthorized updates; screen macro 0.740 (with SI 0.774) against `ct` 0.812 |
| Decision preservation | not selected | does not recover the selective cost; no gain on `ct` (+0.002) |
| Additive sufficiency | rejected | its screen advancement was not causal; removing it raises depth 16 |
| Sharing the direct path's ERSA step | kept, opt-in | bit-identical; about 1 ms less per byte in one session |

## Macro accuracy (mean of the three seeds)

| arm | test | sealed |
|---|---|---|
| parent | 0.687 | 0.301 |
| factored (R17 reference) | 0.768 | 0.309 |
| ct (continuation control) | 0.694 | 0.296 |
| identity | **0.709** | **0.453** |
| si_dest | 0.704 | 0.301 |
| dense_matched | 0.698 | 0.321 |
| suff | 0.697 | 0.295 |
| combined | 0.694 | 0.305 |
| si_gru | 0.694 | 0.296 |
| compute_matched | 0.691 | 0.303 |
| scratch_combined | 0.643 | 0.244 |
| r13_direct | 0.070 | - |

## 1. Deep chains fail by giving up, not by executing wrongly

With the hop count supplied, or the operations supplied, depth 16 is 1.00 in every R18 arm and seed: the faculties
can execute sixteen reads. Autonomously, depth 4 is 1.00, depth 8 is 0.20-1.00 (seed dependent) and depth 16 is
0.00-0.20 on every continuation arm and the parent. Every failing depth-16 example, two premature answers from the
from-scratch arm aside, has all its reads so far correct and then declares unresolved after a median 7-15 reads; none
reads a wrong key. APRA refinement repeated 2 to 16 times does not solve depth (depth 16 stays at 0.21 or below) and
damages accumulation from 8 (`REFINEMENT.json`). Among R18's own arms only the from-scratch one on seed 123 gets far
(0.92). The factored stopping head reaches 0.88/0.84/0.98, and on a chain one read longer than the budget it reads to
the limit before declaring it unresolved (`tchain_long` 0.88/0.86/0.98; otherwise only the from-scratch arm's seed
123 comes close, 0.93).

## 2. Composition fails at the first read, or past the answer

`lives` fails at the first read's key (the composer). `works` fails there on seed 40001 and by giving up on seeds 7
and 123. `owner` fails at the first key on seed 40001 and, on seeds 7 and 123, often by reading past the answer.
Operand selection over the whole test suite is 0.67-0.78 against the 0.95 target in every arm.

## 3. Identity

The composer-only study (`IDENTITY_STUDY.json`) held-out both-segment accuracy on familiar / fresh identity bytes:
learned projection 1.000 / 0.544, role-conditioned 1.000 / 0.777, pointer 1.000 / 0.891. End to end, the pointer arm
beats `ct` on every seed (paired 95 % lower bound above 0): `tchain_fresh` 0.41/0.85/0.85 against 0.07/0.11/0.59,
`select_fresh` 0.28/0.88/0.57 against 0.14/0.23/0.42, `equal_fresh` 0.24/0.14/0.29 against 0.14/0.06/0.09
(seeds 40001/7/123). Removing the features from the trained model lowers them again (`tchain_fresh` 0.08/0.36/0.68).
The claim rule still fails because protected cells fall (`PROTOCOL_AMENDMENT_4.md`); most of those also fall under
`ct`, and fresh equality remains far from solved.

## 4. SI

* **Continuation arms.** Removing SI lowers no predeclared target by more than 0.012 and *raises*
  `tchain_d8` by up to 0.80 (`si_gru`, seed 7). The only dependence of note is `owned` on seed 7 (0.29-0.55 drop),
  which `ct` scores higher on without SI. The screen's `works` gain (0.86 against 0.22, seed 1) is not SI's doing in
  confirmation: `si_gru` beats `ct` on seeds 40001 and 7 without depending on SI, and falls below it on 123.
* **From scratch.** SI carries real work: removing it, or resetting it between events, takes `equal` and `join` to
  0.00-0.09, and persisted state matters for `multibyte` (1.00 to 0.50 on seed 40001). The model still scores below
  the parent (test 0.643 against 0.687).
* **Destination queries do not select.** On the trained destination-query arm all seven destinations attend to the
  tokens identically (`ATTENTION_TOPOLOGY.json`).
* **State.** The first screens found an unbounded carried state (norm 10 to 124 over one episode); the final RMSNorm
  the upstream has, and the port had omitted, fixes it (`PROTOCOL_AMENDMENT_2.md`).
* The predeclared SI and persistent-state causal requirements **fail** on every SI arm.
* The mechanisms that stopped at the screen (depth attention, history attention, recurrence, pair dispatch, faculty
  attention) change almost nothing (at most 0.01) when removed from their own checkpoints (`ABLATIONS.json`).

## 5. Selective learning and representation stability

Isolation is exact: excluded owners keep values, moments and step counts even with weight decay on; grouped routing
equals one backward per loss item; resume is bit-identical. It costs capability: removing the credit that ordinary
stage training sends upstream raises representation drift (`attr_drift` 0.25 against 0.065) and lowers `equal` and
`multi` probes. Delayed credit does not help (`sel_nodelay` 0.756 against `sel` 0.740); decision preservation does
not recover the cost (`RETENTION_MATRIX.json`).

## 6. Continuation training damages protected cells

`ct` itself loses 5, 10 and 9 cells the parent holds at 0.98 or more (chase depths, `tchain_d6/d8`, `r14_assoc1`,
`unresolved_missing`). Every arm fails the protected-cell rule. `multibyte` (parent 0.00, every continuation arm
1.00) and `compare_prev` (0.46-0.52 to 0.73-0.78) are solved by the training data, not by any architecture.

## 7. Runtime

SI costs 0.67-1.09 ms per control evaluation (0.7 per byte for one drone). The median byte is unchanged (direct path),
tails rise, and throughput from 4 to 32 drones is 19-28 % lower. The sub-millisecond target is not met. Details:
`SI_RUNTIME.md`.

## Next implementation boundary

1. **Termination control.** Stop the router declaring unresolved while a dependency is still open (nearly all depth
   failures are of this kind). Factored stopping does this; the work is keeping its register chains.
2. **Composition** for `lives`, `works` and `owner`: the first read's key, and for `owner` also stopping at the answer.
3. **Fresh identities** with the pointer features while keeping protected cells (stage-level decision replay from the
   parent).
4. SI should not be extended without a task that needs persisted state and that continuation alone cannot solve.
