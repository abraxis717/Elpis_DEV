# R20: relational binding and grounding over the R19 dispatcher

Opt-in (`tower.relational.r20`, `elpis_unified.dispatch.r20`); R19 and every earlier path are unchanged and nothing
runs differently unless `r20.attach` is called. SI still chooses every operation; no legacy decision code and no
second policy is involved. Results and dispositions: `evidence/R20/`.

Selected development candidate: `act_compute` (R19's compute head stays in Act; `combine` is off; 473,175
trainable parameters, R19 432,691). The arm that routes computed answers through Decide and APRA (`conditioned_reads`,
334,006) is the §16 allocation comparison. Arms: `dispatch/r20/config.py`.

## What changed and why

R20A showed R19's failures were mostly in choosing native keys (about 58%) and operations (22%), not in retrieval or
publication; every gold key could be composed from visible bytes (`evidence/R20/`). The changes target that
information flow.

| mechanism | where | purpose |
|---|---|---|
| exact identity relations: full 8-byte equality of every candidate to the window, recalled and committed bytes, record and previous payloads, first and last queried keys, the transformation result and the objective key; history, slot and missed-key membership; per-byte equality for multi-byte tuples; tuple shape | features of the pointer keys (Observe, Act, Decide) and the SI `relations` publication | identity-free addressing that does not depend on particular byte values |
| relational publications `first_key`, `last_key`, `unresolved`, `result`, `objective` | new SI attention inputs, each separate | the objective of a read, what it returned and what is still missing stay addressable |
| conditioned construction and reads | the relation segment is scored given the chosen identity; a later key query also reads the earlier keys and record | the second operand follows the first observation |
| `combine`: Decide's transformation (Decide arms only) | two exact operands by pointer (with their record types), an adapter writes APRA evidence, the frozen APRA update minus its neutral update is read by an interpreter and the frozen Decode | comparisons, sums, ordering and accumulation through APRA; the result is an exact byte, copyable and reusable |
| persistent objective | a commitment may keep the transaction's first-event state, first key, record and progress; a later byte resumes it through the recall read source `objective` | multi-byte answers without re-asking |
| bounded recovery | at most three missed reads; missed identities are features | a miss is not final and is never retried forever |
| count interpretation | a learned head states which count a byte means (trained independently); progress is compared with it | stopping follows the stated count beyond trained depths |

Parameter ownership is unchanged in kind: each new module belongs to exactly one of `si`, `observe`, `orient`,
`decide`, `act` (`evidence/R20/PARAMETER_AUDIT.json`). In the Decide arms Act has no compute head: Decide's
transformation replaces it.

## Working representation

Per transaction, exact integer tensors carry: the first and last queried key (16 bytes) and whether each matched,
up to three missed keys, the current and previous record (value bytes with record type), four bound operand records,
the transformation result byte, and, when resumed, the objective (first-event state, key identity, record, progress).
Learned projections only score them; nothing is averaged before attention. All of it is dropped at commitment except
what a transaction keeps as the objective.

## Persistent objective lifecycle

| operation | when | mechanism |
|---|---|---|
| INITIALIZE | a transaction that read something commits and keeps | learned `act.persist` |
| RETAIN | a transaction that neither keeps nor resumed | mechanical: nothing changes |
| UPDATE | a resumed objective is kept | progress + 1 |
| COMPLETE | a resumed objective is not kept, or the transaction ends unresolved | mechanical from the decision |
| INVALIDATE | a resident context edit between keeping and resuming | mechanical |
| RESET | session end | per-session state only |

A direct byte reads nothing and so can never overwrite a waiting objective. Sessions keep their own objective;
batched training resolves it only after every earlier transaction of the row, as for the commitment register.

## Legality the executor enforces

Unchanged R19 rules, plus: `combine` at most four times per transaction and only with an operand present; `observe`
not after three missed reads. The executor never chooses an operation, operand, key or result.

## Serving

`dispatch/r20/serving.py`: `Session` (one transaction per byte, with the objective) and `PackedSession`, which runs
SI's first decision on the publications a fresh byte can have and finishes a copy from tables of immutable
projections; any other decision runs the full transaction. Exactness is checked byte for byte
(`tools/r20_runtime.py`, `q20`).
