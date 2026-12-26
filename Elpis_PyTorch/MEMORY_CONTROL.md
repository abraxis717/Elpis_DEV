# Explicit ERSA memory control (R14)

The memory substrate is invariant, the controller learns, the contents evolve. R14 adds direct, typed control of
the existing ERSA associative state; it adds no second matrix, no external store and no expert bank, and it
unfreezes nothing. Measured status: `evidence/R14/RESULTS.md`.

Code: `src/elpis_unified/relational/{memory,memory_control,memory_forward,memory_training,memory_session,
memory_swarm,fixtures14}.py`. Enabled only by `RelationalConfig(memory=MemoryConfig(...))`; without it, R12/R13
behavior and configuration serialization are unchanged.

## The operator

The ERSA kernel's `delta_step`, per head, on the state `S [value 32 x key 32]`:

```
S' = retain S - retain erase (S k) k^T + write v k^T          read: o = S' q
```

Explicit operations use it on a column slice of the drone's own state. Columns 0..2 (protected: ingress code,
geometry) are never touched. Explicit state is inside the 16,384-byte associative state; there is no additional
per-drone allocation beyond revision counters, the pending read estimate (512 bytes) and, under `override`, a
four-value protect gate.

## Authority policies: what a later byte does to explicit content

| policy | byte-driven columns | explicit columns | an explicit association after later bytes |
|---|---|---|---|
| A frozen controller only | 3..31 | none | no explicit content; the recurrence keeps a byte for ~1 step |
| B `augment` | 3..31 | 3..31 | decays with the frozen retention (~0.85 per byte) and is overwritten along byte keys |
| C `override` | 3..31, moved toward identity by a learned gate `p` | 3..31 | kept where `p = 1`, but then the recurrence stops carrying earlier bytes |
| D `partition` | 3..13 (keys and queries restricted and renormalized) | 14..31 | unchanged: byte steps never touch explicit columns |

Under `partition` the orientation is computed from the byte columns only and never sees explicit content, so
whole contexts are processed in one pass and explicit operations interleave at no cost to the recurrence.

Trained with the same controller, only `partition` keeps both stored associations and the byte skills: `augment`
loses retention over 128 bytes (0.07), `override` loses local and lookup prediction (0.44, 0.28)
(`evidence/R14/learned_memory_control.json`).

## The operation contract (`memory.MemoryOp`)

Kinds `noop`, `read`, `overwrite`, `erase`, `accumulate`, `retain`. Payload: key `[4, E]` (explicit
coordinates), value `[4, 32]`, coefficient `[4]` in [0, 1], head mask, sequence number, and the revisions it was
built from: external position, resident context revision, address epoch, weight generation, memory revision.
The runtime refuses (and changes nothing for) an unknown kind, a stale revision, a repeated or out-of-order
sequence, an exhausted budget, a key that is not one-hot (exact mode) or not normalized (dense), non-finite or
oversized values, coefficients outside [0, 1] or an empty head mask; a transition that would leave the state
non-finite raises before anything is written. Reads return the input tensor itself and mutate nothing.

The controller proposes; the runtime validates and executes. APRA and other faculties may only propose: a memory
operation or a capped orientation revision (`OrientationProposal`, at most 0.125 of the orientation RMS),
revision-bound, validated, applied at an action boundary. Publishing a revision is not byte commitment.

## Addresses

- **exact** (principal): one-hot columns shared by the heads, `constant i -> i` (two constant cells), byte
  `b -> 2 + b mod 16`. Wide cells: a 128-d value per address. Keys `A..P` are collision free; unseen keys `Q..X`
  have distinct residues among themselves.
- **dense**: a learned map of the operand's byte embedding (shared by the heads), normalized. Optional temporal
  compositions for the R14G study: the displaced previous byte, two exponential traces, the preceding
  orientation, or per-head retention; bounded history (at most four bytes and two traces). On context-dependent
  identities the displaced and multiscale compositions reach 1.00 against 0.75-0.78 for the current byte alone
  (`evidence/R14/temporal_addressing.json`); geometry and TBCC conditioning do not enter address construction.

## The controller

Per position it reads the orientation through the orientation faculty (weights held constant: the faculty is
trained by its routing relationships only) and a narrow window of the current and previous byte embeddings, and
proposes write, erase and read gates, key sources (current, previous, two back, constants), the value source
(current, previous, the value byte of the page the query retrieves) and a copy gate. Gates start closed: an
untrained controller performs no operation and the action equals the tower's direct action under the policy.

The retrieved value source reads a resident page without a route hop: writing it and reading it back is direct
value copying, a second retrieval path that trained controllers used on most lookup positions
(`evidence/R14/value_retrieval.json`). `MemorySpec.price_value_retrieval` prices each such write like a hop;
`MemoryConfig.value_retrieval=False` removes the source (its writes are blocked). Both are off by default.

A read reaches the decision as a message to the integration (zero for an empty read) and as a gated copy of the
read estimate's direction into the decision latent.

## Training (`memory_training.MemoryTrainer`)

Hard operations in the forward pass (sampled with an annealed exploration floor, straight-through gradients), so
training has serving's discrete semantics. Credit: oracle operation supervision annealed to zero; the task loss
through the differentiable recurrence; counterfactual write and read credit (flip a gate, replay the recurrence,
compare the loss). The controller's parameters and the rest of the substrate are clipped separately: joint
clipping let operation gradients starve retrieval and local prediction (see `evidence/R14/runs`, first
calibration). Fixtures: `fixtures14` (store `k:v`, query `k/`, erase `k-`, register, register-then-lookup,
delayed, contextual two-byte keys), with oracle operation annotations used only in training and diagnostics.

## Serving, events, persistence, swarm

`MemorySession` runs the memory step for every admitted byte inside the boundary that admits it (the chosen
policy's byte step, the controller, the operations through the contract); a failed boundary publishes nothing.
`apply_memory` and `apply_orientation` execute external proposals between bytes without running a frozen block
or advancing the external position. `memory_snapshot` / `memory_restore` carry the recurrent and memory state
under the same weights. `reset_active` erases explicit content with the recurrent state.

`MemorySwarmRuntime`: one tower and controller for all drones; commits advance in the shared batched ERSA step,
the controller is evaluated for ready drones together with exact (per item) arithmetic, and the operator calls of
ready drones run in one batch per kind (`relational-memory_apply`, `relational-memory_read`), whatever byte or
stage each drone is at; each drone validates and commits its own operations. Batched rows are bit-identical to
single calls, and swarm and single sessions agree bit for bit. Under exact addressing serving writes the one-hot
keys directly (checked against the differentiable key table). The partitioned byte step has a traced graph under
the inference plan (bit-identical to the eager step).

## Devices

The memory path creates its keys, masks, coefficients and random-controller draws on the device of its inputs;
byte packets and the resident cue bytes stay on the host by contract. `qualification/suites/q14_device.py` is the
hardware entry point: on the CPU it audits every tensor the relational code creates during serving, swarm serving
and hard forward, and checks protected columns and batched against single operator calls; with CUDA it also checks
placement, parity, controller decisions and latency against the CPU reference. Sampled (training) modes draw with
host generators and have not been adapted to an accelerator. Nothing has run on a GPU.

## Limits

- Learned control with operation supervision times writes and reads almost exactly; recall of a value held across
  other operations and selective erasure are not learned (`evidence/R14/FINDINGS.md`).
- Exact addressing holds 16 byte-keyed associations plus two constant cells; larger loads need narrow cells or
  dense keys, whose recall degrades beyond about 16 items in 18 to 29 dimensions (`memory_capacity.json`).
- The retrieved value source reads the page the learned query selects; it has no operand lookup unless the R13
  extension is configured.
- CUDA is not measured: BLOCKED.
