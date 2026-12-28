# R19 — SI-authoritative recurrent control

R19 is a separately selectable architecture inside this tree (`elpis_unified.dispatch`, attached under
`tower.relational.r19`). The R13 selected configuration and the R16–R18 code are unchanged, and nothing changes unless
`dispatch.banks.attach` is called. Results are in `evidence/R19/`.

The SI controller chooses the first and every later operation of every byte's transaction. The executor enforces only
mechanical legality and never consults a legacy decision. Frozen components do the work: ERSA (orientation and
bank), HARP, APRA, Decode and the selected R13 direct path, whose proposed byte is one more source the Act bank may
gather. Component banks only translate SI's destination representation into native arguments.

## Reference toy → repository

| Reference (`elpis_si_toy.py`) | Repository | Notes |
|---|---|---|
| `Block`, SI forward (2 blocks, state + event tokens) | `dispatch/blocks.py`, `dispatch/controller.py` | blocks follow Superintelligence-1 (below); parity 0.0 |
| recurrent `state` | `Controller` next state and retained-objective latch, `executor.run` | the latch is an Elpis addition |
| event / request / flag tokens | `synthetic.SyntheticTower` encoders; native: the publication table below | |
| operation head (read, recall, refine, act, miss) | `controller.op_head`: act, observe, recall, write, erase, bind, refine, revise, miss | |
| per-bank query and cross attention | `controller.DestinationRead` (one query per destination) | computed only for the chosen destination |
| banks (`Tower`) | `dispatch/banks.py`: `si`, `observe`, `orient`, `decide`, `act` | one owner per tensor |
| `Frozen.harp` / `ersa` / `apra` / `decode` | `harp.query_keys/rank/records`, `memory.Bank`, `refine_state`, `tower.act` | real frozen components |
| `isolation()` | `train.Trainer`, `dispatch/isolation.py` | plus mixed, delayed, accumulation, resume |
| `teacher`, forced `run` | `synthetic.Teacher`; native: `program.Teacher` (expert pointer), `executor.run(force_ops)` | |
| step limit, miss | `env.max_events`, `MISS` | |
| `run(reset=True)` | `executor.run(state_ablation='reset')` | |
| held-out addresses (+128) | `synthetic.evaluate`; native: identity relabeling and unseen/fresh entries | |

The toy's lookup, register gather, arithmetic and output selection are not used in the real path: HARP retrieval,
the ERSA delta bank, APRA refinement and Decode are the frozen Elpis operators.

## Transaction

One committed byte is one transaction. It starts from the frozen ERSA orientation at its position and ends with ACT
(exactly one commitment) or MISS (unresolved). At each event:

1. `env.tokens` builds the typed workspace from current publications (absent ones are masked and their owner's
   encoder is not called).
2. `controller(state, tokens, valid, latch, latched)` returns the next state and operation logits; illegal
   operations are masked; the argmax is executed.
3. The chosen operation's destination representation is read, and its bank turns it into native arguments.

Controller state is transaction-local. Session memory is the ERSA bank and the commitment register only; no
controller state crosses bytes.

## Workspace publications

Each is encoded by its owner. Exact bytes are never averaged; operand identity is kept by gathering by index.

| slot(s) | owner | content | lifetime |
|---|---|---|---|
| window0–3 | si | the four bytes ending at this position | transaction |
| orientation | si | frozen ERSA orientation (RMS) | transaction |
| commit | act | a byte read from the commitment register | after a commit recall |
| recall | orient | the byte read from the ERSA bank, and presence | after a recall |
| record, previous | observe | the last two HARP records' value bytes, found, key match, margin, score | after observations |
| hypothesis | decide | APRA state, last correction, last step (RMS) | after refine/revise |
| operand0–3 | decide | value bytes of bound records | after bind |
| resources | si | counts, legality, count–byte code similarity | every event |
| relations | si | 18 exact byte equalities between publications | every event |

A new observation moves the current record to `previous` (stale but distinguishable). Absent is distinct from
present-but-empty (a recall that found nothing is valid with `present = 0`). Nothing is fabricated: an observation
with no matching page publishes `found = 0` and zero bytes.

## Operations and legality

| op | destination | native effect | legal when |
|---|---|---|---|
| observe | observe | HARP query from two 8-byte key segments, ranked by the frozen carrier rule | fewer than 16 reads |
| recall | orient | read the ERSA bank (or the commitment register) at the end of earlier writes | fewer than 2 |
| write / erase | orient | ERSA delta write / erase with exact identity | no memory write yet, no recall yet |
| bind | — | hold the current record's value as an operand | record found, < 4 held |
| refine | decide | APRA successor hop `h_in = h0 + g0 (z − h0)`, `z' = z + g1 (z_native − z)` | record found, < 16 |
| revise | decide | APRA recursive hop on the hypothesis | record found, < 2 |
| act | act | one byte through frozen Decode; commit | always |
| miss | — | unresolved; no byte | always |

Only mechanical constraints: resources, address validity (record found), dependency readiness (writes precede reads
within a position; a commitment read waits for earlier transactions of its session), exactly-once commitment and
computation limits (72 events). The executor never decides sufficiency, relevance, memory use or termination.

## Bank interfaces

All frozen operators stay frozen; gradients pass through differentiable ones. Discrete choices have explicit
selection objectives (no gradient claims through argmax).

| bank | parameters | native outputs | inputs | objectives | gradient paths |
|---|---:|---|---|---|---|
| si | 116,378 | operation, destination representations (64) | state, latch, workspace | operation CE | all losses |
| observe | 53,799 | 2 pointer segments over 27 visible candidates + 256 literals each | SI query | operand set CE; record status (aux) | pointer CE; record encoder also via SI |
| orient | 4,110 | key source (5), value source (3), read source (6) | SI query | source CE | CE; recall encoder via SI |
| decide | 56,098 | APRA evidence (128), two gates; hypothesis and operand tokens | SI query, own record encoding, z | none direct | later losses through APRA and SI |
| act | 202,306 | copy distribution over 28 candidates + computed latent (128); retain flag | SI query, operands, window, z, h0, relations | copy set CE, computed CE, answer CE, retain BCE | straight-through to the served latent |

Candidates (byte segments, by provenance): the window bytes and its 2- and 3-byte suffixes, recalled byte, read
commitment, the record's 8 value bytes and tail, the previous record's first two, operand values and tails, and (for
Act only) the R13 direct path's byte, which is never taught for questions (amendment 1). It reads no label and takes
no decision; `ablate={'direct'}` removes it.
Pointer keys are built from provenance plus exact identity features (equals the current byte, the recall, the
commitment, an already queried name, a record type, an operand) — never from raw byte content.

Ownership: a parameter's owner is its module path (`r19.<owner>.…`); `banks.ownership` rejects shared tensors.
`si` is persistently trainable; component banks train only when they took part in a batch (grad `None` otherwise,
so AdamW leaves value, moments and step count untouched). Frozen: HARP, ERSA, APRA, Decode and the R13 parameters.

## Remaining legacy execution dependencies

The R13 direct path (frozen; a Decode source), HARP's page-key encoder and carrier ranking, the ERSA delta bank
kernel, and pure helpers (byte windows, segment targets, set cross-entropy, the R16 record scorer). None chooses an
operation: with every R13/R16–R18 decision function replaced by one that raises, autonomous R19 runs identically
(`q19_dispatch`); with the direct byte removed, the R13 path raises too.

## Upstream Superintelligence-1 (commit 078be52, Apache-2.0)

Implemented and verified identical (`tools/r19_upstream.py`, `UPSTREAM_PARITY.json`): RMSNorm; grouped key/value
attention; QK normalization; per-head sigmoid gates; value residual to the first block; SwiGLU; pre- and
post-(sandwich) normalization; Block Attention Residuals over completed blocks (`depth='attn_res'`, selectable); its
initialization scale. Elpis adaptations: full attention over a typed token set (no rotary positions, no causal
mask); a single-source Block Attention Residual skips the zero-weighted parameter term so unused parameters keep
grad `None`; a destination-specific attention read; a retained-objective latch. Omitted: the language model head,
rotary/causal/sliding-window attention, KV cache, the upstream optimizers and training pipeline.

The four axes stay independent: attention across publications (within an event), depth attention across blocks
(optional), recurrence across events, and memory across bytes (ERSA bank, commitment register).

## Training

`tools/r19_experiments.py train` (see `evidence/R19/PROTOCOL.md`): stages B component interfaces, C pairwise,
D recurrent depths 1–4, E teacher-to-autonomous schedule, F joint autonomous; stage A (the reference task) is
`dispatch/synthetic.py`. Supervision: operation, operands, sources, answer (copy and computed), retention, record
status. On direct positions the Act bank is taught to gather the R13 direct byte, with no answer loss (amendment 2),
so direct capability is the selected path's by construction. The expert pointer advances only on a right operation with
right arguments (DAgger-style corrective labels); evaluation constructs no teacher. No operation-cost penalty and no
early-stop reward.

## Reproduce

`R13` is the directory of selected R13 checkpoints (`compact_cost_0.05-SEED.pt`, from `tools/r13_experiments.py`),
`R18` the R18 confirmation records (`tools/r18_experiments.py`), used only for paired comparisons.

```bash
python -B tools/r19_experiments.py isolation --seed 7 --out evidence/R19/OPTIMIZER_ISOLATION.json
```

```bash
python -B tools/r19_experiments.py overfit --seed 7 --r13 R13 --out evidence/R19/SMALL_OVERFIT.json
```

```bash
for s in 40001 7 123; do python -B tools/r19_experiments.py train --seed $s --scale 1.3 --cache r19-cache --r13 R13; done
python -B tools/r19_experiments.py train --seed 40001 --arm gru_controller --scale 1.3 --cache r19-cache --r13 R13
```

```bash
python -B tools/r19_experiments.py evaluate --seed 40001 --suite full --cache r19-cache --r13 R13
python -B tools/r19_experiments.py evaluate --seed 40001 --suite sealed --cache r19-cache --r13 R13
python -B tools/r19_experiments.py interventions --seed 40001 --cache r19-cache --r13 R13
python -B tools/r19_experiments.py localize --seed 40001 --suite screen --cache r19-cache --r13 R13
python -B tools/r19_experiments.py diagnose --seed 40001 --cache r19-cache --r13 R13
python -B tools/r19_experiments.py refinements --seed 40001 --cache r19-cache --r13 R13 --out evidence/R19/APRA_REFINEMENTS_40001.json
python -B tools/r19_experiments.py traces --seed 40001 --cache r19-cache --r13 R13 --out evidence/R19/EVENT_TRACES.json
```

```bash
python -B tools/r19_report.py --cache r19-cache --r18 R18 --r13 R13 --out evidence/R19
python -B tools/r19_runtime.py --seed 40001 --cache r19-cache --r13 R13 --out evidence/R19/PERFORMANCE.json
python -B examples/r19_dispatch_demo.py --supplied
```
