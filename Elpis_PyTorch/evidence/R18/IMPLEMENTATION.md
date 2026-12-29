# R18 implementation

Everything is opt-in. A tower that never calls `si.attach.attach`, with the default `NativeSession` options, behaves
as merged main (`b1e61ba`). The mechanism is described in `SI_ARCHITECTURE.md`, training in `SI_TRAINING.md`,
execution in `SI_RUNTIME.md`; this file says where each part is.

## New modules, `src/elpis_unified/si/`

| file | contents |
|---|---|
| `config.py` | `SIConfig` (attention `faculty`, `dense`, `gru` or `direct`; key/value and query sharing; depth mode; recurrence, blocks, adaptive halting; history; persistence; pair dispatch; frozen core) and capacities A to E |
| `attach.py` | the only entry point; each module is drawn from its own seeded stream; records `nat.r18` |
| `core.py` | publications to tokens, shared blocks, final RMSNorm, one read per destination, zero-initialised residuals, carried state |
| `attention.py` | grouped-query attention over publications, Block Attention Residuals over completed applications, destination reads |
| `blocks.py` | RMSNorm and the attention, dense and recurrent-cell blocks; weights are shared across applications |
| `identity.py` | candidate-equality features for the HARP query composer, computed from bytes already visible |
| `convergence.py` | additive finish and unresolved correction (sufficiency), zero at initialisation |
| `credit.py` | event eligibility, delayed credit, differentiation per permitted owner set |
| `ownership.py` | the one owner registry |
| `tasks.py` | families `again`, `compare_prev`, `multibyte` |
| `training.py` | selective training and decision preservation on the R16 trainer, one optimizer |

## Changes to existing native code (all default off)

| file | change |
|---|---|
| `native/engine.py` | with `nat.si` present: publishes objective and recall at the start, APRA after each update, HARP after each read, operands after each store, pending operations and decode availability at each decision; evaluates SI before an APRA update and before a decision. Adds the sufficiency correction to the decide logits and passes identity features to the composer. `Losses.add(..., rows=)` records which rows a loss belongs to. `act_sequential` runs one session's positions in order when SI persists |
| `native/interfaces.py`, `native/r17.py` | optional residual and identity arguments on compose, APRA inputs, decide and point; `None` leaves the computation unchanged |
| `native/session.py` | SI state is carried between bytes and accepted only on commit, dropped on context replacement; `share_orientation=True` reuses the direct path's ERSA step (refused when a relational extension is attached) |
| `native/packed.py` | per-slot SI state for the swarm executor, cleared when a slot is retired or reused |

Ablations are run-time names in `Options.ablate`: `si`, `si_attention`, `si_recurrence`, `si_depth`, `si_history`,
`si_persist`, `si_pair`, `si_reset_events`, `si_shuffle_state`, `si_query:DEST`, `si_source:NAME`, `si_only:DEST`,
`identity`, `sufficiency`.

## Qualification and tools

`qualification/suites/q18_si.py`, registered in `ci_manifest.json`: `mechanics` (fast and regression: opt-in
parity, substrate, bounded state, dispatch and identity, sufficiency, independence), `learning` (regression:
selective conservation, checkpoint resume) and `runtime` (fast and regression: runtime behaviour, shared
orientation).

| tool | role |
|---|---|
| `tools/r18_audit.py` | what the parent owns, changes, executes and passes gradient to |
| `tools/r18_identity.py` | composer-only identity study |
| `tools/r18_experiments.py` | train, evaluate and intervene on the arms of `PLAN.json`; resumable queue |
| `tools/r18_summarize.py` | screen and confirmation tables |
| `tools/r18_gates.py` | R16 gates unchanged plus the R18 predeclared ones |
| `tools/r18_runtime.py` | latency, memory and parity |
| `tools/r18_evidence.py` | ownership, eligibility, isolation, state lifetimes, capacity, attention topology |
| `tools/r18_report.py` | retention, generalization, memory/swarm/baseline runtime tables, refinement-depth and screen-ablation diagnostics |

## Not implemented

No live temporal or geometric condition source exists, so those are not SI tokens (BLOCKED). CUDA was not run
(BLOCKED). Of the preservation variants, only dynamic freezing and decision preservation were built; balanced
replay, stable publication projections, separate representation subspaces, a lower learning rate for shared SI and
local adapter calibration were not. No arm is promoted and no default changes.
