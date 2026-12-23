# Swarm runtime

One shared `UnifiedTower`, many independently progressing drones. Each drone is a
`TowerSession` with its own resident context, recurrent state, tickets and
counters; every drone executes the same parameter objects. The reference for
every behaviour is the unchanged single-session `TowerSession`.

**CPU-qualified only; not production-qualified.** Measured figures:
`evidence/R10/RESULTS.md`.

## Use

```python
import torch
from elpis_unified import TowerConfig, UnifiedTower
from elpis_unified.swarm import RuntimeConfig, SwarmRuntime

tower = UnifiedTower(TowerConfig.full()).eval().requires_grad_(False)
tower.authority.capture()
runtime = SwarmRuntime(tower)                      # RuntimeConfig(...) to change defaults

pages = torch.randint(32, 127, (64, 32), dtype=torch.uint8)
a, b = runtime.create_many([dict(pages=pages, prefix=pages.reshape(-1)[:64])] * 2)

first = runtime.act(a)                             # propose and commit the argmax byte
second = runtime.act(b, 'adaptive', prefix=pages[1, :24])
runtime.run([first, second])                       # or call runtime.step() from your own loop
byte, logits, route = first.result()

runtime.run([runtime.observe(a, b'new external bytes')])
proposal = runtime.propose(b, 'recurrent', hops=3)
runtime.run([proposal])
ticket, logits, route = proposal.result()
runtime.run([runtime.commit(b, ticket, int(logits.argmax()))])

runtime.suspend(a)
runtime.resume(a)
runtime.retire(a)
runtime.close()
```

| Call | Meaning |
|---|---|
| `create`, `create_many` | admit drones (one authority revalidation per batch; identical pages encoded once) |
| `propose`, `commit`, `act`, `discard` | the session's hypothesis/commitment contract; one commit per ticket |
| `observe` | new external bytes: ERSA admission plus (default) resident append |
| `reset`, `retire`, `close` | reset the active stream; release a drone |
| `suspend`, `resume`, `cancel` | pause at an operation boundary; cancel a queued or running request |
| `step`, `run`, `busy` | dispatch one batch; dispatch until requests finish |
| `note` | drone count, counters, context-pool statistics |

Requests of one drone run one at a time, in order. A failing request fails alone:
a batch that raises is retried drone by drone.

## Execution modes

| Setting | Effect |
|---|---|
| `policy='opportunistic'` (default) | every ready operation of one kind runs as one batch |
| `policy='immediate'` | one operation per dispatch (shared serial execution) |
| `policy='bounded', max_delay_us=500` | wait briefly for company before dispatching |
| `order='rotate'` (default) / `'oldest'` | key rotation or oldest-first; bulk work (observe ingest, recurrence hops) never runs back to back while interactive work is ready |
| `exact=True` (default) | batched results are bit-identical to each drone running alone |
| `exact=False` | plain batched kernels; equal to float32 rounding (about 5e-7) |
| `graph='compiled'` (needs `exact=False`) | `torch.compile` ERSA block; faster steps, tens of seconds to compile |
| `queue_limit`, `max_pending`, `capacity` | backpressure and admission bounds |
| `prefix_cache` | admitted-prefix states reused for later creations (bounded) |
| `freeze_heap=True` | process-wide `gc.freeze()` at start: removes long generation-2 pauses in large swarms |

Large swarms re-fault their temporary batch buffers each round unless glibc
keeps them: starting the process with
`GLIBC_TUNABLES=glibc.malloc.trim_threshold=536870912:glibc.malloc.mmap_threshold=536870912`
removes the faults; over three alternated runs the median 256-drone round was
about 20% shorter (one tuned run was no faster), for about 25 MiB more resident
memory (`evidence/R10/scheduler_profile.json`).

**Compatibility keys.** Operations batch under (operation, decision profile or
chunk length). Everything else that must match (parameters and weight
generation, device, dtype, tensor layout, state geometry) is fixed for one
runtime: one tower, guarded by its authority at every kernel call. Packed
variable-length batching is not used, because padding or splitting a chunk
changes float results.

**Threads.** Any thread may submit and run requests; one lock serializes
dispatch. Do not call session methods directly while another thread dispatches.

## State ownership

`evidence/R10/RUNTIME_OWNERSHIP.json` classifies every item and measures bytes.

| Held by | Items |
|---|---|
| tower (shared by all) | parameters, operator tables, kernel graphs |
| context pool (shared while identical) | resident pages, page keys, byte-code table, address table, address banks and trigram indices |
| drone | ERSA cells and tails, hidden state, lexical history, recent bytes, counters, directory overlays after appends, temporal channel subscription |
| operation | ticket, pending logits, evidence product, recurrence state, query |

There is no random state: decisions are deterministic, and sampling, if any, is
the caller's (pass `byte=` to `act`, or use `propose` and `commit`).

## Exactness

A batched call of the canonical code is not bit-identical to single calls on
CPU: MKL picks its matrix kernel by row count, and element-wise ops vectorize
different elements. `swarm.exact.RowExact` computes each row the way it would be
computed alone while running the unchanged canonical code; `self_check` verifies
this on the host and tower device at runtime creation and refuses exact mode if
it fails. MKL results can depend on the host and intra-op thread count, so run
`q10_swarm.py` on any new host; it was qualified here at 4 threads.

Two cases are deliberately not batched because batching is not reliably exact:
multi-byte observation chunks (conv outputs reach `linear` transposed; exact
for some shapes only), which run one drone at a time, and evidence-recurrence
hops.

Single-byte ERSA steps run as traced graphs of the predecessor's exact
specialization, for every single-block configuration (lexical fusion before the
block, the orient expert after it); the decision is traced while no expert is
active.

## Context memory

Identical contexts (same bytes, weights and encoder semantics) are stored once.
An append or eviction by one drone never changes another's context: appends write
only past every existing view (copy-on-write otherwise, with 1/8 spare), and
evictions build private copies. A drone that diverges holds its own full copy,
as the starting runtime always did. APRA address banks (about 1 KB per page) are
built at first use, append or eviction, from the admission pages.

## Temporal coupling

A `TemporalChannel` per drone (or shared by drones watching one series) is read
at commit and ingress boundaries only, consuming each publication at most once.
`swarm.temporal.TemporalExecutor` runs all channel updates on one worker;
submission never blocks the byte path.

## Device contract

Context bytes and address directories (cues, order, pending lists, trigram
index) stay on the host; page keys, byte codes, address table and banks,
recurrent state and parameters live on the model device. Each admission or
appended chunk is uploaded once. `qualification/suites/q10_device.py` checks the
contract and, when a CUDA device exists, qualifies GPU execution against the CPU
reference. No GPU has executed this runtime.

## Limitations

- CPU only; CUDA execution is unverified.
- A single-drone byte is about 1.0 ms p50 exact, 0.6 to 1.5 ms between
  processes on the measurement VM: the sub-millisecond target is not reliably
  met.
- Under open-loop load without `freeze_heap=True`, p99 latency is dominated by
  Python cyclic-GC pauses (80 to 180 ms against 7 to 21 ms with it).
- With experts active, the decision runs eagerly and observations go through the
  reference session path one drone at a time.
- Concurrent multi-threaded execution is exact but several times slower than
  serial (`COMPONENT_SHARING_MATRIX.json`), so one executor serves every drone.
- Shared tower diagnostics (expert usage tallies, PLE report) are process
  totals; computation shared between drones is counted once.
- The predecessor carrier's `seal()` builds an inconsistent cue directory (see
  `evidence/R10/seal_defect.json`); the swarm inherits it unchanged to conserve
  behaviour.

## Reproduce

`environment/setup_env.sh` pins Python and torch. Suites and benchmarks use
fixed seeds (40001) and record their configuration, environment and git commit
in each JSON receipt.

## Commands

```bash
python -B qualification/suites/q10_swarm.py          # swarm conservation and lifecycle
python -B qualification/suites/q10_device.py        # device contract (CUDA gates BLOCKED without a GPU)
python -B tools/swarm_benchmark.py                  # latency, scaling, context, policies, workloads
python -B tools/kernel_study.py                     # batching and compilation experiments
python -B tools/runtime_ownership.py --runtime swarm
python -B tools/component_sharing.py
python -B tools/seal_probe.py                       # the predecessor seal() defect
git worktree add /tmp/elpis-start 38aa74f           # then: conservation against the starting code
python -B tools/starting_parity.py --start /tmp/elpis-start/Elpis_PyTorch
python -B tools/scheduler_profile.py                # batch formation, shares, page faults, Python heap
python -B tools/swarm_report.py                     # render RESULTS.md from the JSON files
```
