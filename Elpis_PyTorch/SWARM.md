# Swarm runtime

One shared `UnifiedTower`, many independently progressing drones. Each drone is a
`TowerSession` with its own resident context, recurrent state, tickets and
counters; every drone executes the same parameter objects. The reference for
every behaviour is the unchanged single-session `TowerSession`.

**CPU-qualified only; not production-qualified.** Measured figures:
`evidence/R11/RESULTS.md` (R10: `evidence/R10/RESULTS.md`). Context storage:
`CONTEXT_STORAGE.md`.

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

c = runtime.fork(b)                                # continue from b; context blocks are shared
runtime.settle()                                   # after creating drones: cyclic GC skips them
runtime.synchronize()                              # tally deferred expert accounting when idle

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
| `fork` | a new drone from an idle drone's state and context (segmented storage) |
| `propose(..., deadline_us=)` and the other submissions | an optional deadline (order `'deadline'`; misses counted) |
| `warm_up`, `settle`, `synchronize` | one-time calibrations now; freeze the heap after creation; tally accounting |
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
| `order='rotate'` (default) / `'oldest'` / `'deadline'` | key rotation, oldest-first or earliest deadline; bulk work (ingest, recurrence hops) never runs back to back while interactive work is ready |
| `interactive_per_bulk=2` | while both are ready, at most this many interactive dispatches pass before one bulk dispatch (recurrences finish in arrival order) |
| `split_hops=True` (default) | a recurrence hop is two operations (retrieval, then interpretation) in one queue, so interactive work waits for at most one |
| `latency_budget_us=0` (default) | > 0: each key's batch limit adapts so one dispatch stays near it, unless the key is backlogged |
| `context='segmented'` (default) / `'contiguous'` | shared blocks with private appends, or the corrected contiguous carrier (reference) |
| `encoding_cache_bytes` (32 MiB) / `fused_hops=True` | recurrence: reuse candidate encodings; the fused single-block read (both bit-exact) |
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

`evidence/R11/RUNTIME_OWNERSHIP.json` classifies every item and measures bytes
(`evidence/R10/RUNTIME_OWNERSHIP.json` for the R10 runtime).

| Held by | Items |
|---|---|
| tower (shared by all) | parameters, operator tables, kernel graphs |
| shared by content | page and key blocks, cue directories, address-bank chunks, lexical posting groups |
| runtime (bounded) | encoding cache arenas, admitted-prefix states, deferred accounting records, queues |
| drone | ERSA cells and tails, hidden state, lexical history, recent bytes, counters, block chain, appended blocks and segments, temporal channel subscription |
| operation | ticket, pending logits, evidence product, recurrence state, query |

There is no random state: decisions are deterministic, and sampling, if any, is
the caller's (pass `byte=` to `act`, or use `propose` and `commit`).

## Exactness

A batched or split computation of the canonical code is not bit-identical on
CPU: MKL picks its kernels and thread ranges by size, and element-wise ops
vectorize different elements. Every path the runtime takes is either the
reference's own computation or one verified identical on this host:
`swarm.exact.RowExact` (batched rows), `ExactProduct` (segmented bank scoring,
calibrated per thread count), the encoding cache (only for batch sizes calibrated
identical; 1 and 2 intra-op threads on this host), the fused read (identical
operations on identical layouts). `self_check` refuses exact mode where row-exact
batching fails. Results depend on the intra-op thread count, as the predecessor's
do, so requalify on any new host.

Multi-byte observation chunks and evidence-recurrence hops run one drone at a
time (no batched form is bit-exact). Single-byte ERSA steps run as traced graphs
of the predecessor's exact specialization; the decision is traced while no
expert is active.

## Relational execution (R12)

`relational.swarm.RelationalSwarmRuntime` adds the `'relational'` policy and the
`deliberate` and `observe_relational` requests; every other request runs as
above. A relational pass is a program of `relational-orient`, `relational-hop`
(one per retrieval) and `relational-act` operations with the resident reads and
publications between them, so drones at different depths batch whenever their
next operation matches. A drone's register, geometry readout and pending
stimulus are its own; the faculty substrates are one copy in the tower. Every
matrix product of these kernels is a batched product per item, for one drone as
for many, which keeps batched execution equal to single-drone execution bit for
bit (`q12_swarm`). Scaling: `evidence/R12/relational_swarm_execution.json`.
Design: `RELATIONAL.md`.

## Relational state evolution (R13)

`runtime.evolve(drone, reflect=...)` runs a drone's pending internal transition
(`relational-latent`, batched across drones like the other relational kernels)
and, with `reflect`, one relational pass from the evolved orientation: nothing is
committed. The transition runs before the drone's next byte if it was not asked
for, with the same state bit for bit. The relational kernels run as TorchScript
traces inside the exact mode unless `graph='eager'`. A drone additionally owns a
pending transition payload (128 floats), an operand register (16 bytes) and the
position bookkeeping that limits evolution to one transition and one reflection
per position; the operand query cache is one LRU-bounded table per tower.
Qualification: `q13_extension`, `q13_evolution`. Scaling:
`evidence/R13/relational_swarm_qualification.json`: 1,024 resident drones, the trained adaptive policy peaks
at 2,775 actions/s at 256 active drones (4 threads), one parameter copy, about 54 KB marginal idle RSS per
drone. Beyond 256 active drones the extra ones queue.

## Explicit memory (R14)

`relational.memory_swarm.MemorySwarmRuntime` serves drones with `RelationalConfig.memory`: one tower and one
controller, per-drone ERSA state, revisions and pending read. Byte commits advance in the shared batched ERSA step;
the controller is evaluated for ready drones together with exact per-item arithmetic (`relational-memory`), and the
explicit-memory operator calls of ready drones run in one batch per kind (`relational-memory_apply`,
`relational-memory_read`) without waiting for drones at other stages; each drone validates and commits its own
operations. Override-policy commits are serial. Swarm and single sessions agree bit for bit
(`q14_memory_contracts`). No drone materializes a second matrix or a shared memory bank. Scaling:
`evidence/R14/swarm_conservation.json`; retirement: `evidence/R14/retirement_memory.json`.

## Context memory

Contexts are persistent segmented structures (`CONTEXT_STORAGE.md`): identical
or overlapping admissions share blocks, directories, bank chunks and postings; an
append costs the appended pages' derived rows (about 2.9 KB for 64 bytes with an
address bank, at any context length) and never copies the shared prefix; fork
shares everything; eviction copies nothing; retirement is reclaimed by reference
counting. Address banks (about 1 KB per page) are built at first use, append or
eviction.

The predecessor carrier's `seal()` defect is corrected in the successor
(`evidence/R11/seal_correction.json`): after a seal every read is correct; this
is the one authorized divergence from R10 outputs.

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

- CPU only; CUDA execution is unverified (`qualification/suites/q11_device.py`,
  `tools/device_entry.py`: BLOCKED without a GPU).
- One drone's core byte at one thread is about 0.7 to 0.8 ms p50 and 0.8 to
  1.4 ms p99, depending on the host's state; the full Tower's direct byte is
  about 1.2 ms (`evidence/R11/ersa_specialization.json`).
- Evidence recurrence at one thread is about 1.7x faster than R10 at 128 pages,
  1.3x at 1,024, about equal at 8,192 and about 10% slower at 32,768 (where the
  encoding cache pauses and the split bank product costs more than a contiguous
  one); at four threads the cache cannot be used and the difference is mostly
  within noise. The 2x target is not met.
- Open-loop homogeneous p99 at half the sustainable capacity is about 4 to 6 ms
  in the median run (single runs 4.3 to 7.7 ms): a 5 ms target is not reliably
  met. Sustainable open-loop capacity is below closed-loop capacity. Cyclic-GC
  generation-2 pauses reach p99 when the client keeps many request objects
  alive; `settle()` or `freeze_heap=True` shortens them.
- While direct requests keep arriving, recurrences complete about 20% fewer per
  second than in R10 (the interactive share), in exchange for a direct p99 of
  about 20 ms instead of over 900 ms.
- Pages whose first 24 bytes agree have equal keys: which of them is selected
  depends on the admission history, as in the predecessor.
- A tight `latency_budget_us` near capacity can raise p99 instead of lowering it.
- With experts active, the decision runs eagerly and observations go through the
  reference session path one drone at a time.
- Concurrent multi-threaded execution is exact but several times slower than
  serial (`COMPONENT_SHARING_MATRIX.json`), so one executor serves every drone.
- Shared tower diagnostics (expert usage tallies, PLE report) are process
  totals; computation shared between drones is counted once.

## Reproduce

`environment/setup_env.sh` pins Python and torch. Suites and benchmarks use
fixed seeds (40001) and record their configuration, environment and git commit
in each JSON receipt.

## Commands

```bash
python -B qualification/run_all.py                   # every suite (q11_*: R11)
python -B tools/conservation_study.py                # outputs against the R10 commit
python -B tools/segmented_differential.py            # segmented against contiguous storage
python -B tools/segmented_study.py                   # divergence memory and latency
python -B tools/divergent_scaling.py                 # swarms over long contexts
python -B tools/recurrence_study.py                  # APRA recurrence against R10
python -B tools/ersa_study.py                        # ERSA step and complete bytes
python -B tools/expert_study.py                      # expert and accounting overhead
python -B tools/scheduler_study.py                   # open-loop, mixed routes, overload
python -B tools/allocation_study.py                  # footprint, allocation, churn, tails
python -B tools/device_entry.py                      # accelerator entry points
python -B tools/r11_report.py                        # render evidence/R11/RESULTS.md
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
