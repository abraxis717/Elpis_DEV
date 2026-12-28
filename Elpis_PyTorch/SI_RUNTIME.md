# SI at run time (R18)

## Where it runs

`native/engine.py` calls SI at one point of every engaged event, between the publications and the router, so
training, `NativeSession`, `NativeSwarm` and `PackedNativeSwarm` execute the same code. An unengaged position is
answered by the R13 direct path and never reaches SI.

```
direct path (R13, every byte) ──────────────────────────────────────────────► logits
native perception ─► engage? ─ no ──────────────────────────────────────────► (direct answer stands)
                        │ yes
                        ▼
   event loop:  publications ─► SI control ─► decide ─► query | store | revise | refine | finish
                                   ▲                        │
                                   └──────── publish ◄──────┘
```

## State and exactness

- A persisting SI's state is stored per session/slot, accepted only on commit, dropped on context replacement and
  retirement, and never shared (`STATE_LIFETIMES.json`). A retried `prepare` recomputes the same action.
- With nothing attached, every output is identical to `main` (1,092 compared items). With untrained modules the
  decisions and bytes are the same; a persisting SI runs a session's positions in order, which changes batch shapes
  and moves logits by at most 1.2e-6.
- Session against packed execution with persisting SI and every option: bit-identical (`q18_si` runtime group).
- SI's carried state is final-normalized, so it stays bounded however long a session runs.

## Shared orientation

`NativeSession(..., share_orientation=True)` reuses the direct path's ERSA step in native perception (same frozen
recurrence, same input, identical state). A temporal publication conditions only native, so it ends the sharing and
native keeps its own copy from then on. Off by default; refused when the direct path stimulates ERSA (a relational
extension). The swarms still run both steps.

## Measured cost (CPU, one thread, seed 40001)

`off` is the parent, `inactive` the combined modules attached and removed at run time, `active` attached untrained
(same decisions and bytes, every computation run), `trained` the combined checkpoint and `identity` the identity
arm. Intel Xeon 2.10 GHz (4 cores), torch 2.8.0, float32; idle machine. Single drone, packed executor, complete byte
p50 / p99 in ms:

| workload | off | inactive | active | trained | identity |
|---|---|---|---|---|---|
| direct (no retrieval) | 3.94 / 5.6 | 3.89 / 4.2 | 3.97 / 4.4 | 4.07 / 9.9 | 3.73 / 4.0 |
| one read | 3.97 / 11.9 | 4.07 / 10.7 | 4.11 / 14.8 | 4.13 / 15.2 | 3.84 / 10.8 |
| four hops | 4.50 / 19.6 | 4.31 / 18.8 | 4.61 / 30.7 | 4.48 / 30.0 | 4.25 / 22.2 |
| eight hops | 4.57 / 30.0 | 4.67 / 30.7 | 4.77 / 49.6 | 4.59 / 48.6 | 4.50 / 36.9 |
| mixed | 4.02 / 11.0 | 4.02 / 10.3 | 4.12 / 15.2 | 4.02 / 14.2 | 3.85 / 11.0 |

The sub-millisecond target is **not met** (it was not met by the parent either). SI barely moves the median (most
bytes are answered directly) and raises the tail: 70 of 300 mixed bytes take over 10 ms with the combined modules
against 36 without, and eight-hop p99 goes from 30 to 49 ms. No execution step exceeded one second.

One SI control evaluation costs 0.67 ms (controller with GRU) or 1.09 ms (destination queries with faculty
attention, 0.32 ms of it attention), and there are 0.7 evaluations per byte for one drone, 1.27 at 64. Per call:
HARP keys 0.47-0.50 ms and ranking 0.21 ms, ERSA 0.47 ms (direct path) and 0.99 ms (native perception), APRA
0.32 ms, decode 0.13 ms.

Swarm throughput on the mixed workload, bytes per second:

| drones | off | inactive | active | trained | identity |
|---|---|---|---|---|---|
| 1 | 185 | 185 | 154 | 160 | 188 |
| 8 | 384 | 323 | 276 | 289 | 347 |
| 64 | 1022 | 1163 | 950 | 942 | 1072 |
| 256 | 1384 | 1423 | 1267 | 1266 | 1334 |
| 1024 | 1488 | 1572 | 1343 | 1433 | 1526 |

`inactive` runs exactly the computation of `off`, so differences between those two columns (up to 16 % in a cell)
are the noise of these short runs. 1,024 drones completed in every configuration; reference and packed execution
were bit-identical in control and logits (640 bytes each). Per drone: 265 bytes of SI state, 39,084 bytes of private
tensors against 38,554 without SI; weights 6.24 MB against 5.51 MB.

Reusing the direct path's ERSA step lowers single-session byte time from about 5.9 to 4.9 ms with identical outputs
(three repeats per configuration; one separate-path run for `active` read 9.4 ms and is kept in `LATENCY.json`).

## Devices

CPU only. CUDA is BLOCKED (no device in this environment); nothing here qualifies the RTX PRO 4000 target.
Files: `LATENCY.json`, `MEMORY.json`, `SWARM.json`, `BASELINE_RUNTIME.json` (`tools/r18_runtime.py`, then
`tools/r18_report.py runtime`).

```bash
python -B tools/r18_runtime.py matrix off,inactive:combined,active:combined,trained:combined,trained:identity 40001 \
  --cache DIR --r13 DIR --base DIR --out DIR
```

```bash
python -B tools/r18_runtime.py report DIR --out LATENCY.json
```
