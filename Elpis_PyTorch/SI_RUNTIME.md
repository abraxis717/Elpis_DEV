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

## Devices and latency

Measured on CPU only: `LATENCY.json`, `MEMORY.json`, `SWARM.json` (`tools/r18_runtime.py`). CUDA is BLOCKED (no
device in this environment); nothing here qualifies the RTX PRO 4000 target.

```bash
python -B tools/r18_runtime.py matrix off,inactive:combined,active:combined,trained:combined,trained:identity 40001 \
  --cache DIR --r13 DIR --base DIR --out DIR
```

```bash
python -B tools/r18_runtime.py report DIR --out LATENCY.json
```

`off` is the parent; `active:ARM` attaches the arm's modules untrained (same decisions as `off`, every computation
run) and so measures SI's overhead alone; `trained:ARM` runs the trained checkpoint.
