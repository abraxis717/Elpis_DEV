# R18 negative results

Kept in full. Numbers are joint accuracy unless stated; confirmation seeds are 40001 / 7 / 123.

## Learned capability

* No mechanism is established. Every arm, `ct` included, fails R16's faculty, depth and composition gates and the
  restated R18 targets (the one seed that passes a gate is `scratch_combined` 123, on depth), and loses protected
  cells (`CAPABILITY_GATES.json`).
* SI: no SI arm beats `ct`, `dense_matched` or `compute_matched` on its target cells on every seed. `combined` macro
  0.694 equals `ct`. In the continuation arms removing SI lowers no predeclared target by more than 0.012; it raises
  `tchain_d8` by up to 0.80.
* The screen's SI gains on `works` and `lives` (seed 1: 0.86 / 0.76 against 0.22 / 0.51) do not carry over: `lives`
  does not replicate, and the `works` margin on seeds 40001 and 7 survives removing SI and reverses on 123.
* From scratch (`scratch_combined`) SI is causally used but the model is below the parent: test 0.643 against 0.687,
  sealed 0.244 against 0.301; long counted and chase chains are lost on seed 40001.
* Destination queries: all seven destinations read the tokens identically.
* The R17 factored stopping reference outperforms every R18 arm on the test suite (0.768 against 0.709), so no R18
  mechanism earns its cost; it loses register chains (`register_chase` 0.00/0.00/0.59) and 11, 12 and 4 protected
  cells.
* Removing depth attention, history, recurrence, pair dispatch or faculty attention from the screen checkpoints
  changes almost nothing (at most 0.01, `ABLATIONS.json`).
* Screen only (seed 1), none advanced: dense controller 0.805, faculty attention 0.807, depth attention 0.813,
  history attention 0.813, recurrence 2 and 4 0.795 and 0.807, pair dispatch 0.799, transient state 0.803, fixed
  core 0.770, against `ct` 0.812.
* Selective learning 0.740 (SI 0.774); with decision preservation 0.746 (0.780). Delayed credit does not help
  (0.756 without it).
* Additive sufficiency: advancement on `owner` not causal; removal raises `tchain_d16` (0.69 to 1.00 in the screen,
  0.01 to 0.38 and 0.05 to 0.21 in confirmation).
* Identity: beats `ct` on fresh cells but loses protected cells; `equal_fresh` stays at 0.14-0.29.
* `relation_reversed` 0.00 and `tchain_loop` 0.00-0.01 in every arm and the parent; `unresolved_loop` 0.45-0.59.
* APRA refinement repeated 2-16 times: no usable depth gain (depth 16 at 0.21 or below), accumulation damaged from 8.

## Defects found and fixed during the programme

* The SI state was not normalized (first screens of 14 SI arms discarded, `PROTOCOL_AMENDMENT_2.md`).
* The capacity table built sizes B to E with one application, so only their first block would have run; no trained
  arm used them.
* The runtime tool reported SI transformations per byte from a field the packed executor never fills (always 0);
  replaced by a counted value.
* The gate tool omitted the protected-cell half of the predeclared claim rule (`PROTOCOL_AMENDMENT_4.md`).

## Not run

* Representation preservation by balanced replay, stable publication projections, separate representation
  subspaces, a lower learning rate for shared SI and local adapter calibration.
* Learned (adaptive) halting inside SI's recurrence and per-component attention keys: built, never trained.
* Temporal and geometric SI tokens: BLOCKED (no live source).
* CUDA and the target GPU: BLOCKED (no device).
* Capacity E (58 M parameters) exceeds the 50 M test ceiling: constructed and checked with one forward and backward
  pass only; B to D likewise untrained.
