# R21 findings

`ELPIS_SCALABLE_COMPONENT_NATIVE_ARCHITECTURE_R21`. Protocol and seed sets: `evidence/R21/PROTOCOL.md`. Design:
`SCALABLE_ARCHITECTURE.md`, `PARAMETER_BANKS.md`, `MODEL_FACTORY.md`, `TRAINING_GUIDE.md`, `OUROBOROS_TRAINING.md`,
`MODEL_GROWTH.md`.

## Scalable substrate and harness

* One factory and planner for any total (or trainable) parameter target; the four presets resolve to within 0.025% of
  200M / 500M / 1B / 4B with 12.8-114 M parameters active per event (`evidence/R21/PRESETS.json`). Counts agree
  analytically, on the meta device and (small sizes) as built.
* Component-local sparse experts around the unchanged R20 interface; a new model computes exactly what its interface
  computes; unrouted experts stay bit-identical under a warmed optimizer.
* A byte-corpus harness with curriculum, exact resume, checkpoints, generation, growth, memory planning and command
  line; qualified by `q21_scale`. No large model has been trained; CUDA has not been run.
* 4B does not fit on one 24 GiB card with this implementation (34-67 GiB estimated); it needs expert residency or
  larger hardware.
* Routing default (declared before measuring: top-1 unless top-2 is better by more than 0.01): on the 2M sparse model
  around the R20 candidate, top-2 scores 0.907 against 0.872 for top-1 over development seeds 40001 and 123 (0.886
  against 0.856 under the replaced balance term; `evidence/R21/ROUTING.json`), so presets execute two experts per bank
  and event. The R20 candidate itself screens at 0.938 / 0.833 on those seeds and no control gave it the same extra
  stage, so no gain from the sparse substrate is claimed.

All presets are within the sparse-first active targets (13.8 / 25.9 / 47.5 / 114 M per event against 20 / 35 / 60 /
150 M).

## Harness faults found in review and fixed before delivery

Each now has a `q21_scale` check, and the training harness had not been used for any reported capability figure.

* A structured step left its gradients on the shared parameters and the next corpus update applied them again (every
  update of the joint stage); structured steps also ran at the base learning rate instead of their stage's.
* Resume did not restore the structured trainer's step and generators, and accepted frozen components other than the
  checkpoint's.
* The curriculum trained 25 of R20's 48 families: memory, computation and larger-comparison families were missing, so
  the protected memory capabilities and multi-operand computation would never have been taught.
* `--precision fp16` did not train (gradients overflow even at a loss scale of 1); it is no longer offered.

## Smoke run and gradient coverage

* `train_elpis_200m.sh` ran the whole curriculum at 1/1000 length on the CPU (stage 0's reference cached), stopped
  after 10 steps and resumed to the end: validation 5.42 bits/byte (uniform is 8), checkpoints 1.8 GiB
  (`evidence/R21/SMOKE_200M.json`). 99 experts were never routed (126 under the replaced balance term); routing
  utilization over real training is unmeasured.
* One 200M corpus update changes 63-65 M of the 199 M trainable parameters; unrouted experts stay put.
* Over 8 updates per stage on a 5M model, every expert and every SI, Observe and Orient parameter gets a gradient.
  `decide.result` never does (`combine` is only legal with the compute head in Decide); `act.commit` is reached only by
  the `again` / `compare_prev` families, which that short pass did not draw (`evidence/R21/COVERAGE.json`).

## Latency and memory (`tools/r21_perf.py`, `evidence/R21/PERFORMANCE.json`)

Untrained weights, scripted operations, one CPU thread; CUDA not run. `dev` is R20's interface in this runtime.

| per byte, p50 ms (p99) | dev (1.48 M) | 5 M | 200 M | 500 M |
|---|---|---|---|---|
| direct byte | 9.0 (9.9) | 11.6 (12.0) | 20.2 (29.2) | 29.2 (31.3) |
| one read | 17.0 | 22.7 | 37.3 | 50.4 |
| two reads | 25.4 | 30.2 | 54.1 | 72.4 |
| multi-component (6 events) | 42.8 | 52.0 | 94.4 | 125 |
| depth 16 (17 events) | 141 | 173 | 292 | 365 |
| experts run / built, direct byte | 2 / 5 | 5 / 29 | 5 / 170 | 6 / 159 |
| trainable parameters executed, direct byte | 0.35 M | 1.36 M | 15.5 M | 36.4 M |

* The 1 ms direct-byte target is not met on CPU (9-29 ms); no byte takes 1 s.
* Teacher-forced corpus evaluation (16-byte chunks) reaches 896 / 2,789 / 3,358 bytes/s at 1 / 8 / 32 streams for
  `dev`, 54 / 89 / 91 for 200 M and 37 / 75 / 75 for 500 M.
* Per stream: persistent state 28 KB (`dev`), 62 KB (200 M), 112 KB (500 M) - orientation, ERSA bank and commitment,
  context cache; transaction tensors 21-31 KB; peak temporaries 74-819 KB.
* **The packed expert path gives no speedup on CPU.** `reference` already multiplies all rows of an expert together;
  `packed` additionally stacks the selected experts' weights and copies them on every call, and runs at 0.10-0.43x at
  one row and 0.13-0.32x at 8-512 rows with equal outputs (`tools/r21_packing.py`, `evidence/R21/PACKING.json`).
  `reference` is the default everywhere; the packed path is unmeasured on CUDA.

## Blind confirmation of the frozen R20 recipe (seeds 1009 / 2027 / 3001)

Trained with R20's unmodified tree after this protocol was written; `evidence/R21/BLIND_CONFIRMATION.json`.

| | 1009 | 2027 | 3001 | floor |
|---|---|---|---|---|
| mean joint, 118 entries (R19 on the same seed) | 0.755 (0.616) | 0.792 (0.680) | 0.829 (0.713) | |
| sealed split (R19) | 0.547 (0.348) | 0.673 (0.456) | 0.653 (0.555) | |
| operand selection | 0.79 | 0.83 | 0.87 | 0.95 |
| first key / second key given first | 0.83 / 0.94 | 0.84 / 0.98 | 0.92 / 0.96 | 0.95 |
| unfamiliar identities | 0.53 | 0.52 | 0.57 | 0.85 |
| held-out register chain | 0.00 | 1.00 | 0.00 | 0.85 |
| relational composition | 0.92 | 0.95 | 1.00 | 0.85 |
| multi-operand computation | 0.86 | 0.85 | 0.88 | 0.90 |
| lookup / two-hop (identical in R19: the R13 direct byte) | 0.82 / 0.91 | 0.85 / 0.92 | 0.97 / 0.99 | 0.95 |
| irrelevant-edit invariance | 0.99 | 0.97 | 0.99 | 0.98 |
| third letter of a three-letter answer | 0.05 | 0.00 | 0.00 | |
| protected cells lost against R19 | 10 (chase depths) | 1 (`equal`) | 0 | 0 |
| counted depth 8 / 16 before depth-16 training (extrapolation) | 0.00 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 | |

Passing on every seed: terminal depths 4 / 8 / 16, counted depths 8 and 16 (trained), register retention, delayed
recall, temporal credit, revision, missing support. **R20's gain over R19 replicates on new seeds; its dev-seed passes
for protected cells, lookup and two-hop do not.** Recovery from an injected wrong key is 0.21-0.35. Removing APRA costs
0.04-0.11 mean joint, ERSA 0.03-0.11, HARP 0.74-0.83; supplying native keys recovers up to 0.09, so keys remain the
largest error.

## Diagnoses (development split)

### APRA (`tools/r21_apra_audit.py`, `evidence/R21/APRA_AUDIT.json`)

Frozen APRA between a learned stimulation and interpretation, held-out operand pairs:

| task | gold evidence, nothing learned | stimulation only | interpretation only | both | feed-forward head | same parameters, no APRA |
|---|---|---|---|---|---|---|
| comparison | 0.00 | 0.98 | 0.93 | 0.98 | 0.97 | 0.96 |
| equality | 0.00 | 0.91 | 0.96 | 0.98 | 0.94 | 0.94 |
| conditional / refinement / revision | 0.00 | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 |
| accumulation / difference (mod 16) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00-0.03 | 0.00 |
| three-step accumulation | 0.00 | 0.07 | 0.07 | 0.06 | 0.06 | 0.07 |

APRA passes no supplied byte through to Decode. Inside the learned interface removing it destroys the result (the
interface was trained through it), but the parameter-matched arms without it do as well or better: **no controlled task
shows a capability that needs APRA**, and no arm (APRA included) generalizes modular arithmetic. No transformation is
moved from Act to Decide on this evidence; R20's compute head stays in Act (93% of Act's parameters, 43% of R20's).

### Register chains (`tools/r21_chain_audit.py`)

A node shown at byte 0, asked for later: on the failing seeds the SI stores and recalls the node and builds the first key
correctly; **the second hop after the recall is wrong** (R20 seeds 123 / 7: 437 and 262 failures, all at the second or
third hop except one). The wrong key mixes a segment of the new record with a segment from the recalled node or the
marker. It is not an ERSA-to-HARP translation failure.

### Third letter (`tools/r21_spell_audit.py`)

The first and second letters are right; **the objective is dropped after the second letter** (dev seeds 7 and 123 keep
it almost never, 40001 in 109 of 177). The keep decision could not see whether a letter remains.

## Corrections tried (development split; `tools/r21_train.py`, `evidence/R21/SCREENING.json`)

Adoption rule: the targeted capability improves and no screen entry falls by more than 0.05 on any screened seed.

| change | seed | targeted effect | what fell | decision |
|---|---|---|---|---|
| identity redraw: adapters see identity embeddings redrawn in half of the batches | 40001 | fresh-identity entries 0.55-0.88 → 1.00 | `works` 1.00 → 0.35, chases, third letter 0.62 → 0 | rejected |
| `register_lives` family + embedding lookahead on the keep decision | 40001 | — | held-out register chains 1.00 → 0.04 | rejected |
| same | 123 | chains still 0, third letter still 0 | `owned` 0.71 → 0.27 | rejected |
| presence-flag lookahead, one continuation stage from the R20 candidate | 123 | third letter 0 → 0.87 / 0.70 | nothing | |
| same | 40001 | third letter after an interruption 0.65 → 0.22 | register chains 1.00 → 0.53 / 0.77 | rejected |

**No correction is adopted: R21's learned recipe is R20's.** The options stay in the code, off by default
(`R20Config.lookahead`, `r21_train.py --redraw/--register/--init`). APRA, Decide and Act are unchanged. Because no new
recipe exists, confirmation set C (4099 / 5003 / 6007) has not been evaluated and stays reserved.
