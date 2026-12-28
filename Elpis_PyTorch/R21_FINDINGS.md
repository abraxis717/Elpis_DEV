# R21 findings

`ELPIS_SCALABLE_COMPONENT_NATIVE_ARCHITECTURE_R21`. Protocol and seed sets: `evidence/R21/PROTOCOL.md`. Design:
`SCALABLE_ARCHITECTURE.md`, `PARAMETER_BANKS.md`, `MODEL_FACTORY.md`, `TRAINING_GUIDE.md`, `OUROBOROS_TRAINING.md`,
`MODEL_GROWTH.md`.

## Scalable substrate and harness

* One factory and planner for any total (or trainable) parameter target; the four presets resolve to within 0.025% of
  200M / 500M / 1B / 4B with 10.8-88.9 M parameters active per event (`evidence/R21/PRESETS.json`). Counts agree
  analytically, on the meta device and (small sizes) as built.
* Component-local sparse experts around the unchanged R20 interface; a new model computes exactly what its interface
  computes; unrouted experts stay bit-identical under a warmed optimizer.
* A byte-corpus harness with curriculum, exact resume, checkpoints, generation, growth, memory planning and command
  line; qualified by `q21_scale`. No large model has been trained; CUDA has not been run.
* 4B does not fit on one 24 GiB card with this implementation (34-67 GiB estimated); it needs expert residency or
  larger hardware.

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

## Corrections (R21 recipe, `tools/r21_train.py`)

1. **Identity redraw** (training only): in half of the batches the learned adapters see identity bytes' embedding rows
   redrawn at random; frozen components see the real ones.
2. **`register_lives`**: keep an item shown at byte 0, later ask where its owner lives (recall, then a two-hop relation
   query). The held-out single-key chains are still never sampled.
3. **Lookahead** (`R20Config.lookahead`, off for R20): the keep decision also sees the payload byte that would remain.

APRA, Decide and Act are otherwise unchanged. Results: below.
