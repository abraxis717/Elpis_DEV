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
