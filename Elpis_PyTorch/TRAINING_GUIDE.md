# Training guide (R21)

## Quick start

```bash
./train_elpis_200m.sh --dataset /data/corpus --output-dir /data/runs/200m
./train_elpis.sh --target-params 750M --dataset /data/corpus --output-dir /data/runs/750m
./train_elpis_1b.sh --plan-only --hardware ouroboros          # resolve and estimate, allocate nothing
```

The scripts call `python -m elpis_unified.scale.train` (use `PYTHON=` to pick an interpreter). The resolved
configuration, memory estimate and feasibility are printed before anything large is allocated; an infeasible request
exits with code 2 and the reason. `--dry-run` also builds the meta model and reads the corpus.

Useful flags: `--preset` / `--target-params` / `--target-trainable-params`; `--allocation-policy`,
`--allocation-config`, `--active-params`, `--experts-per-event`, `--context-length`; `--device`, `--precision`,
`--optimizer adamw|adamw-host|adafactor`, `--optimizer-offload`, `--activation-checkpointing`, `--microbatch`,
`--length`, `--gradient-accumulation`, `--budget` (events per byte); `--steps-scale`, `--stages`, `--max-steps`,
`--save-every`, `--keep`, `--resume [PATH]`, `--warm-start CHECKPOINT`, `--native train|none|PATH`, `--seed`, `--lr`.

## Data

* A file or directory: every text file is one document (`.txt .md .rst` and common source suffixes; hidden paths
  skipped); `.jsonl`/`.jsonl.gz` holds one document per line in `--text-field`.
* Encoding: raw bytes; NUL (the model's "absent" marker) becomes `0x1A`.
* Sessions: a document is a session; orientation, context, memory and objective reset at its boundary.
* Sequences: `--length` bytes per chunk and `--microbatch` parallel streams; targets are the next byte of the same
  document; padding is masked; each position sees its four visible bytes.
* Context admission: the preceding chunk of the document becomes the resident HARP pages (byte pair -> what followed,
  most recent first). Nothing from the future or from other documents is admitted. Generation admits the prompt once
  and never re-reads it (no prefill during generation).
* Carried between bytes: orientation state, SI context, ERSA delta memory, the last retained commitment and the
  persistent objective; SI's per-event state starts afresh each byte, as in the R20 session.
* Validation: documents are held out by a hash of their path (`--validation-fraction`); every file is recorded with its
  SHA-256 in the manifest.

## Curriculum

| stage | what | optimizer updates (x `--steps-scale`) |
|---|---|---|
| s0_native | stage 0: the frozen R13 reference is trained (or `--native PATH`), then only read | — |
| s1_interfaces | structured: single interfaces (R20's list) | 2,000 |
| s2_pairs | structured: pairs, and the R13 memory, direct and chain families | 2,000 |
| s3_binding | structured: relational binding and composition (R20's two lists) | 2,000 |
| s4_autonomy | structured: recovery and persistence, counting to depth 16 | 2,000 |
| s5_corpus | bytes of the corpus; the prior fades from 1 to 0 | 20,000 |
| s6_joint | corpus alternating with every structured family (retention) | 5,000 |
| s7_efficiency | corpus with one fewer event per byte, low learning rate | 2,000 |

One optimizer for all stages; each finished stage leaves a checkpoint; `--stages` selects a subset. A step is one
optimizer update: a structured batch, or `--gradient-accumulation` corpus microbatches. Every update starts from clean
gradients and uses its stage's learning rate (q21 checks both). These counts are starting values, not tuned results:
no large model has been trained.

The structured stages draw on R20's own family lists, so every family R20 trained is covered (q21 checks it and that
each trains); the held-out register chains stay out. These are starting values: the curriculum has not been run at full
length.

## How each part gets credit

* Byte loss, differentiable: Act bank and experts, the SI context, anything feeding a soft pointer weight or a computed
  latent (including Decide through APRA when a refinement precedes the answer).
* Operation and operand choices: a fading prior (read the resident pages under the visible byte pair, then answer);
  REINFORCE on the byte loss with a running baseline and an event cost, over sampled operations and operand choices.
* Routers: straight-through selected weights plus the balance term.
* Status predictions of retrieved records: supervised by the record itself.

Limit: the multi-byte objective, commitment and persistence heads only occur in the structured stages.

## Checkpoints and resume

`OUTPUT_DIR/checkpoints/step-*` hold sharded tensors (2 GB shards, SHA-256 per shard, views cloned), optimizer state,
stream position, generators, orientation and context caches and the structured trainer's position; written beside and
renamed (atomic), `--keep` retained. `--resume` continues exactly (q21 checks identical losses and weights, also when
stopped inside the joint stage). Weights stay local; do not publish them.

## Outputs

`config.json` (resolved plan and estimate), `corpus.jsonl` / `structured.jsonl` (per-step losses), `latest.json`,
`report.json` (validation bits per byte on held-out documents and a sample). `qualified` is always false: a run is not
a qualification.
