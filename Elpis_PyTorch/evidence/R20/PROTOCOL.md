# R20 protocol (written before any R20 training run beyond single-family overfit checks)

Programme `ELPIS_RELATIONAL_BINDING_AND_GROUNDING_R20`. Predecessor R19 `cd3f5b3`. Seeds 40001, 7, 123, each
judged on its own. R13 stays the selected configuration whatever R20 measures, unless every required gate passes.

## Hypotheses (from R20A and the R19 failure records)

| # | observed failure (R19) | proposed change | expected causal effect | control |
|---|---|---|---|---|
| H1 | keys wrong: identity right, relation segment wrong when the filler format changes (`lives`, `works`, `walk`) | vary filler alphabets and identities in training; conditioned second segment | relation segment follows the request marker, not the filler | filler-pair assay; R19 |
| H2 | unfamiliar identities answered directly (`*_fresh`) | rename identities across 93 bytes; exact identity relations instead of byte-specific cues | engagement independent of the identity bytes | unseen/fresh entries; R19 |
| H3 | held-out register chain: the second key is not the retrieved value | relational publications (first/last key, unresolved), successive reads conditioned on them; register-derived training (`recx`) | second read follows the retrieved record | second-key accuracy; arm without them |
| H4 | arithmetic computed by Act's MLP fails to compose (`sum`, `three`, `join`) | transformation owned by Decide through APRA, result published and reusable | multi-operand computation; APRA becomes causal | `act_compute` arm; APRA removal |
| H5 | counted chains beyond depth 4 | learned count interpretation trained independently, compared with progress | stopping follows the stated count | regime B vs R19 (regime A); regime C |
| H6 | a missed read is final | bounded recovery (at most 3 missed reads), missed identities as features | recoverable misses recovered, absent ones unresolved | `altrel`, `fallback`, injected wrong keys |
| H7 | nothing but ERSA and the commitment survives a byte | persistent objective with explicit keep/complete, read as a recall source | multi-byte answers without re-asking | `spell`; no-objective ablation |

## Configurations

* **R19** unchanged (reference). **R20** (`R20Config()`): all of the above with exact identity, conditioned
  construction and reads, independent pairs, `compute='decide'`.
* Screening arms (seed 40001, scale 0.4 = 2400 steps, warm start): `exact_only` (B), `conditioned_key` (C),
  `conditioned_reads` (D), `joint_pairs` (E), `combined` (F), `act_compute` (R19's compute head, arm 2 of §16).
  Selection: mean of (screen-suite mean joint, screen OPERAND_SELECTION, R20 assay mean joint), dev split; within
  0.01 of the best, the arm with fewer mechanisms. `r20` itself is screened too.
* Confirmation: the selected configuration, 6000 steps from each seed's R19 checkpoint (stages in
  `dispatch/r20/train.py`); a fresh initialization on seed 40001 at 12000 steps (§18 comparison); regime C =
  600 further steps of counted chains to depth 16 from each confirmation checkpoint.
* Orient and SI capacity are not increased (no diagnosed Orient or SI representation bottleneck).

## Splits and assays

R16-R18 entries: development screen (`dev`), test (`test`, 118 entries) and sealed suites. R20 assays use their own
generator (`dispatch/r20/tasks.py`) with `dev` / `test` / `sealed` seeds. Training identities come from a 93-byte
pool that excludes the sealed `UNSEEN` and `FRESH` identities; training filler excludes `SEALED_FILLER`
(punctuation); relation-type legacy families never get digit filler in training. The held-out register-chain
generators are never sampled. Nothing is tuned on test or sealed results.

## Gates

Capabilities use R19's definitions (`tools/r19_report.py`, mean joint over the named entries) on the test split.

| gate | threshold | definition |
|---|---|---|
| LEGACY_POLICY_CALLS | 0 | autonomous R20 identical with legacy decision functions raising |
| FROZEN_INTEGRITY, CONDITIONAL_OPTIMIZER_ISOLATION, EXACTLY_ONCE, CHECKPOINT_RESUME | PASS | q20 suite and training digests |
| DIRECT | within 0.01 of R19, same seed | |
| LOOKUP, TWO_HOP | >= 0.95 | |
| TERMINAL_DEPTH_4 / 8 / 16 | >= 0.99 | trained to depth 4 (`tchain` stays at 4) |
| REGISTER_RETENTION, DELAYED_RECALL, TEMPORAL_CREDIT, REVISION | >= 0.98 | |
| OPERAND_SELECTION | >= 0.95 | mean over entries of queries right / needed |
| FIRST_KEY_ACCURACY | >= 0.95 | scored questions with >=1 program query: first executed key equals it |
| SECOND_KEY_GIVEN_CORRECT_FIRST | >= 0.95 | >=2 program queries and first right: second executed key equals it |
| HELDOUT_REGISTER_CHAIN | >= 0.85 | R19 REGISTER_CHAIN entries |
| UNSEEN_IDENTITIES, RELATIONAL_COMPOSITION | >= 0.85 | |
| MISSING_SUPPORT_UNRESOLVED | >= 0.95 | `correct` (reported unresolved) over R19's MISSING_EVIDENCE entries |
| IRRELEVANT_EDIT_INVARIANCE | >= 0.98 | scored questions with the same answer and outcome across filler-only pairs (assay) and across R16's irrelevant resident edits |
| MULTI_OPERAND_COMPUTATION | >= 0.90 | mean joint over equal, larger, sum, three, shared, join, accum_d2-d4 (test entries) and diff, order, pickby, cond, recx (assays) |
| COUNTED_DEPTH_8 / 16_TRAINED | >= 0.90 / 0.85 | regime C on cycle-24 counted chains (no coincidences): answer right, exactly the program's reads, committed by ACT |

Reported separately, not gates: counted extrapolation (regime B), sealed suites and sealed-filler assay, identity
renaming equivariance, recovery assay (injected wrong first key, second key and recall), multi-byte objectives,
latency. A mandatory capability failing is reported as failing; no aggregate replaces it.

## Intervention and ablation plan (§19)

Inference-time on the confirmed checkpoints: no exact identity, no conditioned construction, no relational
publications, no first-key publication, no objective, no recovery, no APRA result, exchanged operand identities,
exchanged relation representations, exchanged recurrent states, supplied first operand, second operand, native keys,
operations, stopping. A removal is read with its effect on unrelated families.

## Amendment 1 (after screening, before any confirmation training)

Screening (seed 40001, 2400 steps, development split) scored: act_compute 0.842, conditioned_reads 0.812, combined
0.801, joint_pairs 0.799, exact_only 0.788, r20 0.782, conditioned_key 0.758 (R19 0.591, which has no new-family
skills). Selected: **act_compute** (§16 arm 2: the R20 representation with R19's compute head in Act, 473,175
parameters, +9% on R19). Its compute head is warm-started while the Decide transformation starts from nothing, so at
this budget the screen favours it.

Two recipe defects found in the screening runs, fixed for every confirmation run:

1. The marker decoys (a request marker followed by filler, labelled direct) taught that a marker is followed by an
   operand only if the byte looks like a familiar identity: 15-18 of about 20 fresh-identity failures were answered
   directly. They are replaced by the `absent` family (a marker followed by an operand with no record: unresolved).
   A controlled 400-step continuation of the act_compute screen checkpoint moved tchain_fresh 0.52 -> 0.88,
   equal_fresh 0.45 -> 0.80 and select_fresh 0.50 -> 0.56 with no change in engagement on unscored positions.
2. `compare_prev` computed answers had no transformation plan in the decide arms (carried state 0.75 against 1.0);
   planned now. The selection is unaffected (under 0.005 on the score, margin 0.03).

Also confirmed at the full schedule, on seed 40001 only, as the §16 allocation comparison (arm 3, compact Act):
`conditioned_reads`, the best Decide-transformation arm under the same rule.

## Amendment 2 (after the first confirmation, before retraining)

The first confirmation (commit b3d8745; `CONFIRMATION_BEFORE_AMENDMENT_2.json`) failed protected cells that traced to
two defects in R20's episode generators, both contradictory labels on identical inputs (§12):

1. `fallback`'s request marker 0xB6 is the predecessor's `redirect` marker, so one request had two programs.
   `redirect` (R19 1.00) read extra keys (joint 0.36 / 0.00 / 1.00 on seeds 40001 / 7 / 123) and `fallback` was not
   learnable (0.25 / 0.03 / 0.00).
2. `recx` wrote its name at byte 0, where the held and register-lookup families write the looked-up value and lookups
   write nothing. Seeds 40001 and 7 learned `recx`'s write and lost the held snapshot (0.07 / 0.51; R19 1.00).

Fixes: `fallback` uses 0xA7 (unused); `recx` writes the name at byte 1 (`const0` = previous byte), the register
families' convention. q20 now checks both. A sealed-split assay fault is also fixed: it renamed into the fresh pool
alone, one byte fewer than the names, and failed without producing numbers; it now draws from both sealed pools.

All confirmation arms (`act_compute` on three seeds, `conditioned_reads` on seed 40001, regime C, the fresh arm) are
retrained from the same warm starts with the same schedule, and every evaluation is repeated. Screening is not
repeated (the defects were common to all arms). The defects were found on test-split results, so the second
confirmation is not blind to them; no gate, threshold, split or entry changes.
