# R20 findings

`ELPIS_RELATIONAL_BINDING_AND_GROUNDING_R20`. **Status PARTIAL; R13 stays the selected configuration.** Relational
grounding improved on every seed; operand selection, unfamiliar identities and multi-operand arithmetic still miss
their floors (`NEGATIVE_RESULTS.md`). Protocol and amendments: `PROTOCOL.md`; decisions: `DECISIONS.md`.

## Development candidate

`act_compute` with the Amendment 3 consolidation (`act_compute_s8`): exact identity relations, conditioned key
construction and reads, relational publications, persistent objective, bounded recovery, count interpretation, and
R19's compute head kept in Act. 473,175 trainable parameters (R19 432,691, +9%). SI chooses every operation; no
legacy decision code is reachable (`LEGACY_CHECK.json`: identical answers with all 17 legacy functions raising).

## The path to it

Three recipe amendments, each recorded before the retraining it prompted: (1) marker decoys taught direct answers for
unfamiliar names; (2) a reused request marker and a contradictory first-byte write broke `redirect` and `snapshot`;
(3) predecessor capabilities were lost on single seeds, fixed by a consolidation stage adopted on the development split.
Amendments 2 and 3 were prompted by test-split failures, so this confirmation is **not blind**; no gate, threshold,
split or entry changed. Earlier results: `CONFIRMATION_BEFORE_AMENDMENT_2.json`, `CONFIRMATION_AMENDMENT_2.json`.

## Diagnostics (R20A)

R19's "supplied operations/arguments: no change" came from a population where no decision was ever replaced
(NO_EFFECTIVE_COVERAGE). On R19's failing screen episodes, supplied gold keys recover 757 of 1295 and gold operations
290 (both: 1101); supplied retrieval results recover 3. All 4,938 gold keys were composable from visible bytes. R19 lost
information mainly in key construction, then in operation choice.

## Results (test split, seeds 40001 / 7 / 123)

| | R20 | R19 |
|---|---|---|
| mean joint, 118 R16-R18 entries | 0.848 / 0.835 / 0.756 | 0.747 / 0.681 / 0.716 |
| paired per episode | +0.10 / +0.15 / +0.04 | |
| sealed split, mean joint | 0.654 / 0.715 / 0.570 | 0.521 / 0.433 / 0.433 |
| operand selection | 0.89 / 0.88 / 0.80 | 0.80 / 0.70 / 0.75 |
| first key / second key given first | 0.91, 1.00 / 0.91, 0.96 / 0.84, 0.94 | 0.84, 0.99 / 0.73, 0.95 / 0.79, 0.95 |
| relational composition | 1.00 / 0.93 / 0.51 | 0.59 / 0.00 / 0.24 |
| unseen identities | 0.51 / 0.56 / 0.59 | 0.40 / 0.34 / 0.40 |
| held-out register chain | 0.99 / 0.43 / 0.02 | 0.76 / 0.01 / 0.00 |
| missing support unresolved | 1.00 / 1.00 / 1.00 | 0.66 / 0.63 / 0.83 |
| counted 8 and 16 hops, trained to 16 | 1.00 / 1.00 / 1.00 | 8: 0.00; 16: 0.00-0.26 |
| multi-byte answers | 0.98 / 0.95 / 0.94 | 0.29 / 0.30 / 0.26 |

Passing on every seed: direct (equal to R19 by construction), lookup, two-hop, terminal depths 4/8/16, register
retention, delayed recall, temporal credit, revision, missing support, counted depth 8 and 16. Protected cells: 0 of 70
and 0 of 68 fail on 40001 and 7; 1 of 71 on 123 (`equal`, 0.949).

## Causal interventions (mean joint drop over 23 entries, per seed; `CAUSAL_INTERVENTIONS.json`)

| removed or exchanged | drop | most affected |
|---|---|---|
| operand identities exchanged | 0.90 / 0.86 / 0.79 | |
| HARP | 0.85 / 0.80 / 0.72 | every retrieval family |
| SI state reset | 0.65 / 0.72 / 0.57 | order, accumulation, moved-to questions |
| conditioned key construction and reads | 0.25 / 0.07 / 0.16 | equality, `recx`, register chains |
| relations exchanged | 0.18 / 0.14 / 0.09 | `works`, `movedq` |
| relational publications and bound operands | 0.14 / 0.11 / 0.13 | `diff`, `recx`, `sum` |
| APRA | 0.11 / 0.13 / 0.09 | `movedq` 0.64, accumulation 0.47 |
| ERSA | 0.11 / 0.06 / 0.03 | `recx`, register chains |
| SI states exchanged between episodes | 0.04 / 0.01 / 0.01 | |
| recovery | 0.03 / 0.02 / 0.02 | `altrel` 0.58 |
| persistent objective | 0.01 / 0.01 / 0.01 | multi-byte 0.22 |
| exact identity features | 0.01 / 0.01 / -0.01 | |
| first-key publication alone | 0.00 / -0.02 / -0.00 | none |

Supplying operations or stopping changes at most 0.01; supplying native keys recovers 0.06 (seed 7) and 0.12 (123), so
the remaining errors are still mostly keys there.

## Allocation and initialization (seed 40001)

* `conditioned_reads_s8`, Decide computing through APRA with no compute head in Act (334,006 parameters; it also uses
  parallel segment construction): mean joint 0.831 against 0.848; equality, ordering, accumulation and composition
  learned, modular arithmetic not (`sum` 0.26, `three` 0.09).
* Fresh start at twice the schedule (`act_compute_s8fresh`): arithmetic far better (`sum` 0.95, `join` 0.66, `recx`
  0.97) and multi-byte 0.995, but the held-out register chain mostly lost (0.12); mean joint 0.841. The warm start
  appears to hold R19's compute head back; schedule length is confounded with it.

## Performance (`PERFORMANCE.json`; one CPU thread, seed 40001; no CUDA)

| per byte, p50 (p99) | R20 packed | R20 reference | R19 |
|---|---|---|---|
| direct, complete | 5.96 ms (6.54) | 12.06 ms (13.32) | 10.13 ms (12.17) |
| direct, control only | 2.77 ms | 6.99 ms | 5.16 ms |
| one read | 23.6 ms | 24.9 ms | 19.7 ms |
| two reads | 27.3 ms | 31.1 ms | 24.1 ms |
| 16 hops | | 135 ms | 86 ms |

An SI event costs about 1.0 ms in all three; the rest of control is eager-PyTorch construction of the publications
(8,842 operations and 1,982 allocations per direct byte on the reference path, 4,812 and 1,099 packed). One direct byte
invokes SI once, frozen orientation once and the R13 direct path once; no Observe or Decide bank. Packed serving equals
the reference on 2,368 of 2,368 bytes (2,121 packed). The 5 ms intermediate target is missed. Swarm throughput is lower
than R19 at every size (1,024 sessions: 2,056 against 3,056 complete bytes per second). Persistent state per session
33,977 bytes; shared bank weights 1.89 MB (R19 1.73 MB); frozen weights 3.61 MB; peak activations for one byte 103 kB.

## Integrity

Frozen digests unchanged in every run. Optimizer isolation on the confirmed weights: `OPTIMIZER_ISOLATION.json`.

## Qualification (`QUALIFICATION.json`, commit a37ef01d89fd)

40 suites inventoried; fast 477/477, regression 1118/1118, extended 1121/1121 pass (36 gates blocked for unpublished
assets, as before). Experimental 80/82: the two inherited `q6_experts` expert-contribution cells.
