# R17 findings

**Verdict.** No candidate qualifies. R13 compact (250,185 trainable over 652,972 frozen) stays selected.
`PRODUCTION_QUALIFIED=false`. No promotion, no merge.

**First remaining failing boundary.** The composer's operand selection. It fails the R16 faculty gate on every arm and
seed (.72-.89 against a floor of .95), its second key segment is the main composer error on `lives`, `owned` and
`owner`, and it collapses on identity bytes that training never showed. Stopping at depth 16 is the second boundary;
the factored head fixes the behaviour but the plan's claim rule is not met (section 3).

Parent in every comparison: R16 `c_all2` retrained on current code (475,169 native trainable; 725,354 with R13).
Seeds 40001 / 7 / 123 unless stated. Screens are seed 1 at half schedule (11,600 updates) on the dev split; full
runs are 23,200 updates on the test and sealed splits. Between-seed spread on `works`, `lives`, `owned`, `owner`,
`register_chase` and `tchain_d16` reaches .9 for one arm, so a single-seed screen difference on those cells is not
evidence of an effect.

## 1. The R16 failures, located first

`AUDIT_FINDINGS.md` has the traces. In short:

- The composer never read APRA's `z`, but that does not explain the losses: supplying keys rescues some cells and
  supplying engagement or operations rescues others, and which one owns a cell differs by seed.
- Depth 16 is lost by learned stopping (`unresolved` narrowly outscores `query` at reads 9-15). Legality and
  scheduling are not at fault. R16's reading of 17-read chains as limit handling was wrong: most stopped early.
- `works` is lost in later training stages, mainly because `observe` moves under consumers that are not retrained on
  it. It happens with and without gradient conflict.
- APRA recurrence carries accumulation (removed: 1.00 to .41) and the second slot carries join (to .09-.12). The
  revision payload has no measurable independent value; the revision event a small one.

## 2. Full schedules (test split, 40001 / 7 / 123)

| arm | works | lives | owner | register_chase | tchain_d8 | tchain_d16 |
|---|---|---|---|---|---|---|
| parent | .82/.54/.42 | .02/.41/.23 | .36/.15/.01 | .30/.72/.73 | .93/.98/1.00 | .05/.02/.11 |
| factored_nocounter | .95/.97/.94 | .05/.50/.57 | .82/1.00/.98 | .04/.00/.59 | .95/.89/1.00 | .88/.84/.98 |
| nocounter | .40/.98/.85 | .08/.52/.43 | .27/.99/.94 | .03/.47/.05 | .92/.99/1.00 | .02/.79/.12 |
| combo_z_stop | .91/.97/.86 | .10/.09/.18 | .50/1.00/1.00 | .04/.50/.07 | .98/.99/1.00 | .22/.46/.16 |
| zproj | .17/.98/.05 | .20/.15/.74 | .95/.03/.00 | .24/.71/.68 | .84/1.00/1.00 | .07/.23/.86 |
| rproj (control) | .28/.96/.05 | .11/.49/.22 | .26/.00/.00 | .16/.15/.75 | .92/1.00/1.00 | .06/.88/.40 |
| zshuf (control) | .95/.92/.05 | .02/.05/.68 | .84/.03/.00 | .04/.71/.44 | .84/1.00/1.00 | .01/.07/.99 |
| reader_composer (exploratory) | .37/.89/.05 | .09/.47/.18 | .12/.00/.03 | .63/.71/.71 | .97/1.00/1.00 | .00/.39/.16 |

`join`, `live`, `r14_delayed`, `r14_register_lookup`, `movedq`, `equal`, `accum_d3` and `r13_local` are .98 or higher
for every arm. All cells, both splits: `FULL_RUNS.md`.

R16 gate groups per seed (P pass, F fail, B blocked for want of interventions):

| arm | faculty | depth | composition | preservation | R17 floor cells failed | claim |
|---|---|---|---|---|---|---|
| parent | FFF | FFF | FFF | FFF | autonomous d16 (all seeds) | - |
| factored_nocounter | FFF | PPP | FFF | FFF | seed 7 `tchain_d8` .891 vs .981 | stopping: not established |
| nocounter | FFF | FPF | FFF | FFF | 3 | stopping: not established |
| combo_z_stop | FFF | FFF | FFF | FFF | 4 | stopping, z access: not established |
| zproj | FFF | FFP | FFF | PFF | 5 | z access: not established |
| reader_composer | FFF | FFF | FFF | FFF | 4 | composer reader: not established |
| rproj, zshuf | BBB | BBB | FFF | PFF | 2, 4 | controls |

Engagement: no arm engages on the local fixtures; of the questions that need control, the parent answers 0 to .09
directly and `factored_nocounter` 0 to .01. At depth 16 the parent makes 10.5-12.7 of the 16 reads needed,
`factored_nocounter` 14.4-16.0.

Gate files: `gates/`. Every arm, controls included, fails faculty `operand_selection`; most also fail
`causal_feedback` (removing the revision feedback barely changes answers), composition on held-out register chains and
works/lives pairs, and preservation through a faculty that passed at an earlier stage and was lost later.

## 3. What each mechanism did

**Factored stopping** (`factored_nocounter`, +20,496 parameters).
- Depth 16 holds on every seed (.88/.84/.98) and the depth group passes on every seed. Gain over the parent on depth
  12 and 16 jointly: +.71/+.52/+.55, paired lower bounds .67/.47/.50.
- The claim is still not established. The plan requires a targeted loss on adapter removal with irrelevant cells
  stable, and neither removal is targeted (`owned` falls by 1.00 on seed 7). By construction: without the
  sufficiency head, `finish` is scored by a shared logit that factored training never trained; without the count
  view, every decision's input changes. The rule suits additive adapters; it is reported as not met, not
  reinterpreted.
- It costs composition: held-out register chains fall to 0.00 on seeds 40001 and 7 (parent .26/.69), .59 on 123
  (parent .72), and seed 7 loses .09 on autonomous depth 8.

**APRA `z` into the composer** (`zproj`, +8,320). Not established: no gain over the parent in every seed, and `rproj`
(the same projection of `r`) and `zshuf` (another example's `z`) reach the same depth-16 range. In `combo_z_stop`,
removing the composer's `z` moves target cells between -.18 and +.21 with no consistent sign, and swapping it between
examples changes them by at most .02.

**Full eight-byte segment** (`seg`, +6,144). Untestable here: its predeclared target (`multi_d3`) is already 1.00 for
the parent at this schedule. Its other screen differences are of the size that full runs show between seeds.

**Event reader** (composer and decide, +36,736 to +63,424). No arm viable. `reader_composer`, run on all seeds as an
exploratory arm, does not beat `zproj` consistently. Removing the reader costs at most .10 on a target cell and up to
.80 on `join`, which is not a target. Static,
conditional, typed, gate, layout and value-anchor variants, RMS placements, raw keys, the recurrent attention block
and its ablations are all screen-only and none is viable.

**Specialist pair** (`expert_pair` and its narrow and matched controls). No screen gain; rejected.

**Preservation, replay, joint training** (screens, seed 1). Preserving earlier decisions keeps every probe that had
passed within 2 points to the end of training (`works` .95 to .95; parent .95 to .92, `assoc4` 1.00 to .95). Replay
alone keeps all but the missing-link probe. Preserving features instead collapses `works` (.98 to .42). None of the
regimes raises the screen macro (preservation -.042, replay -.055, both -.003; joint training +.009). So the loss of
competence has a working remedy, and it does not by itself lift any failing cell.

**Interactions.** `z` access with the count view, three seeds: +.25 / -.29 / -.17 on test (sealed alike), so no
consistent synergy. Replay with the count view on the `z` input (screen, seed 1): +.21 over the targets, +.41 on depth
16 and -.52 on `owner`. Per-stage retention matrices: `RETENTION.json`; the parent loses `works` or `assoc4` on every
seed, decision preservation and joint training lose nothing.

**Reader gradients.** At initialization the binding, recall and revision encoders get no gradient on some families
(those events do not occur there); after training every tensor has a gradient on some family.

**NorMuon** (screens, with and without cautious weight decay; linear weight matrices only, AdamW for the rest,
upstream schedule not reproduced). Macro -.042 and -.039 with protected cells falling (`r14_delayed` -.22 without,
`tchain_d8` -.14 with). Not adopted.

## 4. Interventions (`INTERVENTIONS.md`, mean over seeds)

- Swapping the returned evidence takes `works` to .06 and `tchain_d4` to .00: returned records are causally used.
- Removing APRA takes `accum_d3` to .41; removing the second slot takes `join` to .12. Every arm keeps both.
- Supplying the second key segment takes `lives`, `owned` and `owner` to 1.00 in `combo_z_stop` and
  `factored_nocounter`; in the parent it restores `lives` only. The parent's `works` also needs engagement and
  memory supplied. `register_chase` reaches about .7 with operations and keys, and .98-1.00 with engagement, memory
  and keys (.67 for `factored_nocounter`).
- Zeroing or shuffling the revision payload changes almost nothing; removing the revision event costs `movedq` .09
  (parent) and .27 (`factored_nocounter`).

## 5. Unseen identity bytes (`UNSEEN_IDENTITY.json`)

Found on the sealed split, inherited from R16 (the parent shows it). Same question families, familiar and fresh
identity bytes, autonomous joint score:

- familiar .74-1.00, fresh .00-.58 (parent and `factored_nocounter`, three seeds);
- with engagement, memory operations, operations and keys supplied, fresh recovers to .76-1.00 (parent) and
  .95-1.00 (`factored_nocounter`): operand choice is the main loss, not the only one;
- the composer matches keys by a learned projection of a frozen random byte table. Default training shows it 61 key
  bytes spanning 60 of 128 dimensions. On average 52-55% of a fresh byte's centred squared norm lies outside that
  span. This is descriptive geometry, not a causal test.

Randomising identity bytes over a 52-byte pool in training (amendment 4, exploratory, seed 1, half schedule) did not
fix it: some non-chain cells improve (`conflict` .35 to .71 for the parent), fresh chain cells stay at or below .21,
and `register_chase` collapses (.66 to .02 for the parent, .43 to .00 with factored stopping). The composer has no
byte-equality operation. An explicit candidate-to-request equality
feature is the next discriminating test. NOT RUN: it needs its own dated protocol.

## 6. Runtime, export, hardware

`runtime/RUNTIME.json` (cells in `runtime/cells/`), seed 40001, CPU only (4-core Xeon). Quality and runtime are
judged separately.

- **Parity.** Packed and reference executors give bit-equal logits and the same decisions on all 780 drone steps for
  the parent, `factored_nocounter` and `reader_composer`.
- **Direct path (amendment 5): PASS.** Candidate over parent per-tick time: 1.001 (95% CI .9995-1.003) at one drone
  and .995 (.986-1.009) at 256 for `factored_nocounter`; .999 and .997 for `reader_composer`; parent against itself
  1.001 and .998. No unengaged row reaches native code and the reader sees none.
- **Latency target: missed.** Complete-byte p50 exceeds 1,000 µs in all 92 closed-loop cells. A byte completes with
  its tick. Mixed load, p50 / p99 per tick in ms:

| drones | reference, 1 thread | packed, 1 thread | packed, 4 threads |
|---|---|---|---|
| 1 | 3.7 / 17 | 4.2 / 22 | 4.1 / 20 |
| 16 | 47 / 70 | 23 / 47 | 22 / 44 |
| 256 | 629 / 712 | 172 / 246 | 126 / 181 |
| 1,024 | 2,474 / 2,818 | 685 / 825 | 469 / 565 |

- Ticks of 1 s or more occur only in the reference executor at 512 and 1,024 drones. Single-drone bytes over 10 ms:
  2 to 23 of 64 by arm and executor (engaged bytes). Packed 256-drone ticks rise from 96 ms (direct only) to 134 ms
  (depth 16, 2.6 reads a byte).
- Open loop: at about half of capacity p99 is 74-149 ms and no response exceeds 1 s; near capacity p99 passes 1.3 s
  for the packed executor (.2-1.7 s for the reference). The first open-loop cells overstated the load and were
  replaced.
- **Gap and next kernel.** The best measured direct byte, 3.4 ms (reference, one drone, direct only), is 3.4 times
  the target. At one drone on the mixed load (packed), a mean tick spends 2.3 ms in the direct path and commit
  runtime, 1.9 ms in native perception (.9 of it the ERSA step) and 1.5 ms in native actions. The ERSA step runs
  twice a byte, on the direct path and again in native perception on separate state. Sharing it when no temporal
  publication applies is the next thing to try, behind a bit-parity check. This is not Blackwell qualification.
- Memory per drone: 34,064 B of private tensors (reference, as in R16), 38,554 B packed (cached perception 818 B and
  a table preallocated for 64 pages). The reader adds 2,048 B of scratch per engaged row and nothing persistent.
  Unique FP32 weights: 5.51 MB parent, 5.60 `factored_nocounter`, 5.66 `reader_composer`. Peak temporary tensors at
  256 drones: 39.5 MB packed, 37.6 reference; peak RSS 661 / 640 MB; retire plus admit 8-10 ms p50 a drone.
- Export: ONNX `compose` and `decide` agree on every argmax (largest logit error 2.3e-5) for the parent and
  `factored_nocounter`; the parent's host event loop gives the same operations and bytes (16 rows), the adapter arm's
  loop is not run. Log-sigmoid is exported in its stable form (the exporter's default returned -inf for very negative
  stopping logits). bf16 changes nothing on the checked sets; int8 keeps every byte and at least .984 operation
  agreement to depth 16. The GGUF layout is documented, not executed. CUDA: BLOCKED, no device.

## 7. Cost

All arms keep one frozen tower and add at most 63,424 trainable parameters (`attn_block`). No arm adds persistent
per-drone state. Per-tensor shapes, bytes, MACs per activation, loss route and removal experiment:
`OWNERSHIP_parent.json`, `OWNERSHIP_factored_nocounter.json`, `OWNERSHIP_reader_composer.json`; frozen tensor hashes
are unchanged before and after. Matched and unmatched budgets per comparison: `MATCHED_BUDGETS.md`.
Screen arms share data order, exposures and initialisation. Replay changes only the family mix; preservation arms
spend extra forward passes, so their training compute is not matched.

## 8. Not run

- Operation price (arm 09): excluded by the plan until every quality floor holds.
- Two slots against ERSA-backed bindings with an equal budget: not built.
- Temporal publication as a learned conditioning input: influence measured only with stand-in signals, which changed
  no decision or byte (largest logit change .0043, `TEMPORAL_INFLUENCE.json`). The live dependency is BLOCKED.
- CUDA: BLOCKED, no accelerator (`runtime/cuda.json`).
- Multi-seed screens and upstream-scale training: excluded by the plan.
- Capability cells with no battery entry: paraphrase, multi-byte output (exact sequence), cue overflow, candidate
  sets beyond 64, independent branches, abstention precision (unresolved recall is gated).
- Full against annealed against answer-only supervision; saturation and norm-drift logging in the RMS arms; `c_all3`
  retraining (its R16 record stays the counted-walk diagnostic).
- Separate optimization of the single-byte direct kernels, and per-change timing of the packed executor.
