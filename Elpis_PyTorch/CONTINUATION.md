# Continuation

Start: a branch from `main`, `environment/setup_env.sh`,
`python -B qualification/run_ci.py --profile fast`, then `DEV_STATE.json`; `CI.md`
describes the profiles and routing. In the full `run_all.py`, the one failing
suite is expected: `q6_experts` (expert contribution gate, below). Do not relax
it; a different question needs a new, predeclared assay. `q0_conservation`
allows the approved files outside `Elpis_PyTorch/` (the earlier CI fix and the
R17.1 CI infrastructure) only at their approved content (`APPROVED_OUTSIDE`).

## Open objectives

1. **Hardware.** Nothing ran on a GPU. Byte indices (lexical base, trigram
   index, resident carrier) are CPU-only by contract, so CUDA execution needs a
   placement decision first. Targets on the RTX PRO 4000 Blackwell are
   unmeasured.
2. **Unpublished assets.** With the pinned files (`elpis_unified.assets`):
   historical checkpoint reproduction, W5C4D4 counts, live Chronos serving.
3. **Expert contribution (R6 failed).** Held-out gain under 5% in 3 of 4 cells.
   The post hoc probe shows growth with residual cap and step budget. In R7 the
   mixed-run comparison with and without experts is unresolved: one seed, and two
   runs differing only by float32 rounding ordered the models both ways. A
   comparison needs several seeds. The observe site routes near-constant codes to
   the same two experts.
4. **Evidence over several pages.** With a distractor page, the null-aware read
   of the conserved `Interpretation`
   (`Tower/src/elpis_tower/components/apra/__init__.py`) collapses onto its null
   slot and accuracy stays at chance; one page learns in 1 of 2 seeds. A fix
   belongs in a successor in `elpis_unified`, with parity tests.
5. **HARP keyed selectivity.** Query and page keys are both L2-normalized
   (`OODA/Hermes/src/ooda_dev/harp.py`), so each four-way softmax of cosines
   peaks near 0.71 and their product near 0.5 on one page. Four keys learn;
   sixteen stay at chance. A temperature would be a successor change.
6. **APRA on the byte path.** It carries retrieved evidence, but the local byte
   task is learned without it.
7. **Latency.** The byte path is dominated by the ERSA step (depthwise
   convolution, chunked scan, RMS norm), run as the exact traced specialization.
   R11 found no bit-exact kernel that improves it (`evidence/R11/ersa_specialization.json`);
   compiled kernels are faster but equal only to float rounding. Expert
   accounting is deferred since R11 (`evidence/R11/expert_runtime.json`).
8. **Batched admission** is opt-in because its state differs from per-byte
   admission at float32 rounding. Making it the default is a contract decision.

## Swarm runtime (R10, R11)

Start with `SWARM.md` and `CONTEXT_STORAGE.md`, then `evidence/R11/RESULTS.md`.
Requalify after any change under `src/elpis_unified/` with
`qualification/run_all.py` (the swarm suites are `q10_*` and `q11_*`); their
exact-equality checks are the contract, do not loosen them to tolerances.

Done in R11: the predecessor `seal()` defect is corrected in a successor
carrier; contexts are segmented and shared by content; a recurrence hop is
schedulable as two operations; expert accounting is deferred.

1. **GPU.** `tools/device_entry.py` and `q11_device.py` on the RTX PRO 4000
   Blackwell: placement, CPU-to-CUDA agreement, batched against one-at-a-time,
   latency and memory. If the row-exact self check fails on CUDA, the runtime
   refuses exact mode there; decide whether tolerance-qualified batching is
   acceptable. The segmented bank product and the encoding cache calibrate per
   device and fall back to contiguous products or to no cache.
2. **Recurrence speed.** The >= 2x target against R10 is not met (about 1.7x at
   128 pages and one thread, about 0.9x at 32,768 pages). The remaining cost is
   per-hop candidate encoding and interpretation for one drone at a time:
   cross-drone encoder batching is not bit-exact on this host (rows depend on
   batch size and thread count). At 32,768 pages the split bank product costs
   more than the contiguous one; larger admitted groups reduce it at the price of
   coarser sharing (`evidence/R11/segment_geometry.json`).
3. **Unbatched work.** Multi-byte observation chunks and recurrence hops run one
   drone at a time.
4. **Small-context memory.** Appends of 1 KiB and more to short prefixes (128
   pages) and 16 KiB at 1,024 pages save less than 95% against R10: the cost is
   the appended pages' own derived rows (`evidence/R11/segmented_context.json`).
5. **Scale.** Measured on 4 CPU cores (`evidence/R11/divergent_swarm_scaling.json`,
   `adaptive_scheduler.json`).
6. **Metadata.** Each drone holds its own list of block and segment references
   (about 10 KB of Python objects at 325,632 pages). A persistent chain shared by
   identical contexts would remove the growth with the number of blocks.

## Relational substrate (R12)

Start with `RELATIONAL.md`, then `evidence/R12/RESULTS.md` (findings, gates, per-seed numbers). Requalify with
`qualification/run_all.py` (`q12_*`); reproduce experiments with `tools/relational_experiments.py` and judge
them against `evidence/R12/predeclared_gates.json` with `tools/r12_report.py`. Do not change the gates after
seeing results; a new question needs a new, predeclared assay.

Next boundary, in order:

1. **Memory across positions.** Register writes and recall are not learned in the gated arms, although oracle
   routes show the interfaces can carry the computation. The exploratory `observe.stimulate` relationship learns
   register recall on three seeds by storing the value in the frozen recurrence. Make it a gated arm on the full
   task mix, and give publication writes their own credit signal (for example a counterfactual write/no-write
   comparison).
2. **Train with a hop price.** At 0.03 two-hop retrieval is learned and unnecessary hops nearly vanish; declare
   it as the training setting of the next arm comparison.
3. **Pretrained faculties.** Outcomes follow the frozen weights (only the seed-7 Tower is usable for temporal
   and geometric). Find what differs between the frozen Towers before training more substrates on them.
4. **Unseen keys.** The learned query does not generalize to identities absent from training.
5. **Long contexts.** The query is learned, the 8-byte cue is configured (the fixture namespace). The carrier
   refuses more than 64 pages under one cue, so relational retrieval fails closed (direct action) on long
   single-namespace contexts. A learned or constructed cue is a new relationship with its own contract.
6. **GPU.** `q12_device.py` compares CPU and CUDA when a device exists; nothing has run on one. Historical
   pretrained checkpoints are unpublished (blocked).

## Relational state evolution (R13)

Start with the R13 sections of `RELATIONAL.md`, then `evidence/R13/FINDINGS.md` and `RESULTS.md`;
`evidence/R13/ARCHITECTURAL_DISPOSITION.json` names what was selected. Requalify with `qualification/run_all.py`
(`q13_*`); reproduce with `tools/r13_experiments.py` and judge with `tools/r13_report.py` against
`evidence/R13/predeclared_gates.json`. A new question needs a new, predeclared assay.

Next boundary, in order:

1. **Using a second hop.** Two-hop lookup and the never-trained chain fail even with oracle routes, writes
   and pages: the second page is found but its content is not used reliably.
2. **Committing relaxed decisions.** Composed recall and update serve about 0.23 below their soft-decision
   accuracy (retention gates and source choice; which one is not isolated).
3. **Ablating resident evidence.** The `harp` ablation covers the retrieved code only; retention reads value
   bytes by page index. Predeclare a no-resident-read ablation and control (`tools/r13_no_evidence.py`) for
   any configuration with retention, and measure ablations on the same batches as their reference.
4. **Choosing what to look up.** The operand lookups query the exact identity on only 8 to 61% of queries and
   otherwise a partial span; that is the loss beyond 64 same-cue pages. One seed never queries the retrieved
   value for the second hop.
5. **Composed recalls.** Operand retention answers register recall but not register-then-lookup or delayed
   recall. Removing the ERSA recurrence at evaluation raised both on two seeds, which suggests interference;
   it has not been tested.
6. **`observe.stimulate` serving weight.** Make serving use the weight training uses (or drop the
   relationship), then rerun the combined stimulation arm; it cannot be combined with a hop cost as it is.
7. **Byte-free evolution.** `orient.evolve` did not learn the write that next-byte feedback learns. Cause
   unknown.
8. **Pretrained faculties.** Low-rank orientation, a confident direct output, and on two seeds a frozen readout
   that cannot express the temporal targets. Input calibration helps (+0.14 macro) but is not qualified.
9. **Latency.** Traced core direct 1.17 ms and relational direct 2.22 ms p50 against 0.75 and 1 ms targets.
   Packing faculty projections and native operators were not attempted.
10. **GPU.** Still nothing has run on one; CUDA claims stay blocked.

## Explicit memory control (R14)

Start with `MEMORY_CONTROL.md` and the R14 section of `RELATIONAL.md`, then `evidence/R14/FINDINGS.md` and
`RESULTS.md`; `ARCHITECTURAL_DISPOSITION.json` answers the programme's questions and `REMAINING_BLOCKERS.json`
lists what is open. Requalify with `qualification/run_all.py` (`q14_*`); reproduce with
`evidence/R14/REPRODUCTION_COMMANDS.md`; gates and their dated amendments are in `predeclared_gates.json`. A new
question needs a new, predeclared assay. R13's selected configuration stays selected.

Next boundary, in order:

1. **Retrieval and memory together.** Joint training learns the memory operations and loses route retrieval;
   oracle operations restore it. Select integrated candidates by a rule that scores retrieval on its own: the
   predeclared mean barely weighted it.
2. **Held values and erasure.** Composed recall (register-then-lookup, delayed) and selective erasure need credit
   that works without operation supervision; the capacity and the operator are not the limit.
3. **Second hop.** The content successor integrates the second page correctly when it takes the hop; the decision
   to take it is what fails.
4. **Autonomous operand selection**, learned only with span supervision.
5. **Accelerator.** Move episode tensors and generators to the device, run `q14_device.py` on CUDA, then measure.
6. **Runtime.** The byte targets are unmet. Compute the retrieved value only when a write can use it, and do not
   clone the whole session in `apply_memory`.

## Recurrent OODA control (R15)

Start with `RECURRENT_CONTROL.md`, then `evidence/R15/FINDINGS.md` and `RESULTS.md`; `REMAINING_BLOCKERS.json`
lists what is open. Requalify with `qualification/run_all.py` (`q15_*`); reproduce with
`evidence/R15/REPRODUCTION_COMMANDS.md`. R15 is opt-in; R13's selected configuration stays selected.

Next boundary, in order:

1. **Stopping.** With gold source, pages and stop, depth-4 traversal reaches .97; with its own stop .49.
2. **Source choice.** Questions that need a read are often answered without one.
3. **Keep local prediction.** R15 loses .2 of R13's local accuracy; positions that request nothing should not pay.
4. **Transition.** The learned next hop equals plain field copying; serve copying, or build tasks copying cannot
   solve before claiming learned composition.
5. **Revision and early recall** are unused: give them tasks that need them, or remove them.
6. **Join.** Combining two observations fails under every oracle.

## Native faculty control (R16)

Start with `NATIVE_CONTROL.md`, then `evidence/R16/FINDINGS.md` and `evidence/R16/REMAINING_BLOCKERS.json`.
Requalify with `qualification/run_all.py` (`q16_native`); reproduce with `evidence/R16/REPRODUCTION_COMMANDS.md`.
R16 is opt-in; R13's selected configuration stays selected.

Next boundary, in order:

1. **Keep what a stage learned.** Later stages overwrite the interfaces the query composer and the operation
   router depend on, but freezing `orient` and `observe` is not the fix: they must keep training to learn deep
   chains and composition (`PROTOCOL_AMENDMENT_5.md`, not supported on the sealed split). Replay covering every
   family in every later stage, or preservation losses on each interface's outputs, is the next thing to try.
2. **Stopping at depth.** Autonomous 16-read chains fail on the continue-or-stop decision alone; supplying it
   restores 1.00.
3. **Query construction on relational entries** (`works`, `lives`, `owned`, `owner`).
4. **Revision** has no causal effect: give it a task the other interfaces cannot solve, or remove it.
5. **Sparse experts.** Cross-family gradient agreement is near zero on most interfaces; untested.
6. **Scale.** The 1M, 11M and 49M arms were under-trained; nothing is known about 0.2B and above.

## Component routing and evidence selection (R17)

Start with `evidence/R17/FINDINGS.md`, then `AUDIT_FINDINGS.md` and `PROTOCOL.md` with its five amendments.
Requalify with `qualification/run_all.py` (`q17_relational_control`); reproduce with
`evidence/R17/REPRODUCTION_COMMANDS.md`. Every R17 option is opt-in (`R17Config`) and off is bit-identical to R16.
No candidate qualifies; R13 stays selected.

Next boundary, in order:

1. **Operand selection.** The composer matches keys through learned projections of a frozen random byte table and
   has no equality operation. It fails the faculty gate everywhere and collapses on identity bytes unseen in
   training; randomising names did not help. Test an explicit candidate-to-request byte-equality feature under its
   own dated protocol.
2. **Second key segment** on `lives`, `owned` and `owner`: supplying it restores them.
3. **Stopping.** The factored head holds depth 16 on all seeds but costs held-out register chains, and the removal
   test cannot isolate it. Make sufficiency a zero-initialised correction to the joint `finish` logit, so removing
   it returns a trained head.
4. **Retention.** Preserving earlier decisions keeps probes that had passed (screen, one seed). Combine it with the
   R16 corrective plan on all seeds before relying on it.
5. **Revision** still has no independent value.
6. The event reader, the `z` edge into the composer, the specialist pair and NorMuon showed no effect at the
   budgets tried. Do not revisit them without a diagnostic showing what information is missing.
7. **Latency.** A direct byte takes about 4 ms against a 1 ms target. The ERSA step runs twice a byte (direct path
   and native perception); running it once when no publication applies, behind a bit-parity check, is next.

## SI orchestration and selective learning (R18)

Start with `evidence/R18/FINDINGS.md` and `NEGATIVE_RESULTS.md`, then `SI_ARCHITECTURE.md`, `SI_TRAINING.md` and
`SI_RUNTIME.md`. Requalify with `qualification/run_ci.py` (`q18_si`); reproduce with
`evidence/R18/REPRODUCTION_COMMANDS.md`. Every R18 option is opt-in and off is identical to R17.

Next boundary:

1. **Termination control.** Nearly every failing 16-hop example reads correctly and then gives up after a median 7-15
   reads; with the count or the operations supplied, every arm reaches 1.00. Fix the learned stop decision.
2. **Composition.** `lives` (and `works` on seed 40001) fail at the first read's key; `owner` does on seed 40001 and
   often reads past the answer on the others.
3. **Fresh identities** with the pointer identity features without losing protected cells.
4. **Continuation damage.** The control continuation alone loses protected cells; any further training on the parent
   needs stage-level preservation of the parent's decisions.
5. Do not extend SI without a task that needs its persisted state and that continuation alone cannot solve.

## SI-authoritative control (R19)

Start with `evidence/R19/FINDINGS.md` and `NEGATIVE_RESULTS.md`, then `SI_CONTROL_R19.md`. Requalify with
`qualification/run_ci.py` (`q19_dispatch`); reproduce with `evidence/R19/REPRODUCTION_COMMANDS.md`. R19 is opt-in;
nothing changes unless `dispatch.banks.attach` is called.

Next boundary:

1. **Key format after a miss.** Randomize filler alphabets in training so the request cannot pick the key format, and
   train the retry after an observation that found nothing (`works`, `walk`: 0.99 with trained fillers, 0.02-0.97 with
   the entries' fillers).
2. **Multi-operand computation** (`sum`, `three`, `join`, `accum`): a supervised compute stage; most lost protected cells.
3. **Held-out register chain** on seeds 7 and 123 (second operand).
4. **Counting beyond the trained depth** (train to 16 or give counts a structured code); 16-hop supplied counting is
   unstable.
5. **Latency**: a packed serving path (SI control about 5 ms per direct byte in eager PyTorch).

## Relational binding and grounding (R20)

Start with `evidence/R20/FINDINGS.md`, `NEGATIVE_RESULTS.md` and `DECISIONS.md`, then `RELATIONAL_GROUNDING_R20.md`.
Requalify with `qualification/run_ci.py` (`q20_relational`); reproduce with `evidence/R20/REPRODUCTION_COMMANDS.md`.
R20 is opt-in (`dispatch.r20.attach`); R19 and the R13 configuration are unchanged.

Next boundary:

1. **A blind confirmation.** Two recipe amendments followed test-split failures. Freeze the recipe (main schedule plus
   the rehearsal stage), then confirm on new seeds before any promotion claim. Give every family a minimum share of
   updates in the schedule instead of repairing forgetting afterwards.
2. **Key format** (held-out register chain on seeds 7 and 123, sealed filler): make the relation segment independent of
   the filler, e.g. train every filler alphabet against both page formats.
3. **Unfamiliar identities**, two operands at once (direct answers).
4. **Modular arithmetic**: the fresh start learns it far better than the warm one; initialize the compute head fresh or
   give digits a structured code.
5. **Recovery from a wrong key** (only missing records are trained).
6. **Latency**: the packed path covers only the first decision of a fresh direct byte; batch SI events; CUDA.

## Scalable architecture (R21)

Start with `R21_FINDINGS.md`, then `SCALABLE_ARCHITECTURE.md`, `TRAINING_GUIDE.md` and `OUROBOROS_TRAINING.md`.
Requalify with `qualification/run_ci.py` (`q21_scale`); reproduce with `evidence/R21/REPRODUCTION_COMMANDS.md`. The
substrate is opt-in (`scale.factory.build_elpis`); R19, R20 and the R13 configuration are unchanged. Next:

1. **CUDA.** No GPU has run any of it. Start on Ouroboros with `./train_elpis_200m.sh --dataset DIR --output-dir DIR
   --max-steps 20 --steps-scale 0.001` (stage 0 first trains the frozen reference, about 20 CPU minutes) and compare the
   memory planner with `nvidia-smi`.
2. **Train a real 200M** on a corpus and check routing utilization, byte quality and latency before larger presets.
3. **Register chains and third letters** are diagnosed but uncorrected (four screens rejected). Confirmation set C
   (4099 / 5003 / 6007) is untouched and reserved for the next recipe.
4. **Latency.** A direct byte is 9-29 ms on one CPU thread (target under 1 ms). Most of it is outside the sparse
   banks (at 200M about 3 of 22.6 instrumented ms are banks; SI controller, context stack and the per-byte environment
   take the rest), and stacked-weight packed routing is slower than the default on CPU. The scaled substrate has no
   packed serving session yet.
5. **4B** needs expert residency or more than one 24 GiB card.

## Boundaries to keep

- New behavior goes in `src/elpis_unified/`; conserved trees stay byte-identical.
- No parameter mutation outside an explicit offline optimizer step.
- TBCC and Chronos never gate byte execution.
- Full-context page encoding happens at initial admission only.
- Exact-mode swarm execution stays bit-identical to single-session execution
  (`q10_swarm.py`); the single-session path stays the reference.
