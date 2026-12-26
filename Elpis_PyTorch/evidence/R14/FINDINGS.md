# R14 findings

Verdicts and tables: `ARCHITECTURAL_DISPOSITION.json`, `RESULTS.md` (generated). Gates were committed in `predeclared_gates.json` before the runs they judge; amendments there are dated and name
what was observed when they were made. All results are CPU, synthetic fixtures, frozen faculties.

## Reference and failure localization (R14A)

- **R13 reproduces exactly.** Retrained from the pinned R13 code (`e7d439d`), all 18 reference runs (selected
  configuration, feedback and combined stimulation, retention, operand retrieval and composition; three seeds each)
  equal R13's recorded accuracy on every kind (difference 0.0).
- **The frozen byte controller is a decaying memory.** On every byte it keeps about 0.85 of the state and writes
  about half of its own value along its own dense key (`ERSA_MEMORY_AUTHORITY.json`); content any other authority
  writes into those columns fades within tens of bytes.

## Operator and authority (R14B)

- The typed operation contract over the existing delta rule passes 63 mechanical checks (exact cells bit for bit,
  independent oracle, refusals, atomicity, restore, swarm equal to single drones).
- **Capacity of the existing geometry** (mechanical, oracle keys): wide exact addresses recall perfectly up to 29
  and narrow ones up to 116; dense random keys degrade above 16 (0.66 at 29), orthogonal dense keys hold to 29.
  A stored value reads out exactly through the frozen decoder by the copy path.
- **Authority policies** (explicit content after *t* frozen byte steps): augmenting loses it (0.12 at 64);
  overriding keeps it only with full protection, which stops the recurrence carrying earlier bytes; partitioning
  (byte columns 3..13, explicit 14..31) keeps it exactly at 256. The partition is the principal policy.

## Commitment and causal integrity (R14C)

- **The R13 composition soft-to-hard gap is route commitment alone.** Relaxing only the retrieval decisions
  reproduces the soft accuracy; relaxing retention, operand source, publication or copy changes nothing.
- **Evidence stimulation served near chance** because training weighted it by a route probability that collapsed to
  about 0.015 while the model enlarged the payload to the cap; serving then thresholds the route away. Serving with
  the training weighting restores local accuracy to 1.0.
- **Training with sampled route decisions closes that gap.** On the composition mix, straight-through decisions
  reach hard accuracy 0.72 on operand lookup, 0.79 on update and 0.23 on the held-out chain (expected-plan training:
  0.53, 0.71, 0.06; mixed 0.57 against 0.60) with a mean soft-to-hard gap of at most 0.013 on the composition
  families; annealed route probabilities reach 0.77, 0.77 and 0.04 with a mean gap of at most 0.045. Expected-plan
  training leaves 0.24 on update.
- **The straight-through gradient estimate itself is often poor:** against the exact expected-plan gradient at the
  trained weights its relative bias reaches 2e6 and its mean can point the other way (a sampled-off gate passes
  through normalizations of zero vectors), mostly for weights not trained with it.
- **Training the stimulation with hard selection and a plain straight-through gradient diverges** on every seed: the
  unclipped gradient norm passes float32 range after 64, 88 and 70 steps (no element is non-finite). The gate
  multiplies the raw payload before the cap, so a closed gate's backward pass treats a payload that has grown to
  39-91 embedding RMS as added uncapped. The estimator with the gate after the cap (a separately declared assay;
  forward values bit-identical) keeps a median norm of about 0.4 over 200 steps (`stimulation_gradients.json`).
- **The bounded estimator closes the stimulation discrepancy on every seed:** hard serving reaches local
  0.99-1.00, lookup 0.99, chain 0.83-0.85 and mixed 0.78 with a soft-to-hard gap of at most 0.01, and register
  recall on two seeds (0.96, 0.92; seed 7 0.07). Its gate stays open at every position (route probability 1.0).
- **Annealed stimulation commitment closes the gap on one seed of three.** Seed 7 commits (route probability 1.00;
  local 1.00 and register 0.995, soft equal to hard). Seeds 40001 and 123 settle at probability 0.46-0.48, just
  under the serving threshold: hard serving drops the stimulation (local 0.35 and 0.16) while soft accuracy is
  1.00.
- **Resident evidence reaches predictions through page indices** (operand values, retrieved memory values) as well
  as codes; ablating HARP or APRA does not sever it. The R13 no-faculty control kept resident reads, so it is not a
  resident no-access control; R14's controls remove the reads themselves.

## Learned explicit memory (R14D)

*All arms complete (three seeds).*

- **Direct control learns what indirect stimulation did not:** associations (load 1 to 16) 0.99-1.00, register
  recall 0.97-1.00, retention over 128 bytes 0.98-1.00, with associative-state removal dropping them to chance.
- **Held values are overwritten.** Register-then-lookup 0.13-1.00 and delayed recall 0.06-0.20 fail the gates: the
  controller writes on many positions, later writes hit the constant cell holding the value, and with oracle pages
  (which make those writes empty) seed 40001 recovers 0.92 (`held_value_diagnostic.json`).
- **Selective erasure is not learned** (erase operations almost never performed).
- **Local and lookup prediction regress** (0.77-0.88): the memory configurations drop the publication register
  R13 used for the previous byte, and the controller writes on almost every local position instead.
- **Lookups go through a second, unpriced retrieval path.** The controller writes a retrieved value and reads it
  back on 90-96% of positions while the route takes hops on at most 1%; blocking the retrieved source lowers lookup
  accuracy from 0.77-0.84 to 0.43-0.52 (`value_retrieval.json`). This is direct value copying, not refinement, and
  it can carry one hop only (two-hop 0.01).
- **Controls:** with oracle operations associations, registers, erasure, composed and delayed recall are exact (1.00; mixed
  trajectories 0.74, local 0.85), so the learned
  composed-recall failure is not a capacity or readout limit. Fixed (write and read every byte), random and
  no-access arms stay near chance on associations (at most 0.43, 0.16 and 0.19); learned exact control beats fixed by
  0.24 and random by 0.33 on mixed memory. Dense addressing is not better than exact on unseen keys (0.98, 0.84,
  0.97 against 0.99, 0.93, 1.00), so the hybrid arm's predeclared condition is not met.
- **Authority policies in training** (same controller and task): augmenting keeps associations at load 4 at only
  0.51 and retention over 128 bytes at 0.07 (byte writes erase explicit content); overriding keeps them (0.98, 0.95)
  but loses local and lookup prediction (0.44, 0.28) because protecting the state stops the byte recurrence; the
  partition has both (1.00, 0.99 and 0.83, 0.80), with a soft-to-hard gap of 0.016 against 0.055 and 0.086.
- **Operation price 0.05** (amendment arm) holds values better (register-then-lookup 0.67, delayed 0.34, erase
  0.91 on average) at the price of retention over 128 bytes (0.85) and a soft-to-hard gap of 0.13; its gates still
  fail.
- **Curriculum training** (isolated operations, then mixed trajectories; separately declared) does not fix composed
  recall (register-then-lookup 0.10-0.35, delayed 0.06-0.31) or the unnecessary writes, and lowers lookup to 0.60;
  associations stay at 1.00.
- **Direct against indirect under matched conditions:** R13's feedback-only stimulation and latent evolution hold one
  register (0.77-0.90 and 0.16-1.00) but not associations (0.05-0.38 at load 4, against 1.00 for direct control);
  they keep local and lookup prediction (0.90-1.00), which the explicit-memory configurations partly lose.
- **Temporal credit:** immediate operation supervision alone learns near-oracle timing (write and read recall 1.00,
  unnecessary operations at most 0.2% on mixed trajectories). Delayed prediction utility, counterfactual write credit
  and counterfactual read credit alone each stay at chance. The combined principal writes unnecessarily at 28-41% of
  mixed positions and almost never erases, so the extra credit terms cost precision. No learned arm passes composed
  recall on all three seeds (supervision alone: register-then-lookup 0.32-0.78, delayed 0.06-0.15).

## Second hop (R14E)

- **Localization (R13 weights):** the selected compact model is exact with gold pages on every seed; its learned
  two-hop accuracy follows the second page's top-1. The composition model never takes two hops on two seeds, so a
  second hypothesis is never integrated there, although the value is decodable from the latent.
- **The frozen readout can express the second value** in every model (oracle integration 1.0); 48 extra pages
  change little; with a contradicting page of the same key the answer follows the read's candidate order.
- **The content successor was selected on seed 1 (0.91) and does not qualify** on the evaluation seeds: two-hop
  0.61, 0.83, 0.79 against R13's 0.79, 0.68, 0.90. Its second-page retrieval (0.95-0.98) and two-hop answers
  (0.95-0.98 when taken) are fine; it takes the second hop on only 63-82% of the positions that need it.

## Operand selection and retrieval (R14F)

- **Complete-span supervision qualifies** (unseen identities 0.95-0.98, complete spans 0.99-1.00); the opt-in
  exact key check resolves anagrams that the order-blind page encoding cannot (top-1 1.0, accuracy 0.93-0.98)
  without changing other variants. Identities built from never-trained bytes stay at 0.64-0.71. At 1,024
  candidates the mean loss against 32 is 0.050, at the 0.05 limit (two seeds lose 0.06 and 0.09). Supervised
  selection is the labelled diagnostic arm.
- **Supervision does not transfer to autonomy:** the predeclared principal (supervision annealed to zero) falls to
  complete spans 0.48-0.66 and unseen accuracy 0.65-0.91, and loses 0.10 at 1,024 candidates; fully autonomous
  selection fails on one seed (0.63). Autonomous operand selection is not learned.

## Temporal addressing (R14G)

- **Composing the address from recent operands is justified.** The contextual task's two-byte identities either
  share their second byte or swap their order. The displaced and multiscale compositions reach 1.00 on every seed;
  the address of the current byte alone, the subspace composition and the history control (history available but
  not composed into the address) reach 0.75-0.78, and 0.54-0.60 on identities sharing their second byte. The margin
  over both controls is at least 0.22 on every seed (predeclared 0.10). Swapped order is 1.00 for every arm.
- Retention over 16 bytes is at chance for every temporal arm (0.00-0.08): the contextual mix trains no retention.
  Composing from the preceding orientation reaches 0.94-0.97 on the contexts but lowers plain associations (load 4
  0.48-0.90), so the displaced composition remains the best.
- Geometry and TBCC conditioning reach decisions only as integration messages, never address construction, and the
  memory fixtures publish no temporal signal, so their effect on address separation or retention is not evaluated.

## Internal evolution and event semantics (R14H)

- Direct operations and reads run no frozen block and change no byte position, convolution history or recent
  bytes; the R13 latent transition runs the block once and advances the convolution history. Proposals are
  revision-bound; stale, duplicate and contradicting proposals are refused; APRA proposes orientation revisions
  without touching recurrent state.
- **Learned byte-free evolution does not learn associations:** the R13 latent transition with learned stimulation
  learns local and lookup prediction but not associations (load 4: 0.05-0.34) and registers only on some seeds
  (0.16-1.00); direct operations learn them (1.00) and run no recurrent block.

## Frozen faculty compatibility (R14I)

- Random frozen faculties have a full-rank orientation (participation about 49 of 128) but forget a byte within a
  few steps; synthetically pretrained ones keep it for 64 steps but through an orientation of rank 5-11, where the
  capped correction reaches only 0.58-0.91 of targets.
- **On the synthetically pretrained faculties the principal keeps values but not associations:** registers and
  retention to 512 bytes are exact (1.00), associations at load 4 are 0.13-0.33 and local and lookup prediction
  0.03-0.30. The fixed input calibration adds 0.02 on mixed memory, below the predeclared 0.05, so calibration is
  not supported. The bounded learned calibration does not help either (mixed memory 0.17 against 0.16). Historical trained
  weights stay BLOCKED.

## Integration (R14J)

*Complete for the predeclared arms (27 runs) and the retrieval-path assay (6 runs).*

- **R13 stays selected.** The integrated principal (publications kept, memory price 0.05, 6,000 steps, selected on
  seed 1) does not reproduce its seed-1 result (mean over tasks 0.82 on seed 1, 0.68 on the evaluation seeds). It
  gains associations at load 4 (0.37, 1.00, 1.00 against at most 0.12), registers (0.97-1.00 against 0.10-0.15) and
  mixed memory (0.32-0.66 against 0.28-0.31), and fails retrieval (one-hop 0.06-0.18, two-hop 0.05-0.07; it takes no
  hops) and composed recall (register-then-lookup 0.06-0.14, delayed 0.01-0.21).
- **The integrated mix does not teach retrieval to R13's configuration either:** one-hop 0.04-0.07 against 0.90 on
  R13's own mix. The same-suite comparison therefore says nothing about retrieval, and the promotion rule's
  comparison with R13's recorded values is the meaningful one.
- **The limitation is learning, not the operator, capacity or readout.** With oracle memory operations the same
  integrated model solves composed recall (1.00) and learns routes (one-hop 0.89-0.91, two-hop 0.73-0.95, second-page
  substitutions followed 0.97-0.99). Random operations and no memory access stay at chance on associations.
- **Plain explicit memory beats the integrated principal** (no publications, price 0.01: mean 0.76 against 0.68).
  The predeclared selection rule, a mean over tasks in which lookup's local positions dominate, barely weighted
  retrieval.
- **Learning rate (separately declared assay):** at lr 0.001 the seed-1 candidates learn retrieval (one-hop
  0.93-0.95, two-hop 0.51 at 6,000 steps) but lose the predeclared mean rule (0.81 and 0.79 against 0.82), so they
  did not run on the evaluation seeds.
- **Retrieval-path assay (separately declared):** pricing retrieved-value writes gives one-hop lookup 0.49, 0.14,
  0.88 and removing that source 0.05, 0.07, 0.78, against 0.17, 0.18, 0.06 for the principal. Both arms keep
  associations, registers and local prediction (1.00), but two-hop stays at chance (0.02-0.06) and unseen one-hop at
  0.03-0.10; route hops are taken on lookup mostly by seed 40001 (0.28-0.33 per position, other seeds 0.00-0.08).
  Neither arm meets the promotion rule. Where an arm takes hops, APRA removal costs lookup accuracy (route-only
  seed 40001: 0.92 to 0.67).
- **Zero-price control** (amendment): without operation or hop prices the principal takes both hops at every
  position and recalls more composed values (register-then-lookup 0.26-0.85), but one-hop lookup stays at 0.47-0.87
  and two-hop at chance.
- **APRA does not participate in the principal** (removal changes nothing), and removing resident evidence moves
  its lookup entry only from 0.67 to 0.65 (its few one-hop answers, 0.14, fall to 0.06). Soft accuracy exceeds hard
  by at most 0.015 on every composition.
- **Economy:** necessary retrieval recall 0.00, necessary write recall 0.64, erase 0.04, read 0.82; unnecessary
  rates at most 0.02.
- **Operand lookups** (diagnostic, 299,563 parameters, over budget) reach unseen one-hop 0.89-0.92 but still do not
  learn route retrieval (0.16-0.31) or composed recall.

## Runtime, swarm and retirement (R14K)

*Measured on an idle 4-core CPU (one torch thread unless stated; `runtime_performance.json`,
`native_specialization.json`, `swarm_conservation.json`, `retirement_memory.json`).*

- **The complete-byte targets are not met.** Traced p50/p99: core direct 0.89/1.08 ms (0.75/1.0), relational direct
  1.70/3.44 ms (1.0/1.5), relational adaptive 1.82 ms p50 (1.0). With explicit memory: direct 4.13/7.01 ms,
  adaptive 5.27/5.71 ms.
- **Explicit operations run no frozen block:** direct read 0.21/0.36 ms, write 0.59/0.74 ms, erase 0.51/0.64 ms,
  against 0.76/1.25 ms for R13's latent transition (write 1.3x faster at p50, below the 2x target; read 3.6x). The
  operator itself takes about 0.09 ms; validation, state cloning and commitment take the rest.
- **The memory byte pays for more than the memory:** the controller (0.24 ms p50) and the partitioned byte step
  (0.65 ms traced, against 0.31 ms for the canonical step), and it reads a candidate retrieved value at every
  position whether or not a write uses it.
- **Specializations** (bit-exact): one-hot keys written directly (16 against 105 microseconds) and batched operator
  calls (4x at 16 drones, 2.4x at 64). No native (non-traceable) path was added.
- **Swarm:** 1,024 resident drones; the memory swarm reaches 600-650 direct actions/s from 64 drones up (R13:
  4,400-5,600), with 61 KB marginal idle RSS per drone (R13 54 KB), one parameter copy, no bank materialization and
  swarm results equal to single drones bit for bit (`q14_memory_contracts`).
- **Retirement:** no retired object stays alive and tensor bytes are flat; late in the run RSS grows 59-77 KB per
  64-drone cycle (R13 76 KB), and trimming returns about 5.6 MB.
- **CUDA and the Blackwell target stay BLOCKED** (no device).

## Protocol notes

- The training container restarted at about 15:00 UTC on 25 December. The queue was restarted from the same
  checkout: finished runs were kept (their `src/` is unchanged) and the four runs in progress were trained again
  from scratch with the same seeds.
- The substitution test ran the random-operation control without its operation rates, so
  `integ_random_ops/seed40001` failed after training. The fix (commit `60ab066`, evaluation only) was applied to the
  queue checkout at 15:33 UTC; the random-control runs and every later integrated run were evaluated with it.
- Assays declared after observing results are separate and dated in `predeclared_gates.json`: the training
  configuration and operation-price amendments (before the principal and integrated runs), the integration learning
  rate, the retrieval paths, the curriculum and the bounded stimulation estimator. The arms they follow stand.
- The integrated unseen one-hop gate is measured on unseen operands, which the budget-matched principal does not
  train (only the over-budget operand lookups do).
- Hypothesis revision and byte-free internal evolution are not part of the integrated evaluation, and geometry and
  TBCC conditioning never enter address construction, so those interactions are not evaluated.
- A second container restart (found at 00:34 UTC on 26 December, after the session had stopped on a usage limit)
  killed the final qualification during `q7`; it was rerun from the start and finished at 01:09.
- Override-policy commits are serial in the swarm. The final qualification receipts are in
  `evidence/R14/qualification/`; earlier receipts were not rewritten.

