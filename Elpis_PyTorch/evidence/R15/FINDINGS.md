# R15 findings

Code behind each result set: calibration `e97708c`, follow-up `83f3c8a`, confirmation training and evaluation
`8af08a4`; diagnostics, gates and latency use the delivered code. CPU FP32 on 4 virtual cores; no CUDA device, so
accelerator evidence is BLOCKED. Numbers are means over evaluation seeds 40001, 7 and 123 unless a seed is named.
Full tables are in `RESULTS.md`.

## Outcome

Mechanics PASS. Preservation, depth, composition, causality and selection FAIL on all three seeds. R13 compact
stays the selected reference and R15 stays opt-in. Nothing here is a production qualification.

## Qualification

Full `run_all.py` on the tested commit `a505e6d` from a clean worktree with `OMP_NUM_THREADS=1`: 984/986 checks,
36 blocked gates (no CUDA device or unpublished assets), receipts in `qualification/`. Every predecessor suite
has the same passed, total and blocked counts as before R15 (945/947, `qualification_baseline.json`); the two new
suites pass 26/26 and 13/13. The only failures are the inherited `q6_experts` contribution gates, unchanged:
`delay4/seed40001` (held-out gain .029) and `delay4/seed7` (.044), both below 5%.

## References reproduced

R13 and R14 checkpoints were regenerated locally (`reference_reproduction.json`). R14 integrated two-read
accuracy is .055/.071/.057 (seeds 40001/7/123; programme .055/.071/.049) and one-read .061/.174/.165
(.061/.170/.181); with oracle operations two-read is .811/.953/.732, matching exactly. R14E's forced second
answer is .92-.98 while it continues only .64-.83.

## What the control path gained

* Against R13 compact (250,185 trainable), R15 (273,896) does memory work R13 cannot: register .997 (R13 .177),
  register-then-lookup .606 (.087), association load 16 .979 (.040), retention over 512 bytes .979 (.078),
  snapshot .879 (.060). It also reports "unresolved" on looping and 17-read tasks in .47 of cases, an outcome
  R13 does not have.
* Against balanced R14 (R15's data, learning rate and curriculum; its own losses): two-read chain .805 against
  .302 (seed 40001 paired +0.756 [0.690, 0.825]), works and lives .48 and .50 against .04 and .06.
* The predeclared architecture claim (a gain on both matched two-read tasks) is not established: two-read chain
  gains +.66 to +.76 on every seed, but held-out register chain differs by +.07, +.21 and -.06.

## What it lost or did not reach

* **Preservation.** Local .784 against R13's .991 (balanced R14 .931). Integrated floors missed: one-read
  .736/.874/.763 (0.85), two-read .691 on seed 123 (0.70), route recall .772/.896/.762 (0.90),
  register-then-lookup .370/.927/.505, delayed .180/.023/.109, erase .567/.607/.612, live .141/.617/.238
  (0.85 each). Unnecessary requests, association load 4, register, retention 128 and overwrite pass.
* **Depth.** With start and count supplied, 16 reads: cyclic .215/.320/.344, distinct records .746/.672/.645
  (0.95). Autonomous: depth 4 .289/.277/.340 (0.85), 8 .176/.195/.313 (0.80), 16 .078/.055/.125 (0.70).
  Counted walks stay near zero, and the depth-2 and depth-4 checkpoints do not extrapolate.
* **Composition.** Held-out register chain, register chase and reversed relation are at most .03, unseen chase
  nodes .29–.38, unseen walk cycles at most .008. Both-correct change pairs .36–.49 (0.75); invariance to
  irrelevant edits .98–1.00 passes. Missing support is reported unresolved in .10–.45 of cases (0.95). Exact
  multi-byte answers are essentially zero.
* **Causality.** Removing APRA (joint drop .28–.34), resident access (.73–.87) or explicit memory (.25–.87)
  damages the tasks built to need them. Removing revision feedback changes nothing (.008–.028), so the revision
  path is unused. On seed 7 the permuted bridge drops answers by only .19, and on seed 123 removing APRA moves
  the register control by .031 (bound .02).

## Why

1. **Stopping is the main depth failure.** On depth-4 chase (served .30), gold source, pages and stop reach .97;
   gold source and pages with the model's own stop .49. Supplying the count takes depth 16 from .09 to .65; supplying the
   start does almost nothing.
2. **It often does not query.** Route recall is .76–.90: a large share of questions that need a read are
   answered without one.
3. **The learned transition is field copying.** Later reads equal "read the page keyed by the last value byte"
   in 99.7–100% of cases (`copy_agreement.json`). An identity bridge is better than the learned one (depth 4 .37
   against .30, works .52 against .45), and the arm trained with fixed copying beats the learned arm (depth-4
   answers .45 against .31). APRA is needed for retrieval to work at all, but adds no composition beyond copying.
   Where a simpler solution does at least as well, it is the preferred one.
4. **Revision and early recall are unused.** No-feedback and final-recall (memory visible to Act only) change
   nothing, and the live traces show no revision.
5. **Memory timing limits recall.** Gold memory operations take register-then-lookup to 1.00 and live to .71.
   The arm whose operation labels are annealed away reaches delayed .90 and register-then-lookup 1.00 (against
   .10 and .61) while losing local (.57) and depth. R15B found conflicting write labels for one observable
   prefix; whether that conflict causes this gap was not isolated.
6. **Join is out of reach.** Combining two observations stays at or below .03 under every oracle: with the right
   pages, stop and memory operations, the readout still cannot produce it.
7. **Training without operation labels collapses** (lookup .06): at this budget the controller needs them.

## Latency, swarm and the 16-read witness

One session, complete byte (request to commit and feedback), seed 40001, one and four threads alike: direct p50 /
p99 is 8.8-9.0 / 9.8 ms for R15 against 5.9-6.1 / 7.0 for R13 and 6.3 / 7.1-11.9 for R14 in the same process;
mixed p50 12.4 ms (R13 9.5, R14 6.2). A byte with all 16 reads takes about 60-70 ms, roughly 3.5 ms a read.
No single-session step exceeds 1 s. The 1 ms and 1.5 ms targets are missed by all three arms on this host.

Exact swarm, warm ticks, four threads: p50 / p99 4.8 / 5.4 ms at 1 drone, 31 / 119 at 16, 72 / 167 at 64,
254 / 661 at 256, and 1.19 / 2.45 s at 1024, where 7,603 warm bytes exceed 1 s (flagged). Throughput rises from 30
to 538 bytes/s. The first two ticks carry one-time
start-up work (up to about 0.6 s a tick at small sizes). Per-drone state stays at 19,712 bytes,
peak RSS 535-713 MB (about 0.17 MB a drone), and no request failed. Time outside batched tensor work grows from
4% of wall time at 1 drone to 73% at 1024: Python scheduling is the swarm's limit here.

The scripted witness makes 16 reads and 15 address advances in one committed action (`q15_control`). Learned
runs also reach 16 reads (379-558 of about 23,000 questions per seed). On the 17-read task only 24-26 of 256 read
all 16: most of its unresolved reports come before the cap, and 36-74% of its questions are answered, which is
always wrong there.

## Calibration, and what changed after it

All seven predeclared calibration runs failed four of five floors. The diagnosis (`calibration_diagnosis.json`)
found that the trainer did not implement R15G's per-category loss normalisation, so direct positions outnumbered
queries about three to one, and that one global clip let publication-gate gradients (norm up to 2,173) crush the
rest. The correction was declared in `PROTOCOL_FOLLOWUP_2026-12-26.md` before it ran: four further seed-1 runs,
selection over all eleven. The selected recipe (balanced losses, per-tensor clipping, retrieval-first first
third, lr 1e-3) passes three floors on development graphs (one-read .86, two-read .79, register 1.00); depth-4
chase (.31) and redirect (.34) still fail.

## Estimators

Straight-through page picks follow the exact enumerated gradient closely (median cosine .98–.99, mean .78–.87).
The write gate gets the right sign whenever its hard choice is wrong and no useful signal to sharpen a right one
(`estimator_bias.json`, synthetic read-outs). There is no soft executor, so a hard/soft quality gap is not
defined: training runs the served operations.

## Memory cells (R14 operator, unchanged)

Byte `b` is stored in column `2 + b mod 16`: keys 16 apart share a cell and the later write replaces the earlier
binding. The training keys A–P never alias, each unseen key Q–X aliases one of them, and random keys often do
(`memory_addressing.json`). A read at a write position returns the new value. The association and retention
results therefore hold for keys that do not alias.

## Defects found and corrected

* The missing category normalisation above.
* The memory-oracle diagnostic copied every recalled byte to the output, so `live` and `join` read 0.00 under it.
  Fixed; all interventions were re-run and every other one reproduced exactly
  (`PROTOCOL_ADDENDUM_2026-12-26.md`).
* R14's findings describe dense live value reads at serving. Serving in fact makes no value lookup without a
  proposed write; only training computes one at every position (`q15_diagnosis.json`). R14's evidence is left as
  written.

## Not measured

Negation, free paraphrase, anagrams, never-seen byte values, cue overflow and candidate sets above 64 were not
evaluated for R15. Per-group gradient agreement and loss denominators, correction saturation, address norm and
drift by depth were not logged. Write and erase precision/recall, temporary tensor bytes and a breakdown of
state-copy, encoding and validation cost were not measured. A same-budget joint-from-scratch run exists only at
calibration (`f_balanced_tensor`, seed 1). No accelerator.

## Next boundary

1. A stop decision read from the observed terminal condition: gold stop alone is most of the depth gap.
2. Source choice: questions that need a read must ask for one.
3. Keep R13's local path intact: a position that makes no request should not pay for the control path.
4. Serve plain copying as the transition, or first build tasks that copying cannot solve.
5. Give revision and recall-before-decide tasks that require them, or remove them.
6. Join needs somewhere to hold two observations.
