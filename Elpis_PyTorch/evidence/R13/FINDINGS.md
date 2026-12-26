## R13 findings

All numbers are held-out accuracy with hard serving decisions, seeds 40001, 7 and 123 unless one is named.
"Meaningful" is the predeclared threshold (local 0.55, retrieval and recall kinds 0.531, temporal and
geometric 0.75). Full tables are in `RESULTS.md`; raw runs are in `runs/`. CPU only, synthetic fixtures,
deterministically initialized frozen faculties unless a row says otherwise.

### Reference and boundary (R13A)

The 37 reference runs reproduce R12 exactly (every reported accuracy delta is zero). The two files changed outside `Elpis_PyTorch/` for CI
maintenance are recorded as narrowly authorized exceptions (`authorized_maintenance.json`,
`repository_conservation.json`).

### Compact computational economy (R13B)

A hop cost of 0.05, selected on seed 1, gives macro accuracy 0.515 against 0.427 at zero cost, one-hop 0.902,
two-hop 0.788, local hops near zero and 59% fewer executed MACs per position. The every-seed two-hop gate
fails: seeds 0.79, 0.68 and 0.90 against 0.70.

### ERSA stimulation on the full task mix (R13C)

The predeclared configuration under test (evidence stimulation and feedback stimulation together) fails its
recall gates: register 0.07, 0.06, 0.40; register-then-lookup and delayed recall at chance. The same
combined configuration trained without ERSA recurrence also stays at chance (0.03 to 0.07).

Feedback stimulation alone (`orient.stimulate`) behaves differently. It is not the configuration under test,
so nothing is promoted on it:

- The register family is answered at 1.000 on all three seeds, and the one-letter retention probe holds to
  128 bytes (0.81, 0.97, 1.00 at H=128; training positions stay below 48, so 64 and 128 extrapolate).
- The information is carried by the ERSA recurrence: neutralizing recurrence drops the pooled register score
  from 0.63 to 0.08, and neutralizing the APRA/state register changes it by about 0.03.
- Local prediction (0.998) and one-hop retrieval (0.976) are kept. Two-hop retrieval falls (0.08 to 0.29,
  against 0.25 to 0.94 without stimulation).
- Register-then-lookup and delayed recall stay at chance (0.05 to 0.12).
- Recall inside mixed rows, where the row also asks for a later key, stays near chance (0.02 to 0.15). The
  pooled register score (0.63) averages the two. The reading that the orientation holds one item at a time is
  an interpretation, not a measured capacity curve.

Controls (seed 40001 only): fixed and random stimulation at every position destroy retrieval (0.04, 0.05)
and damage local prediction (0.76, 0.19).

### Learned byte-free state evolution (R13F, learned part)

`orient.evolve` applies the stimulus as its own ERSA transition, with no byte, instead of adding it to the next
byte. The gate arm (`stim_internal`) recalls the register on one seed of three (pooled 0.04, 0.04, 0.61). On
that seed the register family is answered at 0.91, register-then-lookup at 0.48, and removing `orient.evolve`
drops the register score by 0.48. The learned gate fails.

That arm also carries the `observe.stimulate` gap below, so a follow-up without it was added after the gate
arms ran (`stim_internal_feedback`, not a gate arm). It fails on all three seeds (register 0.07, 0.04, 0.09),
while the same orientation feedback added to the next byte reaches 1.00 on the register family. Applying the
feedback byte-free did not learn the write that applying it with the next byte learned. The cause is not
established. The mechanical qualification of byte-free execution is separate (`q13_evolution`) and says nothing
about learning.

### Temporal credit for publication, retention and recall (R13D)

Recall is read at every position, so recall timing is not learned by any arm; the arms differ in who decides
what is written and when.

| arm | register | register-then-lookup | delayed | local | H=64 | H=128 |
|---|---|---|---|---|---|---|
| saved compact weights, no further training | 0.18 | 0.09 | 0.08 | 0.982 | 0.02 | 0.05 |
| oracle publication timing | 0.97 | 0.97 | 0.89 | 0.78 | 0.97 | 1.00 |
| fixed publication rule | 0.30 | 0.08 | 0.06 | 0.75 | 0.07 | 0.07 |
| random publication | 0.17 | 0.09 | 0.07 | 0.79 | 0.03 | 0.06 |
| learned publication, counterfactual credit | 0.16 | 0.08 | 0.07 | 0.79 | 0.13 | 0.10 |
| learned operand retention (selected) | 0.93 | 0.39 | 0.24 | 0.988 | 0.95 | 0.92 |

- With oracle timing the published content supports recall, so the missing part is the timing: neither the
  R12 weighted publication credit (the saved weights) nor counterfactual credit learned it.
- Learned retention of byte operands does learn when to keep. It passes register recall, H=64 and H=128
  retention, the gain over fixed and random publication, causality (neutralizing the register drops recall by
  0.44 on average) and local regression. Register-then-lookup (0.56, 0.09, 0.52) and delayed recall
  (0.31, 0.10, 0.31) fail; seed 7 is at chance on both.
- Removing `state.copy` changes nothing measurable. Removing `state.operand` drops register-then-lookup and
  delayed to chance and also drops local prediction to 0.11 to 0.23: this arm routes local prediction through
  the retained operand, and neutralizing the register does the same.
- Neutralizing the ERSA recurrence at evaluation leaves register recall at 1.00 and raises
  register-then-lookup and delayed recall on two seeds (to 0.69 and about 0.53). Interference from the
  recurrent state is a possible reading; it was not tested further and nothing was selected on it.
- Executed MACs per position are 10 to 20% above the compact configuration (587k to 647k against 526k
  to 543k).
- No future information and fixed-size state are checked by `q13_extension` in the final qualification.

### Generalizable retrieval (R13E)

Identities are strings of one to three capital letters. "Unseen" means strings absent from training; their
letters occur in training. The operand lookups (`orient.lookup`, `decide.lookup`) build the query from the
identity bytes with the frozen page encoder.

- Five of six gates pass. Unseen one-hop is 0.96, 0.88, 0.88 and within 0.04 of familiar identities; with 32
  extra pages and prefix distractors it is 0.84; removing HARP takes it to 0.05. Unseen two-hop is 0.64 on
  average, but seed 40001 never learned to query the retrieved value and scores 0.09.
- Beyond the predecessor's 64-candidate bound the gate fails: 0.85 at 80 extra pages and 0.77 at 256, against
  0.91. The successor read ranks every same-cue page, and an exact identity query always ranks its own page
  first. The loss is in the learned choice of what to query: the exact identity is queried on 8 to 61% of
  queries, otherwise a partial span that wins among few pages and not among many. This is post hoc.
- R12's unseen-key failure is reproduced on bytes never seen in training (post hoc): the learned query reaches
  0.68 on new strings of known letters but 0.12 on never-seen bytes (chance 0.06). The operand lookup reaches
  0.93 one hop on never-seen bytes (0.82 on single bytes) and 0.48 two hops.
- The frozen page encoder is order-blind within eight-byte groups, so anagrams share a key (98% of familiar
  identities have one). Libraries never hold two anagrams; content retrieval cannot separate them.

### Compositional reasoning (R13G)

Learned relationship selection (operand lookups, operand retention and copy, feedback stimulation)
against R12 predefined plans, a fixed relationship sequence, random selection, an oracle control and a
control without faculty access. `recall_chain` (a pointer identity retained and resolved through two
lookups) is never trained.

| composition | learned (mean; 40001, 7, 123) | predefined | fixed | random | gate (>= .531) |
|---|---|---|---|---|---|
| retain, then look up | .734 (.84 .76 .60) | .117 | .328 | .073 | PASS |
| update (most recent identity) | .714 (.96 .47 .71) | .141 | .320 | .060 | PASS |
| two-hop lookup | .328 (.05 .11 .83) | .100 | .102 | .136 | FAIL |
| held-out chain | .060 (.04 .08 .06) | .156 | .039 | .052 | FAIL |

Gains over predefined (+.33) and random selection (+.38) pass, and unseen identities pass for both
trained compositions (.68, .76). The learned arm keeps local (.99), temporal (1.00) and register (.74).
On the held-out chain it does worse than the predefined plans.

The learned arm's recall-then-lookup and update are .73 and .71 as served but .96 and .95 with
probability-weighted (soft) decisions: its relaxed retention gates and source choice do not commit
cleanly to hard decisions. Which one is responsible was not isolated.

**The declared HARP and APRA ablations do not reach this solution.** They lower the composition mean by
about .05-.06 (gate .25): FAIL. The recall and update answers are a value byte that `observe.retain`
reads from the selected page through its index and `state.copy` moves into the decision latent; neither
uses the retrieved code or APRA refinement. Ablating `observe.retain` removes it and ablating
`state.copy` takes most of it. A post hoc ablation that makes every resident read return no page drops recall and update to chance (.05,
.05): the learned compositions do depend on resident evidence, through the retention path, not through
APRA.

**The study's no-faculty control was not one.** It removed the retrieved code, APRA and recurrence but
kept the index path, and reached .71 recall and .66 update. Retrained with every resident read
returning no page (post hoc), it is at chance: recall .09, update .03.

**Where two hops fail.** With oracle routes, writes and pages the learned arm scores 1.00 on recall and
update but .00-.11 on the held-out chain and .09, .13 and 1.00 on two-hop: finding the second page is
not the limit; using it is.

**Stimulation.** The declaration allowed feedback stimulation only if R13C qualified it. R13C's arm
under test failed, while its feedback-only arm met the register and retention criteria; I included it on
that reading. It carries weight: ablating `orient.stimulate` lowers local prediction from .99 to .10-.19
and recall-then-lookup from .73 to about .30.

**Holdouts.** R12's never-trained `register_chain` stays at chance for every arm (.01-.09). At twice the
trained length, recall-then-lookup (.91, .85, .39; .84, .76, .60 at the trained length) and update
(.90, .60, .80; .96, .47, .71) mostly hold and the chain stays at chance. Not measured: chains longer
than two hops, unseen task mixtures, changed evidence order.

### Frozen faculty compatibility (R13H, diagnostic)

Synthetically pretrained frozen faculties reach macro 0.22, 0.44, 0.22 against 0.52, 0.49, 0.53 for random
ones.

- The information is not lost: a linear probe reads the register letter from the pretrained orientation at 64
  bytes (1.00, against 0.05 to 0.08 for random). The pretrained orientation has effective rank about 5 (28 for
  random), a constant offset three times larger, and a confident direct output (top probability 0.36 to 0.96
  against 0.007) that integration has to override.
- Temporal targets: on seeds 40001 and 123 a correction fitted per position reaches only 0.00 to 0.07 through
  the frozen readout, even at four times the cap, and the gradient reaching the latent is about seven times
  weaker than on seed 7. No correction was found that expresses those targets at this integration point. Local
  and lookup targets are expressible (0.94 to 1.00), so their failure lies in what the trained interfaces
  learn.
- Fixed input calibration (whitening of `h` and `z`) raises the pretrained macro by 0.14, to 0.44. It does not
  count as supported: the predeclared check also required the calibrated random arm to stay within 0.02 of the
  plain one, and it moved by +0.026, in the favourable direction.
- Geometry: random towers have a zero temporal code, and the geometric task stays at chance (0.51). With a
  synthetic nonzero code it is learned (1.00) and removing geometry returns it to chance. The R12 geometry gap
  on random towers is signal availability. The synthetic code is not a pretrained asset.

### Runtime (R13I)

One drone at one thread, complete action (hypothesis and commitment), p50 / p99 in milliseconds:

| path | eager (R12 execution) | traced | speedup | R12 published |
|---|---|---|---|---|
| core direct | 2.21 / 2.71 | 1.17 / 2.13 | 1.9x | 1.35 |
| relational direct | 5.95 / 6.67 | 2.22 / 2.65 | 2.7x | 3.54 |
| one hop | 9.40 / 10.61 | 3.74 / 4.44 | 2.5x | 5.59 |
| two hops | 12.94 / 13.93 | 4.95 / 5.90 | 2.6x | 7.61 |
| adaptive (trained policy) | 6.08 / 13.61 | 2.32 / 5.15 | 2.6x | |

- The one- and two-hop 2x targets pass against the R12 path measured in the same run. Against R12's
  published numbers the gain is only 1.5x: the unchanged eager core now runs 1.64x slower than R12
  published, with no core code changed. The container has restarted onto different virtual CPUs during
  the programme, so timings from separate runs are not comparable.
- The core targets (p50 .75 ms, p99 1 ms), the relational direct targets (1 ms, 1.5 ms) and the
  sub-millisecond complete byte all fail.
- The specialization is TorchScript tracing inside the per-item exact mode: the same operators without
  the mode's Python dispatch, bit-identical. No C++ operator was added: the traced two-hop action still
  makes about 3,300 operator calls with no dominant kernel. Packing faculty projections and static
  execution descriptors (I1) were not implemented beyond R12's shared representation per faculty.
- In the eager two-hop action the largest components are APRA refinement (2.2 ms), the recurrent step
  (1.9 ms) and the faculty projections; the resident read is .37 ms per hop.
- Internal events: transition 1.82 ms, reflection 1.63 ms (p50). Operand-lookup actions 3.56 ms p50,
  8.49 ms p99. The bounded exact read takes .23 ms at 16 same-cue candidates and .34 ms at 1,024 (the
  read carrier holds 4.5 derived bytes per raw byte; the persistent context with address banks is R12's,
  41.25 per appended byte, unchanged).
- CUDA: blocked, no device. No GPU performance or parity is claimed.

### Shared swarm (R13J)

1,024 resident drones over one frozen tower and one relational substrate, 4 threads, the trained compact
policy (adaptive workloads never use oracle routing; forced workloads fix hops through the route biases).

| workload | peak actions/s | at active | p50 / p99 there (ms) |
|---|---|---|---|
| core only | 9,231 | 256 | 26 / 28 |
| relational direct | 4,022 | 256 | 64 / 67 |
| one hop | 1,598 | 256 | 159 / 163 |
| two hops | 1,005 | 128 | 127 / 131 |
| adaptive (trained policy) | 2,775 | 256 | 79 / 96 |
| mixed trajectories | 1,421 | 256 | 136 / 189 |
| internal evolution | 1,137 | 256 | 205 / 237 |
| observations during evolution | 547 | 256 | 453 / 476 |
| long, divergent contexts | 1,309 | 1024 | 651 / 887 |

- Throughput saturates at 128 to 256 active drones for most workloads; more active drones add only
  queueing. Completions over one second occur only that way, at 512 to 1,024 active (observations during
  evolution: 1.85 s p50 at 1,024, about 2,000 requests pending); no single operation takes a second.
- The adaptive policy peaks at 2,775 actions/s. R12's dense policy, which retrieved twice on every byte,
  peaked at 1,563 (same VM image, not the same run).
- One shared copy of 3.61 MB of parameters (3.65 MB with the internal-evolution extension), none per drone.
  Each drone holds 18.4 KB of recurrent state and orientation, 272 B of register and operand, and 512 B of
  pending transition; marginal idle RSS per resident drone is about 54 KB at 1,024 (77 KB with 512 appended
  pages, which share identical segments).
- Cancellation before execution, backpressure at 64 pending, and retirement with a pending request behave
  as specified; after retiring all drones none remain. Process RSS does not return to its pre-admission
  level; allocator retention is the likely reason but was not checked. Stale internal transitions are
  dropped (`q13_evolution`).
- Jain fairness is 0.87 or higher at every level. The long-context setup took 0.69 s per drone to append
  its pages.

### A training and serving gap in `observe.stimulate`

`observe.stimulate` weights its stimulus by the route probability while decisions are soft (training) and by
the hard decision when serving. R12 trained at zero hop cost, where the two agree. At cost 0.05 the route
probability falls, the model compensates with a larger stimulus, and serving drops it: evidence stimulation
alone scores 1.00 on local prediction in soft mode and 0.13 to 0.20 when served. `orient.stimulate`
has its own gate with no cost and shows no such gap. The predeclared arms were left as they were;
this affects every arm that includes `observe.stimulate` (evidence, both, internal, oracle timing,
no-recurrence).

### Protocol notes

- Gates were committed (25628d9, 09:48 UTC) after the first reference and calibration wave had started and
  before any principal run had finished.
- Mixed training rows are 48 bytes long; `predeclared_gates.json` says training positions stay below 32,
  which holds for the other families only. The gate text was not changed.
- `stim_evidence` timing variants equal its learned variant, because that path ignores the timing override.
