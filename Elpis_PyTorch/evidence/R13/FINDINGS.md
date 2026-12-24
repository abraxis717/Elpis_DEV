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
