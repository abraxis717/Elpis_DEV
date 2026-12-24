## Findings

All numbers are held-out accuracy with hard serving decisions; means over seeds 40001, 7 and 123 unless a
single seed is named. "Meaningful" is the predeclared threshold (local 0.55, retrieval and recall kinds 0.531,
temporal and geometric 0.75).

### What works

- **Retrieval over frozen faculties.** With deterministically initialized (random) frozen faculties the
  substrate learns one-hop retrieval (0.92; frozen base 0.01, shared residual MoE 0.04, substrate without
  faculty access 0.08). HARP and APRA pass both causal tests (intervention drop 0.85-0.86, trained-without
  gap 0.85). It holds on longer sequences, extra same-cue distractor pages and denser queries, but not on
  unseen keys.
- **Temporal publications** are used (0.998; the intervention drops it by 0.88).
- **Frozen faculties stay frozen.** In every non-joint run the SHA-256 over all frozen parameters and buffers
  is identical before and after training; the optimizer holds relational parameters only.
- **A hop cost makes the router selective and made two-hop retrieval learnable** (arm C trained at hop cost
  0.03, the economy study): macro 0.52 against 0.43 at zero cost, two-hop 0.79 (seeds 0.72, 0.79,
  0.87) against 0.07, hops on local bytes 2.00 to 0.02 and executed MACs per position down 57%. At 0.1 the
  three seeds give two-hop 0.13, 0.73 and 0.82; at 0.3 and above retrieval is abandoned. These runs were not
  part of the predeclared arm selection, which was made at zero cost.
- **Stimulation gives the frozen recurrence a writable memory** (exploratory: `observe.stimulate` is off in
  every gated arm). Trained on local, lookup, delayed and register, register recall is 0.995, 1.000 and 1.000
  (seeds 40001, 7, 123), against 0.34, 0.25 and 0.37 for the same mix without it (post hoc matched control);
  delayed recall was learned on one seed (0.99; 0.11 and 0.23 on the others). The learned register does not
  carry it (zeroing it leaves 0.98-1.00) and neither does retrieval (zeroing the evidence leaves 0.99-1.00);
  resetting or removing the recurrence drops it to chance. Removing stimulation from the trained model also
  breaks local prediction, so that ablation shows dependence, not attribution; the matched control does the
  latter. Not tested with the full task mix.

### What fails

- **Publication writes through the register are not learned.** In the frozen-substrate arms (C, C_small, D, E
  and the hop-cost runs) the recall families (register, register_lookup, delayed) stay at 0.02-0.27 with random
  faculties. With oracle routes and
  writes the same substrate reaches 1.00, 1.00 and 0.91, and 0.97 on the never-trained composition (seed 40001,
  a diagnostic upper bound): the interfaces can carry the computation; learning when to publish and recall is
  the open problem.
- **Routing collapses without a cost.** At zero cost the expected-loss router retrieves twice at every
  position (destination accuracy 0.017 against a 0.9 gate) and is not better than fixed routing.
- **Credit methods.** Gumbel straight-through and REINFORCE do not learn retrieval (0.05-0.08); the value
  regression does (0.92) but not two hops. The only learned routing that reached two hops was the expected
  loss with a hop cost; the other methods were not run with a cost.
- **Geometry cannot be learned with random faculties, by construction:** the frozen temporal code is zero, so
  the conditioned geometric readout is identically zero for either signal. With pretrained faculties the
  readout is exactly the signed code, yet only the seed-7 Tower's substrates learned it (mean 0.45, chance
  0.5).
- **With pretrained faculties, outcomes follow the frozen weights.** The frozen pretrained ERSA retains enough
  for recall (register 1.00 even without the substrate). On the seed-7 frozen Tower the dense and hybrid arms
  learn temporal and geometric (0.88-0.90) and half of one-hop retrieval (0.49-0.51); on seeds 40001 and 123
  temporal and geometric reach only 0.14-0.27, so the means fail (local 0.11, temporal 0.44). The cause is not established; a looser
  integration cap (4 instead of 1, seed 40001, post hoc) did not recover it.
- **Unseen keys:** the learned query does not generalize to identities absent from training (0.07).
- **Sparse experts were not justified.** No single sparse site beat the dense block by the predeclared 0.02 at
  seed 40001 (best: decide, +0.015), and the three-seed hybrid with the sparse bank at decide matches dense
  (0.43 against 0.43 random, 0.30 against 0.32 pretrained).
- **The joint arm does better.** It trains every parameter (989,173 against 336,201, so it is neither a frozen
  result nor parameter-matched) and reaches 0.62 (random) and 0.58 (pretrained) macro, against 0.43 and 0.32
  for the frozen dense substrate.

### Not established

Synthetic fixtures and CPU execution only; no pretrained-Tower reasoning, production or CUDA claim. Retrieval
fails closed when more than 64 resident pages share one cue (the cue is configured, not learned).
