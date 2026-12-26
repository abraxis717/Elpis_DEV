# R15 protocol (predeclared)

Gates and thresholds: `predeclared_gates.json`. Code: `src/elpis_unified/recurrent/`. Calibration uses seed 1
and the dev split only; the three evaluation seeds are used once per arm, after selection. A follow-up not
listed here needs its own dated protocol before it runs.

## Exploratory work done before this declaration

Seed 1 only, dev split only: mechanical smoke tests; one 800-step mixed pilot (most families unlearned:
about 33 steps per family); single-family checks of local (400 steps), lookup (600) and chase (1500). They
set the step budget below. No evaluation-seed or test-split data was generated.

## Configuration note (before principal training)

R15 keeps the R13 publication register active (R14 integrated had disabled it), because preservation is
measured against R13; the memory-removal interventions report which answers depend on ERSA memory rather than
the register. `r14_principal` and `r14_balanced` use R14 integrated's exact relationship set.

## Splits (`data.episode_seed`)

`seed*1_000_000 + offset + index` with offsets train 0 (index = step < 500_000), dev 600_000, test 700_000,
sealed 900_000. Test and sealed graphs never enter training (the R13/R14 held-out offsets 500_000 and 540_000
are also untouched by training).

## Tasks

Training mix (round robin, 8 rows of 32 per step): lookup x2, local x2, chain x2, assoc, register, chase x2,
walk, relation, register_lookup, delayed, overwrite, erase, retain, held, join, redirect, pair, unresolved,
temporal, geometric. Chase depths and walk counts follow a curriculum: <=2 for the first 35% of steps, <=4 to
70%, <=16 afterwards (capped by the arm's `max_depth`). Walk cycle lengths vary (6, 8, 12) in training.

Never trained (held out by construction): register_chain (R14), register_chase (memory binding then a chain),
relation in reversed surface order, chase over two unseen node identities (Y, Z), walk over unseen cycle
lengths (5, 24). Depth tests use one question per graph.

## Arms

| arm | what | seeds |
|---|---|---|
| r13_recorded / r13_rerun | R13 compact, evidence numbers and a rerun of its checkpoints | 3 |
| r14_principal | R14 integrated, checkpoints from `tools/r14_experiments.py` | 3 |
| r14_balanced | R14 substrate (265,050), R15 step budget and balanced losses, no adapters | 3 |
| r15 | R14 substrate + adapters (273,896 trainable) | 3 |
| r15_entangled | next address read from the hypothesis (no address/latent split) | 3 |
| r15_copy | next address from the value byte embedding (direct copy) | 3 |
| r15_d2, r15_d4 | depths trained to 2 / to 4 | 3 |
| r15_annealed, r15_nolabels | operation labels annealed to zero / never given | 3 |

Frozen-weight interventions on r15 (`evaluate.Options`): 2-read cap, fixed depths, random rate-matched
operations, 1-read cap (no recurrence), identity and permuted bridge, hypothesis as address, memory read at
Act only, no memory, no feedback, no early stop, local only, APRA removed (reads kept), no resident access,
direct value copy. Diagnostics with supplied start and/or count, and the cumulative oracle ladder
source -> start -> pages -> stop -> memory, are labelled as such and never counted as autonomous.

## Calibration (seed 1, finite)

Base candidate: anchored base, oracle labels, lr 3e-3, no price, 12,000 steps, supervision kept. One-factor
changes: lr 1e-3; cost-to-go labels; recursive base; gated base; fixed price 0.05; price 0.05 from 60% of
steps. Selection on dev graphs, in order: number of hard floors passed (one-read >= 0.85, two-read >= 0.70,
register >= 0.95, chase depth 4 >= 0.85, redirect >= 0.70), then the worst family accuracy, then the macro
mean over families, then fewer mean reads. Failed floors stay failed. All confirmation arms use the selected
settings and budget; `r15_annealed`, `r15_nolabels`, `r15_d2`, `r15_d4` change only the named factor.

## Stop conditions

A run stops early only on a non-finite loss or gradient (reported, not retried with changed settings). No arm
is re-run to change an outcome. Time permitting nothing more: arms not reached are reported as not run.

## Measures

Per seed and family/depth: answer accuracy, joint (answer and exact gold page path), first-read accuracy,
per-step conditional survival and first-failure histogram, route recall, unnecessary requests, premature
stops, overshoot, unresolved rate, stop precision/recall, reads, both-correct counterfactual pairs, raw
counts and graph-clustered intervals.
