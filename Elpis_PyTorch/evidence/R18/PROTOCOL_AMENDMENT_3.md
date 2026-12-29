# Amendment 3 (2026-12-27): confirmation arms, fixed from the screens before any confirmation run

Screens after amendment 2 (seed 1, dev split): `SCREEN.md`/`.json`. A probe of the screen checkpoints:

| `works`, seed 1, dev | with module | module removed | ct |
|---|---|---|---|
| si_gru (SI removed) | 0.86 | 0.07 | 0.22 |
| si_dest (SI removed; its attention removed) | 0.41 | 0.11; 0.08 | 0.22 |
| suff (correction removed): `tchain_d16` | 0.69 | 1.00 | 0.88 |
| suff (correction removed): `owner` | 0.29 | 0.29 | 0.12 |

Neither SI controller helps the carried-answer families (`again`, `compare_prev` are unchanged with SI removed).

## Advancement (rule of PROTOCOL.md, unchanged)

`si_gru` (macro +0.018; works, lives), `suff` (owner; the probe shows the gain is not caused by the module, the rule
advances it anyway) and `si_dest` (works) advance. `si_dense` no longer does.

## Confirmation arms (seeds 40001, 7, 123; full continuation; test, sealed, interventions)

| arm | id | content |
|---|---|---|
| ct | ARM_01c | reference |
| combined | ARM_17 | SI with the options of the highest-macro advancing SI arm (GRU controller) + sufficiency |
| si_gru, suff, si_dest | ARM_20, 05, 09 | the advancing arms |
| dense_matched | ARM_18 | dense controller (hidden 8) + sufficiency: 181,067 added parameters, combined 180,747 (+0.18 %) |
| compute_matched | ARM_19 | dense controller (default) + sufficiency: 191,883 parameters and at least combined's compute |
| identity | ARM_04 | **exploratory**, outside the rule |

A width change cannot equalise step time (per-event overhead dominates), so the compute control is the dense
controller that already runs slower than the GRU (723 s against 570 s per 3,000 screen updates).

`identity` did not advance (`r14_register_chain` -0.037 against the 0.02 protection). It is confirmed because
identity generalization is a required capability and the rule's target list omitted the fresh-identity cells (the
screen: `tchain_fresh` 0.91 against 0.02, 0.31 with the features removed). It carries no promotion claim.

## Claim rule targets (claim rule of PREDECLARED_GATES.json)

si_gru: works, lives. suff: owner. si_dest: works. combined: works, lives, owner. identity (exploratory):
tchain_fresh, equal_fresh, select_fresh. An architecture claim (the controller, not added capacity or compute,
causes the gain) also requires beating `dense_matched` and `compute_matched` on those cells on every seed with a
paired 95 % lower bound above 0.

## From scratch

`scratch_combined`: the parent's own schedule (R16 c_all2, 23,200 updates) with SI added to the non-pool stages,
seeds 40001, 7, 123, against the parent on the test split and gates.
