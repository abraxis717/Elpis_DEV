# Amendment 2 (2026-12-27): SI state defect found after the first screens

Found while probing the first screen checkpoints (development split, seed 1), before any confirmation run.

## Defect

The accepted SI state was never normalized. In the attention and dense controllers it accumulated residuals on every
control evaluation: mean norm 10 -> 33 -> 63 -> 124 over the 9 evaluations of one `works` episode (attention, dense
117; the GRU controller stayed near 5). Destination reads of the attention controller became almost independent of
the input: the input-dependent part of the adapter residuals was 0.5-2 % of their norm (GRU: 25-50 %), and removing
SI or its attention did not change `si_dest`'s scores. With a persisting state in a long-running session the norm
would have grown without limit.

Upstream Superintelligence-1 applies a final RMSNorm before its output head (`model.py` at 078be52); the port
omitted it.

## Change

`SICore` applies a final RMSNorm to the token set before it is read and before the SI token is accepted and carried,
in every controller. `qualification/suites/q18_si.py` now checks that the carried state stays bounded. Untrained
modules still leave the parent unchanged (adapters start at zero).

## Consequence

The first screens of all 14 SI arms measured a defective controller. They are kept, unaltered, in
`SCREEN_BEFORE_STATE_FIX.md/.json` and are not used for any decision. The 14 SI arms are rerun on the same seed,
schedule and split; the arms without SI are unaffected (their code path is unchanged) and keep their results. The
advancement rule of PROTOCOL.md is applied to the rerun. Confirmation arms are fixed by the next amendment.

Also recorded from the same probe (first screen, seed 1): removing the sufficiency correction raised `tchain_d16`
from 0.69 to 1.00 and left `owner` unchanged, so `suff`'s advancement on `owner` is not an effect of the module;
removing the identity features dropped fresh-identity `tchain_fresh` from 0.91 to 0.31.
