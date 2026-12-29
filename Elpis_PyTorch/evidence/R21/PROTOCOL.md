# R21 protocol (written before any R21 training or evaluation)

Programme `ELPIS_SCALABLE_COMPONENT_NATIVE_ARCHITECTURE_R21`, with the sparse-first directive (§40-45), which takes
precedence over the earlier illustrative allocation ratios. Base: R20 head `9a10cfe` (R20 tested code `a37ef01`);
`main` `b1e61ba` is its ancestor. R13 stays the selected configuration unless every promotion criterion is met.

## Seeds

| set | seeds | use |
|---|---|---|
| development | 40001, 7, 123 | all R21 design and selection, development split only (historical; test split already seen) |
| B | 1009, 2027, 3001 | blind confirmation of the frozen R20 recipe (R21A) |
| C | 4099, 5003, 6007 | R21's final confirmation; nothing of set C is evaluated until the R21 recipe is frozen |

None of the sets B or C appears anywhere in the repository before this file. Set B results are not used to design R21;
if they are consulted for it, set C remains the independent confirmation.

## R21A: frozen R20 recipe

Run from the R20 tree at `9a10cfe`, unmodified, with R20's commands (`evidence/R20/REPRODUCTION_COMMANDS.md`), per
seed: R13 compact (hop cost 0.05); R19 `base` at scale 1.3; R20 `act_compute` at scale 1.0 from R19; the Amendment 3
rehearsal stage; regime C from it. Evaluation: the R20 full, sealed, assay, counted, intervention and localization
commands. Gates: R20's (R20 `PROTOCOL.md`) and §32 of R21, per seed. No tuning against these results.

## R21 development rules

* Selection uses the development split of the development seeds only.
* A routing default (top-1 or top-2) is chosen on the small sparse qualification model before any preset records it:
  top-1 unless top-2 is better by more than 0.01 in mean development-split joint over two seeds.
* Every corrective change records hypothesis, observed failure, change, control, measurement and decision
  (`DECISIONS.md`).
* Set C is trained with the frozen R21 recipe (from each seed's R13 and R19 checkpoints) and evaluated once.

## Active-parameter targets (§41, provisional engineering targets)

200M: <= 20M active per event; 500M: <= 35M; 1B: <= 60M; 4B: <= 150M. Active per event counts the always-active SI
backbone and interfaces, the selected experts, the selected faculty's shared bank parts and the participating frozen
native component. Violations are reported, never hidden by unused parameters.

## Amendment 1 (recorded before any set-B or set-C evaluation)

Development screens (R20's recipe plus one change, development split): identity redraw improved unfamiliar-identity
entries but lost `works` (1.00 to 0.35), deep chains and third letters; the register-derived relation family broke the
held-out register chains on seed 40001 (1.00 to 0.04) without helping seed 123; an embedding lookahead for the keep
decision did not learn the condition. None of the three is adopted.

Remaining candidate: the R20 candidate (`act_compute_s8`) continued through one rehearsal stage (1200 steps, `spell`
listed often) with a presence-flag lookahead on the keep decision (`tools/r21_train.py --init`). Adoption on dev: the
third letter improves and no screen entry falls by more than 0.05 on either screened seed.

If adopted, it is confirmed on set B paired against the frozen R20 baseline of the same seeds (no set-B result exists
yet and none has informed the choice); set C stays untouched for the next recipe change.

## Amendment 2 (routing default, after the comparison)

The routing rule was applied to the 2M sparse model (`tools/r21_routing.py`, development screen, seeds 40001 and 123):
top-2 0.8858, top-1 0.8559, difference 0.030 > 0.01, so the planner default is two experts per bank and event
(`evidence/R21/ROUTING.json`). The presets had been planned with top-1 before this comparison ran, against the order
declared above; they were replanned with top-2 and their evidence regenerated.

## Amendment 3 (balance term replaced, comparison repeated)

A short 200M run showed every row picking the same two experts in two banks. The router balance term was changed from a
KL of the mean probabilities from uniform to the Switch Transformer auxiliary loss at the same weight, and the routing
comparison of Amendment 2 was repeated under it, rule unchanged: top-2 0.9073, top-1 0.8715, so two experts stay the
default. Both runs are in `evidence/R21/ROUTING.json`.
