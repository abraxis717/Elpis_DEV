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
