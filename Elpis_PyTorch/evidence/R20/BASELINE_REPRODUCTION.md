# R19 baseline reproduction (R20 §3)

Predecessor: `pytorch/si-authoritative-control-r19` at `cd3f5b3` (tested code `c2f1c8a`). R18 and R19 are not on
`main` (pull requests 89 and 90 are open), so R20 branches from the R19 head.

## What was reproduced

The R19 evaluation and localization commands, run from the R19 tree and environment on the R19 confirmation
checkpoints (seeds 40001, 7, 123):

```
python -B tools/r19_experiments.py evaluate --seed SEED --cache DIR --r13 R13 --suite full
python -B tools/r19_experiments.py localize --seed SEED --cache DIR --r13 R13 --suite screen
```

`DIR` holds `base-SEED.pt`; `R13` holds `compact_cost_0.05-SEED.pt`.

## Result

| seed | record arrays | differing | test entries | differing | screen localization |
|---|---|---|---|---|---|
| 40001 | 3186 | 0 | 118 | 0 | identical |
| 7 | 3186 | 0 | 118 | 0 | identical |
| 123 | 3186 | 0 | 118 | 0 | identical |

Summed over the three seeds the first divergences are R19's: WRONG_SECOND_OPERAND 579, WRONG_FIRST_OPERAND 556,
FALSE_DIRECT 361, INCORRECT_DECODE 253, INCORRECT_REFINEMENT 87, PREMATURE_FINISH 76, WRONG_INITIAL_OPERATION 68,
FALSE_UNRESOLVED 38 (2018 failed). Capabilities, computed with R19's definitions (`tools/r19_report.py`), are in
`BASELINE.json`.

Training was not repeated: the checkpoints are R19's own. The R20 environment is a fresh build of the same lock file,
and the hooks added to the R19 environment for diagnostics were checked against these records on six entries
(162 arrays, 0 differing).
