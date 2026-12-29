# R20A: validity of the R19 diagnostics

R19 reported SUPPLIED_OPERATIONS, SUPPLIED_ARGUMENTS and SUPPLIED_STOPPING as "no change" while localization
found mostly wrong operand keys. Both measurements were right; they covered different episodes.

## Reconciliation

Each level below was run on the same episodes and checkpoints as its autonomous run (R19 checkpoints, seeds 40001,
7, 123), counting what was actually replaced. Full ledgers with episode identifiers are in
`INTERVENTION_COVERAGE.json`; the summary is `ORACLE_RECOVERY_MATRIX.json`.

* **R19's intervention entries** (test split, 64 rows): 155 failures of 9408, in `r13_local`, `r13_lookup`, `sum` and
  `accum_d3`. They are Decode or computation errors. **No level replaced a single incorrect decision in a failed
  episode** (NO_EFFECTIVE_COVERAGE for all twelve), so these runs say nothing about operand or operation choice.
* **The localization screen** (development split, 32 rows): 1295 failures of 17896. R19's own supplied-argument mode
  recovers 758 of them.

## Defects found in the R19 diagnostics

1. **Population mismatch**, above: the reported "no change" had zero effective coverage.
2. **`r13_register` has no recall labels** (R19 excluded it from the supplied-mode means but not from the runs):
   supplying operations skips its recall and breaks 521 otherwise correct episodes.
3. **R19 supplied stopping is not a stopping-only intervention.** Its teacher's pointer waits for right arguments, so
   after any divergence a stop is replaced by an earlier operation: 165 correct screen episodes were damaged.
4. The expert program is one valid strategy, not the only one (the model may write a key one byte later than the
   program does). Any level that forces operations at unscored positions can change a correct strategy.

R19's autonomous results are not affected by any of these.

## Corrected levels

In the R20 levels the program pointer follows the executed operation (no retries); an unrepresentable key stays
labelled OBSERVE; GOLD_STOPPING acts only on scored questions and treats an extra refinement as neutral; argument
levels leave the output byte to the model (`free_output`). Autonomous execution constructs neither the teacher nor the
diagnostic environment.

| level (screen, 1295 failures) | recovered | damaged |
|---|---|---|
| A GOLD_OPERATION | 290 | 8 |
| B GOLD_ARGUMENT_IF_REPRESENTABLE | 757 | 2 |
| C GOLD_OPERATION_AND_ARGUMENT | 1101 | 0 |
| D GOLD_NATIVE_KEY | 757 | 2 |
| E GOLD_NATIVE_RESULT | 3 | 5 |
| F GOLD_RELATIONAL_PUBLICATION | 0 (NO_EFFECTIVE_COVERAGE) | 0 |
| G GOLD_STOPPING | 208 | 11 |
| H GOLD_ALL | 1101 | 0 |

## What it says about where information is lost

* **Key construction, about 58%** (D = B): held-out register chains (all 515 of `r14_register_chain` and
  `register_chase` failures) and relation/walk questions whose filler format differs from training. Native retrieval
  and publication are exact once the key is right (E and F change almost nothing).
* **Operation choice, about 22%** (A): unfamiliar identities answered directly (`*_fresh`), counted chains stopped
  early (`counted_c6`).
* **Computation or Decode, about 15%** (not recovered by H, whose output byte is the model's): `sum`, `join`,
  `accum_d3`, `r13_lookup`, `r13_chain` and direct positions.
