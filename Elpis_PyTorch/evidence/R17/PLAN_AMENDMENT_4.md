# R17 plan, amendment 4: unseen identity bytes (exploratory)

Declared 2026-12-27, after the finalists' full-length runs and their sealed evaluation. Everything here is
exploratory: outside selection, claims and promotion. The sealed split has now been seen for these families.

## What was observed

- The sealed chain, operand and computed families use identity bytes 0xC0-0xC7 and 0xF1-0xFF. The parent and every
  finalist fail them.
- `factored_nocounter`, seed 123, 256 rows: depth 5 / depth 10 / `equal` score 1.00 / 1.00 / 1.00 with the familiar
  bytes A..X and 0.31 / 0.29 / 0.18 with the sealed bytes (operand selection 0.28 / 0.27 / 0.15). With oracle
  operations and keys the sealed bytes score 1.00 / 1.00 / 0.99, so the fixtures are answerable.
- R16's own `tchain_unseen`, `equal_unseen` and `multi_unseen` cases (0xE1-0xF0) fail the same way, so the gap is
  inherited.

## Question

Is this a gap in training data (the adapters only ever saw 24 identity bytes) or in the architecture (the composer
cannot copy a byte it did not train on into its request)?

## Arms

`names_parent` and `names_factored_nocounter`: the same architecture and schedule as `parent` and
`factored_nocounter`; each training episode of a family that takes identity bytes draws 24 from a pool of 52
(A..X, 0x7B-0x8F, 0xCA-0xD0). The pool excludes both held-out sets and every marker byte. Seed 1, half schedule,
`screen` and `sealed` evaluation, compared with `parent` and `factored_nocounter` at the same seed and schedule.

## Reading

A rise of the sealed chain and operand scores towards the familiar ones points to training data; scores that stay
low point to the composer's copy path. No threshold is attached and nothing is selected from the result.
