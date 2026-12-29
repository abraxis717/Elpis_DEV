# Amendment 4 (2026-12-28): the claim rule applied in full, and one reference evaluated

Found after the confirmation results were seen, while reading `CAPABILITY_GATES.json`.

`PREDECLARED_GATES.json` states: "a mechanism is established only if its arm beats ct on every confirmation seed on
its target cells with a paired 95% lower bound above 0, without violating protected cells". `tools/r18_gates.py`
implemented the first half only, so it reported the exploratory `identity` claim as established although that arm
loses protected cells on every seed. `claim()` now applies both halves and reports them separately
(`target_cells_established`, `protected_cells_kept`, `established`), and lists the cells an arm loses that the
reference keeps (`lost_beyond_reference`).

The rule, the thresholds and every measurement are unchanged. The effect is one verdict: `identity`
`established` true -> false.

## Also after the confirmation results

`factored` (ARM_02, the R17 factored-stopping checkpoints, evaluate-only) was evaluated on the confirmation test and
sealed suites as a reference, and the screen-only mechanisms were removed from their seed-1 checkpoints on the
development split (`ABLATIONS.json`). Neither carries a claim or changes a gate.
