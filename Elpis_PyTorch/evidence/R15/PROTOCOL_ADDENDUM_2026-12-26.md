# R15 protocol addendum, 2026-12-26: diagnostics only

Written after the confirmation run and before the runs it describes. Nothing here trains, selects a
checkpoint, or changes a gate or a gate input.

1. **Defect in the memory oracle.** The `memory` diagnostic set the copy gate on every gold read, so a value
   recalled only to form a query was also copied to the output (`live` and `join` scored 0.00 under
   `oracle_memory`). Training supervises the copy gate only where the position may be answered from the
   recalled value; the diagnostic now follows that rule. No other code path used these gold proposals.
2. **Oracles alone.** R15G asks for each oracle alone as well as the cumulative ladder. `pages`, `stop` and
   `memory` are added alone (`oracle_only_*`); `source` and `start` alone were already run.
3. All r15 frozen-weight interventions are re-run for the three evaluation seeds. Every label other than the
   three `oracle_only_*` and `oracle_memory` must reproduce its first result exactly; the first reports are
   kept in the run cache under `before_oracle_fix/`.
4. **Estimator bias** (R15G item 5): the straight-through gradients of the page-field pick and of the two
   write gates are compared with exact gradients on small enumerated cases.
