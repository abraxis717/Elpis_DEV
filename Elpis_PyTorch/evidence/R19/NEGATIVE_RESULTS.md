# R19 — negative results

Each is measured; numbers are for seeds 40001 / 7 / 123 unless stated.

* **Operand selection** 0.80 / 0.70 / 0.75 against a 0.95 floor. Wrong first or second keys are 56% of failed dev
  transactions.
* **Protected cells** lost on every seed (8 / 4 / 5 of 53–60), mostly multi-operand computation (`sum`, `three`,
  `join`, `accum`), 16-hop counting and, on seeds 7 and 123, the register chain.
* **Held-out register chain** 1.00 / 0.00 / 0.00: unstable across seeds (second operand).
* **Relational composition** (`works`, `lives`, `owner`, `owned`) 0.59 / 0.00 / 0.24: driven by the filler-alphabet
  shift between training and these entries (`FILLER_SHIFT.json`).
* **Counting** is unreliable beyond the trained depth: the count bytes above 4 never appear in training. Seed 40001
  stops after 4 observations (its 0.61 at 16 hops is a cycle coincidence); seeds 7 and 123 read 7–15 times and score
  0.00–0.30. With supplied operations, 16-hop counting scores 0.39 / 0.59 / 0.92; cause not isolated.
* **Missing support** (`works_missing`) reported unresolved only 0.21 / 0.72 / 1.00.
* **Fresh identities** still often answered directly (mean joint 0.40 / 0.34 / 0.40 on unseen/fresh entries).
* **Direct computation**: without the R13 direct byte, `r13_local` falls by 0.90 and `r13_lookup` by 0.65; the Act
  head computes little of the direct path's work.
* **Attention controller vs GRU** (seed 40001): 14 entries better, 12 worse; no clear advantage at this budget.
* **Exchanging controller states** between rows of one step changes almost nothing (drop ≈ 0.01): the state carries
  progress, not content.
* **APRA** has a smaller causal share than HARP or SI (removal drop 0.11 / 0.18 / 0.06).
* **Upstream Block Attention Residual** is implemented and parity-checked but not trained in any confirmation arm.
* **Latency**: a direct byte costs about 10 ms on CPU (SI control about 5 ms) against a 1 ms target. CUDA not measured.
* **Training instability**: iterations 1 and 2 are kept (`ITERATION_1_DEV.json`, `ITERATION_2_DEV.json`); families
  could swing from 1.0 to under 0.2 across stages before amendment 2.
