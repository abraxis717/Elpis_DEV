# R20 negative results (adopted checkpoints `act_compute_s8`, seeds 40001 / 7 / 123)

## Gates missed (test split; every other gate passes on every seed)

| gate | 40001 | 7 | 123 | floor |
|---|---|---|---|---|
| OPERAND_SELECTION | 0.886 | 0.882 | 0.798 | 0.95 |
| FIRST_KEY_ACCURACY | 0.914 | 0.913 | 0.840 | 0.95 |
| SECOND_KEY_GIVEN_CORRECT_FIRST | 0.996 | 0.959 | **0.941** | 0.95 |
| HELDOUT_REGISTER_CHAIN | 0.994 | **0.425** | **0.022** | 0.85 |
| UNSEEN_IDENTITIES | 0.508 | 0.557 | 0.587 | 0.85 |
| RELATIONAL_COMPOSITION | 0.998 | 0.935 | **0.510** | 0.85 |
| IRRELEVANT_EDIT_INVARIANCE | 0.991 | **0.965** | **0.911** | 0.98 |
| MULTI_OPERAND_COMPUTATION | 0.848 | 0.861 | 0.833 | 0.90 |

Protected cells: one failure, `equal` 0.949 on seed 123.

## Failures and causes

* **The confirmation is not blind.** Amendments 2 and 3 followed test-split failures (`PROTOCOL.md`).
* **Consolidation trades held-out composition for retention.** Without it (Amendment 2) the register chain was 1.00 /
  0.90 / 0.15 and invariance 0.99 / 0.99 / 0.92, but seed 7 lost pointer chasing (about 0.3) and seed 123 register
  retention (about 0.3). With it mean joint rose 0.815 / 0.777 / 0.740 -> 0.848 / 0.835 / 0.756.
* **Key format follows the filler.** Legacy relation pages key on identity twice, typed pages on identity and relation
  byte. Digit filler before a relation question is held out of training, and seeds 7 and 123 then write the typed
  relation or the recalled name into the second segment (register chain, `works`, `lives`, sealed filler 0.55-0.83).
* **Unfamiliar identities**, especially two at once, are often answered directly.
* **Modular arithmetic.** `sum` and `three` stay near 0.6 and 0.5 with R19's Act head. The APRA transformation of the
  Decide arms learns comparisons, ordering and accumulation but not sums or differences.
* **Recovery from a wrong key** is weak: after an injected wrong first, second or recalled operand, 0.05-0.36 of answers
  are right (R19 similar). Training taught recovery from a missing record, not from a mistaken key.
* **Third letters** of multi-byte answers: 0.33 / 0.00 / 0.00 (rare in training).
* **Counting beyond trained depth** (regime B) fails at 8 hops and, on two seeds, at 16; seed 123's 0.80 at 16 is the
  16-read cap, not counting (8 hops 0.03 after 10 reads). Regime C (trained to 16) passes.
* **Exact identity features** are not causally supported at inference (removal changes mean joint by at most 0.01).
* **The first-key publication** has no causal effect.
* **Warm start.** A fresh start at twice the schedule learns arithmetic much better (`sum` 0.95) and loses the register
  chain (0.12); seed 40001 only.

* **Latency.** The complete direct byte (packed) is 5.96 ms p50, above the 5 ms intermediate and 1 ms final targets.
  Without packing R20 is slower than R19 (12.1 against 10.1 ms), with reads and 16 hops slower too (135 against 86 ms),
  and swarm throughput is about a third lower.

## Not done

No CUDA (no device). No new capacity for Orient or SI (no diagnosed bottleneck). The joint-pair and combined arms were
screened only. Screening was not repeated after Amendment 2.
