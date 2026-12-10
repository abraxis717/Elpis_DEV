# R20N0I — Matched learned neutral-action rank distillation

**Purpose:** R20N0G prospectively qualified an inference-only N-source admission guard (+0.09408 reward on held n=6); R20N0H did not improve on this guard because A/B exact-half reads were scarcely chosen (one of 288 target episodes). R20N0I tests whether the SAME 2,705-parameter learned scorer can acquire the public neutral-source dominance relation in weights rather than rely on the hard guard.

## Frozen prior evidence

- R20N0A, N0C, N0D, N0E, N0F learned utility promotion gates: NONQUAL. Earlier prospective banks consumed.
- R20N0G: qualified **synthetic, role-specific, inference-only** N guard. Not native Elpis.
- R20N0H: exact p=.5 information admission safe under declared model but **incremental utility NONQUAL**; zero treatment exposure in high-cost family and 1/288 exact-half reads in low-cost target.
- A naive *global* stronger-same-role-first guard is **NOT SAFE**. In a frozen 6-source counterexample, two A sources have reliabilities 0.629380865 and 0.666166379, equal cost .025, but exact action values 0.405325003 and 0.404562486 respectively. More reliable is not always better **first** when future source acquisition is adaptive. This counterexample is a regression test; no Blackwell guard is included.

## Training contract

At each seed `11, 23, 37`, reconstruct historical N0F refreshed-Qpi model, verify six R20N0F hashes prior to prospective sampling, then train two new 2705-param students from precisely the same historical weights:

| Dimension | `n_blind` | `n_rank_aux` |
|---|---|---|
| Frozen starting model | historical N0F refreshed-Qpi | identical |
| Main training states | replayed N0E public four-source groups | identical |
| Main target | frozen-donor Qpi | identical |
| Main loss | smooth-L1 | identical |
| Updates / grouped minibatches | 120 / 24 groups | identical |
| Extra public auxiliary | none | neutral-source ranking penalty |
| Inference-time oracle | none | none |
| Inference-time structural guard | none | none |

For the auxiliary ONLY, append two synthetic N sources of public costs .045 and .16 to the original training source metadata; replay the SAME observed A/B trace. These N sources carry no private training signs or hidden world information. Penalize `max(0, score_N - stop_gradient(max score_AB) + .075)^2` with weight 1.5. This uses the proven public N dominance fact, **not an offline Bayes solver or concealed future outcomes**. All weight updates are ephemeral; no new parameters.

The two arms differ in added supervision and gradient work. This is a **matched intervention on auxiliary ranking supervision**, not an equal-FLOP comparison or a proof of general-purpose source ranking.

## Prospective evaluation and baselines

- Fresh seeds `3158111, 3258123, 3358137`; `96` episodes per family per seed; 8 frozen original N0A families + 2 new neutral-cost holdouts.
- Compare original frozen N0F unguarded, frozen N0F plus qualified N-only guard, N-blind finetuned, N-ranking finetuned **without a guard**, N-ranking finetuned **with guard** (diagnostic safety ceiling), and public pair heuristic.
- The new `held_n6_neutral_lowcost` has N cost .015; `held_n6_neutral_highcost` has N cost .16. N remains independent of target in both.
- Pre-registered gates include: 3/3 weight parity; mean target gain vs N-blind ≥.04; all seed target gains positive; neutral reads reduce by ≥.5; held n6 neutral reads ≤.25; held n6 pair-gap ≥-.035; gain positive on all three target families; non-neutral preservation gates. Failure is scientific NONQUAL. Rank-headroom vs hard guard is descriptive, never promotional.
- Prospective bank is consumed on first `EVAL_BEGIN`. If reconstruction/historical parity fails, `EVAL_BEGIN` is never printed and bank is unopened.

## Execution and safety

Run `run_n0i.sh run` from a fresh **/dev/shm** extraction with `ELPIS_PHASE_PYTHON` set to the pinned PyTorch 2.9.1+cu128 Python. No previous ZIPs, downloads caches, external service, weights disk I/O, hidden-world oracle at inference, host persistence, network, pip, or reboot. Single-thread CPU, 40-minute upper execution bound, ≤2400 candidate training rows in main frozen bank, ≤18000 auxiliary N rows, four-read limit. Failure paths print compact `=== SEND BACK ===`.

**Scientific boundary:** Synthetic C1 only. Native R20L source authority remains unavailable, and its prospective bank is consumed. A learned role-N ranking may not generalize to arbitrary information-free experts; deployment still requires proven admission invariants and source reliability contracts.
