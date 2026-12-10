# R20N0Q — Offline learned policy-relative option-value admission

## Scientific authority and scope

Direct parent R20N0P: **`LEARNED_SYNTHETIC_SELECTIVE_OPTION_IID_REPLICATION_QUAL_BOUNDED`**, 709 tests PASS, parent source 218/218 pinned. The R20N0P frozen ZIP manifest is independently archived under `docs/R20N0P_ORIGINAL_SOURCE_SHA256.txt`; all source files remain byte-for-byte identical. Earlier prospective banks R20L and R20N0A–P remain consumed and are never reopened. Native R20L trained source/weights are absent, hence `NATIVE_ELPIS=HOLD`.

R20N0P replicated the fixed public informative-count gate on 7,680 independent evaluation worlds across three fixed trained seeds. The target reward gain was +0.138831 with conditional evaluation-world CI [+0.125105,+0.152558], but the descriptive three-trained-seed CI included zero [-0.228146,+0.505809]. It established a bounded **handcrafted option admission** rule, not learned invocation or broad trained-seed generality.

## Precise question

Given an unchanged, frozen 2,705-parameter R20N0I READ/EXIT scorer, and an unchanged R20N0M public two-read A/B completion option, can a tiny offline-trained scalar option-value head improve the decision to invoke that option **within the previously qualified public support region** compared with the fixed R20N0O count>=8 rule?

This phase does **not** claim to learn the hard count>=8 admissibility condition or the N-role dominance proof. It evaluates *learned discretionary option invocation* inside that hard, public support envelope. It is a synthetically supervised pilot, not a native geodesic/RALPH architecture integration.

## Frozen controller arms

1. `learned_guard`: original frozen R20N0I scorer with N-only guard, no option.
2. `info_gate`: unchanged qualified R20N0O gate: >=8 public A/B sources and an A/B pair with public two-read value > 0.30, then the same frozen R20N0M option.
3. `student_raw`: same public support, but a 257-parameter learned option-advantage head must predict >0 to admit.
4. **Primary** `student_conservative`: same support, but learned head must predict >+0.015 to admit. This threshold is prespecified, not tuned on new evaluation worlds.
5. `pair`: frozen independent public two-read reference heuristic.

The head is independent of the scorer, architecture `Linear(14,16) -> Tanh -> Linear(16,1)`, exactly **257 trainable parameters**. Features are public scene aggregate information (cardinality by role, source reliability/cost moments, public best-pair profitability) plus the frozen learned scorer's public root READ/EXIT margin and immediate action. No hidden signs, target labels or offline teacher are accessed in inference.

## Matched offline policy-relative teacher

For each trained seed 11,23,37, reconstruct historical R20N0I weights and verify all six original trained digests **before any evaluation**. On training-only seeds, generate 24 scenes per 10 declared source families (240 scenes per trained seed), and sample 12 independent hidden worlds **per scene** (2,880 world instances / trained seed) strictly for offline supervision. For every sampled world execute the **same** frozen learned baseline and frozen R20N0M option, then label each *public scene* by the mean paired realized reward difference. These are Monte Carlo estimates of `Q^option - Q^base` for frozen policies; they are NOT exact `Q*`, not online/iterative policy evaluation, and not causal identification for unseen environments.

Train the 257-param head for **160 AdamW updates**, batch size 48, SmoothL1(beta=.1), lr=.003 and gradient clipping 1.0, with all target/feature/model bounds hard capped. New option head and frozen model must be unchanged during inference; no persistent weights/checkpoints, caches, inference write paths, external judge, or network. `torch.manual_seed` and minibatch generator use fixed per-trained-seed seeds. Training samples are disjoint from the new R20N0Q evaluation bank.

## Sealed prospective bank and controls

Fresh evaluation base seeds `{11: 13109111, 23: 13209223, 37: 13309337}`. Each of **14** families has 96 paired hidden worlds for each of three trained controllers; 4,032 new worlds in total, with the same hidden outcomes shared across arms. Seven informative targets: n=8, 9, 10, 11, 12, 13, 16. n=11 and n=13 are intentionally held-out intermediate cardinalities, never represented as such during offline head training. Seven controls: n=6 alias, n=7 informative, n=10 expensive, n=8 one neutral, n=16 twelve neutral, weak and redundant. No qualification outcome from R20N0P/R20N0O is recounted as new evidence.

`EVAL_BEGIN` is printed only *after* all three historical reconstructions and head trainings have completed and passed source/weight checks. First `EVAL_BEGIN` irrevocably marks this phase's prospective bank consumed, including on an evaluation exception. Do not rerun the same bank after consumption.

## Frozen scientific gates (ALL required)

- Full prior source parity and all three original historical trained hash pairs; no inference mutation of either frozen scorer or option head.
- Exact baseline equality for both learned heads on n=6/n=7; no intervention on n=16 with only four informative sources; weak/redundant >=0.299; no worse than -0.020 vs fixed gate on n=10 expensive and n=8 one-neutral.
- Primary conservative head's target mean gain vs unmodified learned baseline >=+0.025; gain **over the qualified fixed count gate** >=+0.005, with at least 2/3 trained seeds positive, >=4/7 informative family wins over the fixed gate, and worst family regression vs fixed >=-0.025.
- Primary head n=16 gain vs baseline >=+0.10 and gap vs public pair >=-0.12.
- Student conservative and fixed gate must **disagree on at least 2.5% of target admission decisions**. Without an actual intervention, a matching fixed gate cannot be promoted as a new learned method.

The runner reports mean gains and three-seed descriptive t interval, **not** a pooled overconfident confidence interval across 4,032 episodes. Any frozen gate false => scientific NONQUAL, regardless of other favorable metrics. Higher-tier scientific claims need fresh train-seed replication, native parent and more realistic evidence models.

## Hygiene

Only transient ZIP and `.sha256` are placed in `/mnt/primesauce/Downloads/` (mailbox, not workspace). Run with one short foreground command from a fresh `/dev/shm` extraction and the existing Torch environment. The runner verifies all ancestor pins, full unit tests, historical digests, pre- and post-manifests, bounded source budgets, and prints a compact `=== SEND BACK ===` section. No installs, network, GPU, persistent state, background sessions, checkpoints, or runtime weight mutation. Short pilot uses an **untrained** fixed toy scorer and no prospective seeds. No predecessor ZIP required.
