# R20N0R — Exact frozen-policy teacher × support-restricted training factorial

## Parent authority and scientific disposition

R20N0Q is **MECHANICAL_PASS 762/762, SCIENTIFIC NONQUAL**, with an offline 257-parameter option-value head that improved on the unmodified scorer but not on the bounded R20N0O public informative-count gate. The parent source is retained byte-identically: `docs/R20N0Q_FROZEN_SOURCE_SHA256.txt` and `docs/R20N0Q_ORIGINAL_SOURCE_SHA256.txt` must agree and all **228 protected files** must match. All historical N0I trained weights and all three parent R20N0Q `mc_all` heads must reproduce on Ouroboros **before** fresh prospective evaluation. Missing/changed parent hashes fail closed, not scientific NONQUAL.

The result motivating this phase is precisely `mean learned-conservative vs fixed gate = -0.005843`, with per-seed `+0, -0.017530, +0`, 13.39% admission disagreement and 2/7 family wins. The qualified R20N0P fixed-count result remains a *bounded synthetic* reference. R20L authentic native trained source remains absent: `NATIVE_ELPIS=HOLD`.

## Research question and predeclared factorial

Can a compact option selector improve *over the qualified fixed count gate* when (a) noisy Monte Carlo return labels are replaced by **exact expected return under each frozen policy**, and/or (b) its training loss is restricted to public scenes inside the **already-qualified action-support region**?

All four independent heads have the same `14→16 Tanh→1` architecture (257 parameters), same initialization seed per historical model, same AdamW parameters, same 160 updates, same 48-sample minibatch budget, and the **same 240 public training scenes and 14-dimensional features**. No new model weights are loaded at inference except the RAM-resident trained head. No native source, persistent training writes or hidden-sign inference.

| Training condition | 12-world paired Monte Carlo target | Exact expected frozen-policy target |
|---|---|---|
| All 240 public scenes | `mc_all` (exact R20N0Q historical reproduction) | `exact_all` |
| Only publicly eligible training scenes | `mc_support` | **`exact_support` (primary)** |

The support filter uses `eligible(scene,'info')` exactly as in the parent: `n_A+n_B≥8` and public A/B pair value strictly exceeds 0.30. **At inference every trained arm retains this frozen admission envelope and conservative +0.015 head threshold.** This is a matched *training-target* factorial, not a change to the policy-option implementation. All four trained arms are compared with `learned_guard`, the qualified `info_gate`, and the public `pair` reference.

The exact teacher computes the *same frozen two-read option minus the same frozen learned baseline* using the synthetic public predictive observation probabilities, branching only over signs reached by each policy. It integrates expected terminal payoff and incurred read costs, with at most `2**5-1=31` visited binary nodes per policy and hard `MAX_EXACT_NODES=128`. It does not optimize a new policy, enumerate action candidates, use hidden labels, or expose oracle values at inference. Independent brute-force latent/observation enumeration verifies the exact calculation in unit tests. The MC teacher remains exactly as in R20N0Q (12 shared hidden worlds per scene), including scenes outside the admission support.

The offline training banks are completely unchanged; the exact oracle is called **only** during offline training. The module `src/n0r_exact_option_teacher.py` must never be imported into a runtime controller or native serving path. A positive result would isolate a benefit of supervision or support selection, not a claim of true general on-policy improvement.

## Prospective protocol

**FROZEN before evaluation**, three fresh seeds: `14119111`, `14219223`, `14319337` for historical trained seeds 11,23,37. There are 7 informative target families (`n8`, `n9`, `n10`, **held-out n11**, `n12`, **held-out n13**, `n16`) and 7 controls (`n6`, `n7`, `n10_expensive`, `n8_one_neutral`, `n16_neutral_twelve`, weak, redundant). Each family has 96 paired worlds per trained seed: **4032 fresh worlds**, all arms receive exactly the same hidden outcomes. All earlier banks R20L and N0A–Q are consumed and untouched. First `EVAL_BEGIN` consumes the R20N0R bank forever, even if evaluation later fails.

Report separate per-family rewards and READ counts, eligibility and admission rates, three-seed gains and descriptive t-95% interval, and a factorial attribution table of mean `mc_all`, `mc_support`, `exact_all`, `exact_support` gains relative to the same frozen `info_gate`. Also report the two-factor reward interaction and difference in admission actions. Offline teacher diagnostics must include exact vs MC mean absolute error, RMSE and sign disagreements **only on the frozen training scenes**, not on prospective outcomes.

## Frozen qualification gates — ALL required

- 228/228 parent source and preserved original manifest, complete ancestor pin chain, 811 inherited-and-new tests, and historical N0I trained weight hashes across three trained seeds.
- Historical R20N0Q `mc_all` head digests reproduce exactly for seeds 11/23/37; failure means **no prospective opening**.
- All scorer and head weights immutable at inference; all runtime and offline training state in RAM, no runtime external oracle or NAND mutation.
- Genuine teacher contrast: eligible training MC-vs-exact mean absolute target delta >0.002; genuine treatment: `exact_support` and `mc_all` admission disagree on ≥2.5% of target decisions.
- Exact nonintervention for all heads at n6/n7 and n16-twelve-neutral; weak/redundant rewards ≥0.299; no >0.02 loss versus fixed on n10-expensive or n8-one-neutral.
- Primary `exact_support` **mean** gain over fixed count gate ≥+0.005, over historical `mc_all` ≥+0.010; at least 4/7 target family wins over fixed, at least 2/3 trained-seed gains over fixed positive, worst target-family regression ≥−0.025.
- n16 informative gain vs unmodified learned baseline ≥+0.10 and pair-heuristic gap ≥−0.12.

Any gate failure => `LEARNED_SYNTHETIC_EXACT_TEACHER_SUPPORT_FACTORIAL_UTILITY_NONQUAL`. Qualifying result remains bounded and synthetic; no native R20L promotion. Never modify gates after opening evaluation. No replay of consumed seeds.

## Practical execution hygiene

Distribute **one ZIP** + `.sha256` through `/mnt/primesauce/Downloads/` (transient mailbox only). The child script runs from a fresh `/dev/shm` extraction, with the existing pinned Torch 2.9.1+cu128 Python, CPU-only limited threads, no installs, network, background processes, persistent state, checkpoints or GPU pressure. Full source and frozen source manifests inside ZIP; no prior ZIP needed. The script validates all ancestor pins and 808 tests before training and evaluation. A separate untrained two-scene-per-family pilot verifies the exact teacher/factorial machinery without using the prospective bank. Its stdout/stderr remain visible; final `=== SEND BACK ===` section reports hash parity, dispositions, blockers, and exit status.

Local environment may use a different Torch version and **cannot** certify trained-weight parity by recreating historic seeds. The original Ouroboros pinned Torch must reproduce all old hashes or the study terminates **before `EVAL_BEGIN`**.
