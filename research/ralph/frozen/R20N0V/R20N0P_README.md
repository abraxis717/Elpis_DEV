# R20N0P — Prospective IID replication of bounded informative-count option admission

## Historical authority

Parent: R20N0O (`LEARNED_SYNTHETIC_PUBLIC_OPTION_ADMISSION_UTILITY_QUAL_BOUNDED`, 665/665 inherited tests). Every one of its 208 source members is byte pinned by `docs/R20N0O_FROZEN_SOURCE_SHA256.txt`; its original root manifest is independently archived at `docs/R20N0O_ORIGINAL_SOURCE_SHA256.txt`. No inherited source or authority changes. All R20N0A–R20N0O and R20L prior prospective banks are **consumed and untouched**. This is a new independent study with newly fixed evaluation seeds.

## Research question

R20N0O's information-source cardinality gate achieved mean target reward gain +0.100125 on five informative families, but training seed gains were +0.258740, +0.000615, and +0.041021. Before treating this gate as a robust controller subroutine, estimate its paired effect under independent evaluation-world replication for the **same frozen trained models** and separate two kinds of uncertainty:

1. **Conditional world-sampling uncertainty**, holding the three historically trained models fixed.
2. **Trained-seed heterogeneity**, treating the three trained controllers as the observational clusters, not thousands of interchangeable training replicates.

This is a confirmatory *bounded fixed-policy replication*; it cannot establish generalization to arbitrary training seeds, native RALPH, or unrestricted environments.

## Absolutely unchanged controls and policies

- Historical trained seeds 11,23,37 and their R20N0I six original model SHA-256 digests, verified before evaluation.
- Original R20N0O `policies(model)` entry points `learned_guard`, `info_gate` and `total_gate` with identical parameters, model weights, N-only safety mask and public pair estimator. Independent `pair` heuristic is a reference.
- The `info_gate` acts only with **at least eight informative A/B sources** and a public pair whose prior value strictly exceeds 0.30. All runtime decisions use public metadata and previously observed evidence. No oracle at inference, no new training updates, no persistent writes or runtime tensor mutation.

## Frozen prospective design

New evaluation base seeds: `{11: 11899111, 23: 11999223, 37: 12099337}`. Replicate seed `base + replicate_index*104729` for replicate_index 0..7. Control seed `base+830003`. These are disjoint from all previous banks.

Eight *independent* 64-episode streams per trained seed for **six** replicated families: the n6 IID alias negative control; n8, n9, n10, n12, n16 informative (the five primary targets). Total replicated target episodes: `3*8*5*64=7,680`. Total n6 replicated episodes: 1,536.

Seven separate 96-episode control panels per trained seed (total 2,016 episodes): n7 informative, n10 expensive, n8 one-neutral, n8 four-neutral, n16 twelve-neutral, weak and redundant. Total evaluation worlds: **11,232**. Controls are not part of the five-target mean.

Every episode executes the original learned baseline, original info-gated option, original total-count heuristic and original public pair reference on the **same sampled world**. Score origins, read counts, information admission and public action legality are checked. All original training weights must hash-identically reproduce before `EVAL_BEGIN`; any failure there leaves the new bank unopened. All scores, hidden outcomes and costs are kept in transient memory.

## Frozen measures and gates

Main effect: the equal-weight mean of five informative family gains for each of eight replicates and three models. Since every family has exactly 64 episodes, this equals the direct paired target-world mean. Report: family-level rewards and pair gaps, per-trained-seed means, all 24 seed-replicate means, conditional sampling SE and 95% interval (`±1.96 SE`), trained-seed 95% t interval (`df=2`), replicate positive count, controls and hard invariants.

**A positive result must satisfy every gate**:

- All historical hashes and source integrity; zero neutral reads; exact n6 and n7 nonintervention; weak and redundant returns >=0.299.
- Mean informative-target gain >= +0.025; conditional fixed-model 95% CI lower bound > 0; at least 2/3 trained-seed target means positive; worst trained-seed target mean >= -0.015; at least 15/24 independent seed-replicate target means positive.
- At least 4/5 informative target family gains positive; n8 gain >= 0; n16 gain >= +0.10; n16 information-gate gap versus public pair >= -0.12.
- n10 expensive and n8 one-neutral family regression each >= -0.02; n16 neutral-twelve exactly unchanged (info source count only 4).

These gates are sealed *prior to* the prospective bank. A failure of any gate yields `SCIENTIFIC_NONQUAL` even if other metrics are favorable. Descriptive trained-seed t interval is reported but, with only three models, cannot establish broad training robustness; never treat its 7,680 episode samples as 7,680 independent trained policies.

## Hygiene and handoff

Only the self-contained archive is handed through `/mnt/primesauce/Downloads/` as a transient mailbox. Extract to fresh `/dev/shm` tmpfs, use foreground short shell command, no network, installation, persistent model changes, new checkpoints, GPUs, or autonomous processes. Parent source parity is mandatory. The archive contains full code, tests, inherited source, runner, frozen protocol, manifest and verification scripts. Only the `=== SEND BACK ===` section is needed for a future adjudication. No bulky logs or sources need be returned.

The preflight uses an **untrained** fixed pilot seed `11, rep=0` under the tiny 2-episode mode (no prospective bank or historical trained model touched), and confirms all tests and integrity. `run` verifies all historical weights first, then consumes the prospective bank when the first `EVAL_BEGIN` appears. Runtime failures after that point are consumption, not a license to rerun.
