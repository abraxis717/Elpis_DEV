# R20N0J — Frozen learned neutral admission: cardinality and order transfer

## Scientific position

R20N0I prospectively qualified a learned neutral-source ranking auxiliary on the original four-source training specification plus appended two neutral sources: mean gain +0.059225 across three fresh target families, historical weight parity 3/3, no inference guard, and positive predefined gates. However, its three-seed descriptive t-interval included zero, it still read neutral evidence in 11.46% of held n6 episodes, and it regressed on some non-neutral families. The N0G public structural N-guard previously qualified in the limited synthetic environment. Therefore **learned neutral admission is useful but not a replacement for the structural safety invariant**.

R20N0J tests out-of-training-distribution transfer of that **same frozen learned controller**, rather than retraining or inventing another loss. The specific intervention is enabling/disabling the proven public N-only admission guard on identical worlds, with an additional N-blind learned student and its guarded variant to quantify the retained value of learned rank supervision. There is no hidden-world teacher, no offline oracle at inference, no new optimizer update.

## Historical admission (mandatory; before evaluation)

1. Reconstruct N0C regression parent, N0E fixed-Qpi and N0F refreshed-Qpi parents under original training code and seed 11/23/37.
2. Reconstruct N0I `n_blind` and `n_rank_aux` models with the original 120 updates, identical public training state groups, and original neutral ranking auxiliary.
3. Verify **all six frozen R20N0I student weight SHA-256 values** from the returned R20N0I scientific QUAL report; mismatch fails closed, with the new bank unopened. Also verify historical ancestor hashes.
4. Only after all three seeds are admitted, begin the fresh bank. Exact digest parity may depend on PyTorch version; evaluation must not proceed with drifted weights.

## Fresh prospective OOD families

All preserve four-read limit, public roles A/B/N, reliabilities in [.55,.99] for A/B, positive read cost and at least two A and two B sources. Each family has 96 fresh paired episodes per seed. Training and earlier prospective evaluation seeds are excluded.

| Family | Sources | Stress |
|---|---:|---|
| n6_neutral_front | 2 A, 2 B, 2 N | neutral positions first |
| n6_neutral_back | 2 A, 2 B, 2 N | neutral positions last |
| n8_neutral_four | 2 A, 2 B, 4 N | twice training N multiplicity |
| n8_neutral_four_lowcost | 2 A, 2 B, 4 N | N cost 0.015 |
| n8_neutral_four_highcost | 2 A, 2 B, 4 N | N cost 0.16 |
| n12_neutral_eight | 2 A, 2 B, 8 N | cardinality / multiplicity shift |
| n16_neutral_twelve | 2 A, 2 B, 12 N | maximum bounded 16 sources |
| n6_neutral_microcost | 2 A, 2 B, 2 N | N cost 0.001, strictly positive |
| n8_one_neutral | 3 A, 4 B, 1 N | informative source diversity shift |
| n6_no_neutral_control | 3 A, 3 B, 0 N | exact guard identity negative control |

Fresh evaluation seeds are `4158111`, `4258123`, `4358137`. The OOD cardinality families are **not** required to reproduce earlier N0I numerical gains. Every family obeys `PublicScene` maximum 16 sources; source features include source-count normalization and same-role counts beyond those seen during training. Source order permutations and features are explicitly tested.

## Paired arms

- `donor`: frozen N0F refreshed Qpi model, unguarded.
- `n_blind`: frozen R20N0I matched student without neutral auxiliary.
- `n_rank_aux`: frozen R20N0I learned neutral auxiliary, **unguarded**.
- `rank_guard`: same N0I ranking weights behind N-only public guard.
- `blind_guard`: same N-blind weights behind N-only public guard.
- `pair`: public two-source heuristic.

All rollouts receive exactly the same scene and hidden-world realization within an episode. The hidden world is held only by the evaluator; the learned scorer and guard are passed public source metadata and chronologically observed signs, never unread signs. No exact VOI planner is imported on the policy's runtime path.

## Predeclared gates

The phase scientific outcome is `LEARNED_SYNTHETIC_OOD_ADMISSION_TRANSFER_QUAL` only if all are true:

- All six N0I student hashes across three seeds reproduced before prospective evaluation.
- `rank_guard` reads zero neutral sources in all OOD families.
- In no-neutral source control, `rank_guard` has exact return parity with `n_rank_aux`; `blind_guard` likewise matches `n_blind` per episode.
- Across the **nine** N-containing families, mean guard gain over learned-only is at least -0.005, and mean learned-only gain over N-blind is at least +0.01.
- Across those nine families, guarded learned mean pair-heuristic gap at least -0.04; at least 6/9 family guard gains nonnegative.
- At least 2/3 seeds have nonnegative mean guard gains across the nine N families.
- Guarded learned reward remains ≥0.25 in every N-containing family.

These are an **out-of-distribution robustness qualification** of this synthetic role-specific intervention, not a native Elpis admission guarantee. Failure is `LEARNED_SYNTHETIC_OOD_ADMISSION_TRANSFER_NONQUAL`. The descriptive t95 interval is not a substitute for the frozen gates. Individual sample returns need not improve when a guard reroutes an imperfect learned continuation; no claim of per-episode domination is made.

## Execution boundary

`run_n0j.sh preflight` verifies all source pins and all 491 tests then runs an untrained, nonprospective pilot on seed 854002. `run_n0j.sh run` first verifies source pins, tests, reconstructs and checks historical trained hashes, then evaluates the fresh bank. Only `EVAL_BEGIN` marks the new bank consumed. Both modes run in `/dev/shm` only; Torch weights RAM only, no checkpoints, no writes to source files, no host mutation, no network, no pip, no GPU. No previous Downloads ZIP dependency. 40-minute upper runtime; fixed three seeds; 96 episodes ×10 families per seed, at most 4 reads each, at most 16 sources.

Return the compact `=== SEND BACK ===` report. Parent R20L native integration remains HOLD because authentic source authority is not available; all older prospective banks are consumed and untouched.
