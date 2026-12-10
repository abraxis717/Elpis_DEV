# R20N0K — Frozen informative-source next-address ablation

## Disposition entering this experiment

R20N0J scientifically qualified frozen learned neutral-source ranking transfer on 10 fresh synthetic source families, with zero N reads by the unguarded N-rank student and exactly zero incremental reward from activating the N guard. However, on some source layouts the learned student remained worse than a public pair heuristic (n16 with 12 neutral sources: -0.038802; n8 with four cheap neutral sources: -0.035191). Its learned rank also lost return to the N-blind control in some families. This is not a native Elpis R20L utility claim.

The next question is *whether the same learned controller's informative A/B source-address choice is the remaining bottleneck*. The intervention changes which informative source gets read, **never** the learned model's READ/EXIT decision at the same state. It uses **no oracle, unread signs, exact planner, or new weights** at inference.

## Frozen public-only interventions

All arms share the *same frozen R20N0I N-rank model* and the qualified N-only public filter (the J study found the learned model already avoided N in its prospective layouts). The four policies are:

1. `learned_guard`: learned source address and learned READ/EXIT, guarded against neutral actions.
2. `root_maxp`: if and only if the learned controller reads at the root, redirect that read to the feasible A/B source with greatest public reliability. At later states use the learned source address.
3. `all_maxp`: after each learned READ decision, redirect that action to the feasible A/B source with greatest public reliability. This is **not guaranteed to be optimal**: a counterexample exists where a lower-reliability source is the better next read because preserving the stronger source has adaptive option value.
4. `role_completion`: if the learned controller reads while one latent role has not yet been observed, select the highest-reliability public candidate of the missing role. At the root, select the highest-reliability A/B source; after both roles have evidence, leave learned addressing intact. It is a heuristic, **not a dominance guarantee**.

The public proposal only **swaps the Q scores of two candidate actions**; thus the multiset of READ Q values, maximal READ value, and EXIT value remain identical. It never compels a READ when the original controller exits. Subsequent trajectories may differ, and therefore later gate decisions may differ in subsequent states. The N guard remains identical across arms and must yield zero neutral reads.

## New prospective bank and finite budget

Fresh seeds (independent of all N0I–N0J banks) are 5159111, 5259123, and 5359137, each with 96 episodes on each of 14 families (10 historical OOD *family definitions with newly sampled worlds* plus four new informative-only source cardinalities n=6,8,12,16). Exactly three historical training seeds 11,23,37, reconstructed with mandatory original six N0I student weight hashes **before** evaluation starts. Source max n=16, read ceiling 4, no persistent write. No trained weights saved, no new updates, no introspective oracle at runtime.

The 13 target families exclude the n6/no-neutral historical control from frozen reward-promotion averages, but that control remains in full evaluation. All other 13 target families are predeclared (including four new all-A/B cardinalities).

Each policy receives the identical public scene and complete hidden world only through the offline rollout evaluator; neither scorer nor address proposal sees hidden variables or unread signs. Report realized reward, reads, root address change frequency, pair-heuristic gap, and source-level behavior for every family and seed.

## Frozen exploratory promotion gates

The `role_completion` arm qualifies **only if all** of:

- Historical R20N0I six weight hashes: 3/3 seeds exact.
- No neutral reads from any of the four arms.
- Role-completion root address changes in >1% of the evaluated target cases, proving nontrivial treatment.
- Mean target-family reward gain over the learned+N-guard baseline ≥+0.012.
- At least 2/3 seeds show positive mean target-family gain.
- Role-completion reward improves in ≥8/13 target families.
- Worst target-family regression ≥-0.020.
- Mean gap to the public pair heuristic ≥-0.025.
- No reward regression worse than -0.005 in either `n16_neutral_twelve` or `n16_informative`.

The root-only and all-depth max-reliability arms are *diagnostic comparators*, not candidates for promotion under an unannounced gate. Exploratory gates are descriptive and not a guarantee of generalization. If all gates pass, disposition `LEARNED_SYNTHETIC_INFORMATIVE_ADDRESS_UTILITY_QUAL`; otherwise `...NONQUAL`.

## Reproducibility and hygiene

R20N0J source files and manifest are frozen and verified; new code lives only in `src/n0k_*`, `tests/test_n0k_*`, `run_n0k.sh`, `verify_n0k_parent.py`, and the N0K protocol files. The runner does full pre/post source checks, executes a separate untrained pilot in `preflight` mode, and requires original N0I weight hashes in `run` mode before marking the new bank used. RAM-only weights, `/dev/shm` extraction, capped runtimes, bounded episodes, stdout/stderr visible, no persistent host mutation, no network, no installation. Older prospective banks consumed/untouched; original R20L parent still absent, native Elpis qualification HOLD.
