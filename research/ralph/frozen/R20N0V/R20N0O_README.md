# R20N0O — Selective public two-read option admission (R0)

## Standing authority and status

Parent: `R20N0N_FROZEN_IID_DISTRIBUTION_ALIAS_REPLICATION_R0`, source membership pinned byte-for-byte by `docs/R20N0N_FROZEN_SOURCE_SHA256.txt`, which is itself a byte-identical copy of the parent's sealed `SOURCE_SHA256.txt`.

R20N0N: mechanical PASS 631/631, scientific NONQUAL. The two identically distributed six-source panels were distinct random draws; eight fresh IID replications yielded option gain **−0.007687**. The same original option gained **+0.124201** (n12 informative) and **+0.217309** (n16 informative) in the prior prospective R20N0N panel. Those are previous measurements and were used to motivate the R20N0O hypothesis; they are **not** prospective evidence for R20N0O. All earlier prospective banks remain consumed, without reuse.

## Hypothesis

The two-read option can be useful but should not always be invoked. The first frozen selective rule tests whether there are **at least eight informative A/B sources** and a publicly viable positive-net-return A/B pair at root. This is a crude cardinality-dependent heuristic, not a theorem, not a learned selector, and not sufficient for general Elpis/RALPH admission.

## Matched arms

- `learned_guard`: reconstructed, frozen N0I n-rank scorer with qualified N-only guard; no option.
- `always_option`: frozen R20N0M `PublicOption(root=True,pair_start=True,completion=True)`; no additional gate.
- `info_gate`: invoke the identical option only if at least **8 A/B sources** are publicly available and the public prior pair estimate exceeds the fixed UNKNOWN return 0.30.
- `total_gate`: competing heuristic using **8 total sources**, ignoring the neutral/source distinction, but the same public pair viability requirement.
- `info_terminal`: same `info_gate`, but force a terminal decision after completing A/B; diagnostic only.
- `pair`: original independent public pair heuristic.

All arms see the same scene, hidden world, costs, scores, maximum of 4 reads, and qualified N-only guard. Only the two admission rules differ; there is no training, hidden outcome access or reference oracle at inference. All future policy state is transient.

## Frozen evaluation design

Three historical trained seeds `(11,23,37)` must reconstruct their six original hashes before any fresh evaluation begins. The frozen fresh evaluation seeds are `{11:9259731, 23:9359743, 37:9459757}`. Each evaluates 96 paired scenes for every one of **15 families**, totaling **4,320 scene-seed evaluations**, with all four controlled policies and the terminal diagnostic on each. Families: n6 IID alias, n7 informative boundary, n8, n9, n10 informative, n10 expensive, n12, n16 informative, n8 four neutral, n8 one neutral, n12 eight neutral, n16 twelve neutral, n6 neutral back, weak, redundant.

The n6 IID alias is the exact scene generator that caused the R20N0M apparent alias conflict. Public n6 and n7 admission must be exact identity; the n8, n9, n10, n12 and n16 informative panels determine whether scale-specific selection is useful. Neutral-role multiplicity distinguishes the total-count heuristic from the informative-count heuristic. Weak and redundant are explicit negative controls.

Predeclared promotion requires: all historical source/model authority; exact n6 and n7 nonintervention; weak/redundant abstention; sufficient n8/n10/n16 treatment exposure; n16 reward gain >=+0.10, n16 gap to pair >=−0.12, average informative n8/n9/n10/n12/n16 gain >=+0.025, at least 3 of 5 family improvements, worst regression >=−0.035, positive target gain in >=2 of 3 training seeds, no regression on n16 neutral family, and no more than −0.020 regression on n10 expensive evidence. These gates were defined before the new bank opened. Failure of any gate is scientific NONQUAL even if other results improve.

## Critical inference limitation

This is an exploratory **handcrafted selection policy**. The study does NOT show a learned invocation controller and does NOT qualify native R20L, RALPH, or deployed Elpis. It can at most validate bounded utility of one public selection feature and motivate a subsequently learned selector on separately frozen prospective seeds.

## Execution and hygiene

Only the new ZIP must be in `/mnt/primesauce/Downloads` (transient mailbox). Extract and run under a `mktemp -d /dev/shm/...` location with automatic removal. No host mutation, no checkpoints, no caches outside tmpfs, no old Downloads dependency, no GPU use or runtime weight updates. `run_n0o.sh preflight` runs all tests and a tiny **untrained** pilot, leaving the bank unopened. `run_n0o.sh run` first checks sealed sources and all historical hashes and then consumes the prospectives upon the first `EVAL_BEGIN`. The runner prints exactly `=== SEND BACK ===` with authoritative metrics, source pins, dispositions, blockers, and final exit status. No standing autonomous processes.
