# R20N0M — Frozen Two-Read Public Option Completion Diagnostic

## Previous scientific disposition

R20N0L completed 555/555 mechanical tests and 3/3 historical model admission, but the full factorial was `LEARNED_SYNTHETIC_ROOT_GATE_ADDRESS_FACTORIAL_NONQUAL`. On n=16 informative, learned N-guard reward was 0.322882, root override 0.307569, role address 0.481823, joint 0.468785, public pair 0.657882. Root force acted on 34.03% of episodes; the root gate worsened reward, so a viable two-read plan cannot safely be substituted by a one-read override with the same unmodified continuation.

## Hypothesis

The control may be *temporally inconsistent*: a root-level two-read viability test can choose READ, but at the next decision the learned model may fail to complete complementary evidence, or may choose an unhelpful address. A paired public option tests the causal value of committing to **completing support** versus merely forcing the first READ.

This is a synthetic diagnostic, not a proof of general value of information, nor a learned policy improvement claim. All interventions are manually specified, public-only and toy-domain-specific.

## Matched arms

- `learned_guard`: frozen historical 2705-parameter R20N0I N-rank scorer with neutral-exclusion guard.
- `root_gate`: previously frozen R20N0L public viable-pair root override; no continuation change.
- `completion_only`: unchanged learned root, then after exactly one A/B read, choose a complementary B/A candidate when its *public one-step terminal value* exceeds immediate abstention.
- `root_completion`: the R20N0L root gate plus the one-step complement rule.
- `pair_start_completion`: when a learned root EXIT is overridden, start with the public best net two-read A/B plan (not an inferred sign); then allow the same complementary one-step rule. Otherwise preserve learned root. Resume learned policy after two reads.
- `pair_start_completion_exit`: same as previous, but force terminal EXIT after the first A/B pair to diagnose post-pair overreading.
- `pair`: previously frozen independent public two-read heuristic reference.

All interventions use public scene metadata, public read costs, chronological actual observations and the frozen posterior/expected terminal function. Hidden world and unread signs appear only in the evaluator. No inference-time exact VOI oracle, gradient, weight mutation, or persistent state.

## Causal limits

The two-read option can be economically worthwhile from the root *if executed*. A positive conditional one-step complement margin is not a guaranteed advantage over a learned policy that may pursue a better multi-read strategy. Therefore this option is a heuristic intervention rather than a dominance filter. Any improvement is attributed only within this fixed toy environment. Trained native R20L remains unavailable.

The controls separate: root forcing, complementary continuation, plan-address selection, terminal after completion, and the baseline public pair policy. Aggregate effects are recomputed on the actual changed trajectories, not treated as additive.

## Frozen prospective design

Training seeds 11, 23, 37; fresh R20N0M evaluation seeds 7159111, 7259123, 7359137. Fourteen R20N0K family definitions plus two previously unevaluated weak and redundant negative controls. Each family 96 episodes per seed, hidden worlds matched across arms. The prospective bank opens only after all six R20N0I trained digests reproduce. All R20L and R20N0A–L banks remain consumed and untouched.

Frozen gates are recorded in `docs/FROZEN_PROTOCOL_R20N0M.json` and implemented in `src/n0m_two_read_option.py:gates`. The gate suite is deliberately demanding: n16 pair-start reward gain >= .10, remaining gap to pair >= -.10, 8/13 target family wins, 2/3 positive per-seed gains, average target gain >= .025, maximum negative family delta not less than -.035, n16 treatment exposure, weak >= .275, redundant >= .299, and no negative-control forcing. Failure of any gate is scientific NONQUAL even if selected metrics improve.

## Hygiene

Independent fresh ZIP extraction in `/dev/shm`; no dependency on earlier transient Downloads archives. Full inherited frozen SHA lineage checked before and after execution, all 599 tests, bounded CPU-only foreground run, zero inference persistence or checkpoints, and no host OS/service/pip mutation. `=== SEND BACK ===` prints statuses, gates, metrics, and exit status. Use `run_n0m.sh preflight` before `run_n0m.sh run`; the former never opens the prospective bank. History hashes must pass before first `EVAL_BEGIN`.
