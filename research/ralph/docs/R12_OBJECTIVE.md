# R12 objective (proposal): what a learned latent controller would optimize, and what it may never touch

**Status: a documented proposal. Nothing here is implemented or trained in R11.** R11 runs no training, fits no
reward and adds no neural parameter. This document fixes the objective, the constraints and the preconditions
before any learned controller exists, so that a later R12 cannot choose them after seeing its results. The
contracts it relies on are in [R11F_LATENT_CONTRACT.md](R11F_LATENT_CONTRACT.md). The evidence it cites is in
[R11.md](R11.md).

## 1. The objective

A learned controller π acts in the R11F cycle. It sees `LatentInput`s, chooses ACT / STOP / ABSTAIN, and commits only
through BunnyNet. For one episode, with the evaluator's truth θ and BunnyNet's committed interval [ℓ, u], the return
is:

```
G(π) =   R · 1[commit, θ ∈ [ℓ, u]]                        task completion (correct commitment)
       − L · 1[commit, θ ∉ [ℓ, u]]                        incorrect commitment
       + A · 1[no commitment]                             abstention (refused STOP, ABSTAIN, exhaustion)
       − Σ_t c(a_t)                                       action cost (actual, as the host charged it)
       − λ_c · units(π)                                   computation (decisions + planner nodes + any learned
                                                          forward passes, in declared units)
       − λ_x · 1[RESOURCE_EXHAUSTED]                      resource exhaustion (in addition to A)
       − λ_q · 1[commit] · (u − ℓ) / (2 u_max)            evidence quality: the committed interval's width
                                                          relative to the precision target
```

R, L, A, u_max and the action costs are the task's declared values. The prices λ_c, λ_x and λ_q are declared exchange
rates, fixed before training and reported with every result. R11D's net values already depend on λ_c, so the
break-even price is part of any result (R11D: positive deliberative utility over the strongest heuristic only below
2.8e-5 per unit in A and 3.6e-8 in C).

**Evaluation metrics, reported for every result and never folded into one number:**

| metric | definition |
|---|---|
| expected return | E[G] per family, with a seed-bootstrap CI95 over tasks |
| miss rate | incorrect commitments per commitment and per task; it must stay within BunnyNet's level α + δ wherever the declared scope holds |
| commit and abstention rates | with abstention reasons (NOT_CERTIFIED, RISK_EXCEEDS_REWARD, ADAPTIVITY_*, RESOURCE_EXHAUSTED) |
| action and compute cost | the means and the tail |
| regret against a qualified reference | `V_ref − E[G]`, where V_ref is the value of a reference policy with a certificate: an R11F POLICY_OPTIMAL plan (class-optimal, declared model). Where the plan has no certificate, the regret is reported as an interval [`V_valid − E[G]`, `V_upper − E[G]`] between the best valid plan and the unrestricted upper bound. Never against the unrestricted K = 1 policy alone: that policy is not an admissible controller (section 3) |
| model-relative degradation | the same metrics in each misspecified world of R11D (wrong noise, wrong availability, costlier actions, unmodeled dependence, family omits truth, different consequences, prior shift) |
| state sufficiency | the R11F measures (decision collisions, information loss V* − V_obs) applied to the learned state, which a probe must decode against the exact reference |

## 2. Hard obligations outside the learned reward

None of these may be approximated by a reward term, learned, relaxed by training, or traded against return.

1. **Admission is BunnyNet's.** A STOP is a request. A commitment exists only if BunnyNet certifies the actual evidence
   at the controller's level K and `verify_robust` finds no problem. The learned controller's outputs never include a
   certificate, an interval or a coverage claim, and anything it asserts is recorded and ignored (R11F
   FORGED_CERTIFICATE).
2. **The mask is a constraint, not a penalty.** Masked and undeclared actions are refused before they reach the host
   (MASK_REFUSED). The policy's output distribution is restricted to the mask; refusals in training are bugs, not
   negative rewards to be learned from.
3. **The adaptivity allocation is structural.** A controller whose decisions depend on reading values commits only at
   (design, family) pairs it declared before reading any value, with at most K pairs at level α/K. A learned
   value-adaptive controller must therefore either:
   - be value-blind (decide on designs, reports and availability only: `DESIGN_FEATURES`, R11D's BLIND route);
   - declare its pairs from the specification before the episode and pay the K price;
   - or accept that its commitments are refused (ADAPTIVITY_UNDECLARED, ADAPTIVITY_SET_EXCEEDED,
     INVALID_ADAPTIVITY_ALLOCATION).

   No reward term can buy an exception. A learner that adapts its stopping to the values without a declaration has
   simply invalidated BunnyNet's coverage, and the loop refuses its commitments.
4. **Truth isolation.** Training inputs are `LatentInput`s and, for imitation, trace inputs that pass
   `validate_trace`. No evaluator field (world, θ, scenario, correctness, realized utility, actual cost, scope
   validity) appears in any input at any depth. Returns are computed by the evaluator after the episode.
5. **Determinism and replay.** Every evaluated episode must replay to the same digest (C23). A learned controller is
   evaluated frozen. Its compute is charged, not hidden.
6. **No gradient or search path into the verifier.** BunnyNet is exact and discrete. Its internals are not
   differentiable and no surrogate of it is trained. The controller sees only BunnyNet's published outputs: the
   certified flag, interval, disposition and consistency, as in `FIXED_FEATURES`.

**The controller must not learn to bypass the verifier.** By construction it cannot commit without BunnyNet.
Three further training-time checks are required:

- the injected violations of R11F (masked action, undeclared action, forged certificate, foreign observation,
  undeclared adaptivity, set exceeded, invalid allocation) must all be refused for every checkpoint;
- the reward must be invariant to any claim the controller makes;
- the training worlds must include the misspecified ones, so that exploiting a declared-model artifact is visible as
  model-relative degradation rather than rewarded.

## 3. Why imitating the current planner is not assumed to work

R11F measured four reasons on 120 held-out tasks (seeds 2200–2219). The numbers are in
[R11.md](R11.md#r11f-latent-controller-foundations).

1. **The natural imitation target is not an admissible controller.** The exact K = 1 Bayes policy, the unrestricted
   optimum and the obvious "teacher", commits at more than one (design, family) pair on 20 of 20 tasks in A, C and F,
   11 in B and 12 in D; only in E is it a valid allocation (LF8). Under the adaptivity rule its commitments are
   refused: run as a controller, it was refused in 398 of 400 A episodes, 388 C and 397 F. A student that imitated it
   faithfully would inherit an invalid allocation.
2. **The admissible optimum is not always known.** R11D's `oc_exact` plan carries R11F's class-optimality certificate
   on 89 of 120 tasks, and on none in C. Where it falls short of an unrestricted upper bound, its traces are labelled
   HEURISTIC, and the regret reference is an interval, not a number.
3. **The planner is model-relative.** Under misspecification R11D's planners commit wrongly (in A under
   family_omits_truth, in 736 of 800 episodes). Imitation copies the model's errors along with its decisions.
4. **The planner's advantage is narrow.** R11D found that the deliberative advantage is mostly value-blind contingent
   planning. The value of conditioning on readings was positive in one family (C), small, and captured by a depth-1
   lookahead at about 6% of the compute. R11F's sufficiency results agree: the value-blind encoding (DESIGN_FEATURES)
   lost no value on exactly the 89 tasks where `oc_exact` is certified class-optimal, and it lost value on every C
   task. Where the plan is certified, a learned controller can at best match it under the declared model. Its
   prospective benefit there is amortized compute, and R11D's break-even prices bound that benefit. A learned
   controller trained on misspecified worlds might degrade less than a model-relative planner, but nothing in R11
   measures that.

R11F also measured what a learned state would need:
- Compact encodings that reconstruct the estimate (ESTIMATE, ESTIMATE_INTERVAL) lose decision-relevant information
  even for a controller with perfect memory: ESTIMATE on 67 of 120 tasks, ESTIMATE_INTERVAL on 49.
- R11D's own contract summary loses the calibration report under accepted declarations (19 of 20 E tasks).
- The per-source statistics with reports, availability and spending (SUFFICIENT_STATISTICS) lost nothing on any of
  the 120 tasks, but only for a recurrent controller with memory: as a memoryless observation they still collide.
- FIXED_FEATURES, a fixed-width vector of BunnyNet's view, the pooled estimate and the value-blind design features,
  lost value on one task (A2217). There, which of two equal-variance suspects read higher decided the next action,
  and the pooled estimate cannot tell. Its preregistered sufficiency (LF5) failed.

A learned state must therefore carry per-source information and memory, and it must be probed against the exact
reference rather than assumed sufficient because it reconstructs BunnyNet's view.

## 4. Preconditions for R12 training (blockers carried out of R11)

R12 training should not begin until each of these is resolved, or explicitly accepted as a scoped limitation:

1. **Positive deliberative utility.** No family yet shows a learned-controller-sized gap. The exact planner's
   advantage over the strongest direct or greedy baseline is narrow and mostly value-blind (R11D). The absence of
   positive deliberative utility remains a blocker for learned controller training.
2. **Real evidence.** The real-evidence obligation is HOLD (R11E). Every R11 result is synthetic or computational
   and model-relative.
3. **A qualified regret reference.** On tasks without a class-optimality certificate (31 of 120 held-out tasks,
   including all of C), the admissible optimum is unknown. Either an exact constrained solver or a reported bound gap
   is needed before regret can be a training signal there.
4. **An allocation method.** A value-adaptive learned controller needs a way to declare its committing pairs from the
   specification before reading values. No such method exists. A value-blind learned controller needs none.
5. **Tower interface qualification.** The typed interface of
   [R11F_TOWER_INTERFACE.md](R11F_TOWER_INTERFACE.md) is a proposal. No neural state is mutated and no Tower code
   changes in R11.

Training scale, when it comes, should start where the measurements say a learned state can be sufficient and small:
the six declared families, with held-out seeds and the misspecified worlds as the first out-of-distribution test.
It should not start with a corpus. The R11F trace specimen (seeds 2250–2251) is a format check and must not be used
for evaluation.
