# R11F latent controller contract: specialized functions, the cycle, state sufficiency and the trainless prototype

**A hand-designed representation is not a learned latent reasoning model.** Nothing in R11F is trained, fitted or
learned. The encoders are explicit functions of the exact reasoning state. The controllers are hand rules or exact
planners. R11F adds no neural parameter, does not touch the Tower and introduces no learned objective. The code is in
`src/ralph/latent.py` (contracts, encoders, sufficiency analysis, prototype loop, traces) and
`src/ralph/integration/latent_bench.py` (the evaluator's side). Results are in [R11.md](R11.md#r11f-latent-controller-foundations).

This document specifies what a later learned recurrent RALPH controller would have to satisfy. It does not
claim that such a controller exists, is feasible at a useful size, or would perform well.

## 1. Specialized functions (brief 8.1)

The latent controller is not a general reasoner and not a language model. It has eight narrow functions. Each
one already has an exact, trainless counterpart in R11, and the learned version would have to match that
counterpart's contract.

| function | exact counterpart in R11 | authority |
|---|---|---|
| represent unresolved task state | `deliberation.ReasoningState` and its `StateContract` (R11D) | RALPH (truth-free observable record) |
| maintain candidate hypotheses | `ReasoningState.possible_violators`, `family_members` | RALPH proposes; BunnyNet eliminates on the evidence |
| evaluate evidence sufficiency | `Admission.assess` / `Admission.certify` (robust admission, R10C/R11D) | **BunnyNet only** |
| evaluate prospective operations | a planner's action values (`Search.q`) or a rule | RALPH |
| select an internal reasoning action | `Controller.decide`, inside the action mask | RALPH, bounded by the mask |
| revise the state after the result | `deliberation.transition` (checked; a refused transition keeps the state) | the transition function, not the controller |
| decide whether more computation has value | the stop value against the action values, under action and compute budgets | RALPH |
| stop or abstain | STOP asks BunnyNet for a commitment; ABSTAIN ends without one | a commitment exists only through BunnyNet's verified certificate |

Token generation remains the Tower's responsibility. BunnyNet remains the independent epistemic admission authority.
The controller's output is an action, a stopping disposition or a contribution to the reasoning state. It is never a
vocabulary distribution.

## 2. The cycle (brief 8.2)

```
exact reasoning state S_t (observable, truth-free)
  -> observation: encoding E(S_t) with the action mask and the remaining compute   (LatentInput)
  -> controller: ACT(a) | STOP | ABSTAIN                                            (Decision)
  -> host: the operation, expert call or retrieval; its observed consequence o_t
  -> S_{t+1} = transition(S_t, a_t, o_t)          (a refused transition keeps S_t; the episode abstains)
  -> BunnyNet's assessment of S_{t+1}              (the only source of certification)
  -> E(S_{t+1}) ...
```

`run_latent_episode` implements the cycle under a bounded resource policy. The compact state is always recomputed
from the exact state and is never updated on its own. This is deliberate: it keeps every sufficiency question
answerable against the exact reference. A learned recurrent controller would instead carry its own state, and the
sufficiency question then becomes whether *that* state, together with the controller's memory, supports the optimal
decisions. Section 4 measures exactly that for each candidate encoding.

The architecture is a proposal, not an already qualified neural implementation.

## 3. Prototype contracts (brief 8.4)

| contract | specification | enforced by |
|---|---|---|
| observation | a `LatentInput` with exactly four fields: encoder name, vector, mask ((label, allowed, reason) for every declared action), remaining compute. Nothing from the host or the evaluator. Only a privileged exact planner also receives the exact reasoning state, which is observable and truth-free | `run_latent_episode`; test `test_inputs_are_truth_free`; LF9 |
| state update | only through `deliberation.transition`. A transition that is refused (a foreign observation) ends the episode ABSTAINED / TRANSITION_REJECTED. The step is recorded with the unchanged state's digest | C20; injection MALFORMED_OBSERVATION |
| action mask | a decision that names a masked action (ALREADY_REPORTED, KNOWN_UNAVAILABLE, EXHAUSTED, OVER_BUDGET, AVAILABILITY_UNDECLARED) or an undeclared one ends the episode MASK_REFUSED. The host never sees the action | C22; injections MASKED_ACTION, UNDECLARED_ACTION |
| budget accounting | action costs are charged against the task budget (the mask excludes what the budget cannot pay). Compute is charged per decision (`DECISION_UNITS`) and per planner node, plan included. Past `max_steps` or `compute_limit`, the outcome is RESOURCE_EXHAUSTED with no commitment | tests; LF7(c) |
| termination | STOP commits only if, in order: BunnyNet certifies the actual evidence at the controller's level K; `verify_robust` finds no problem; a privileged planner's own commit rule agrees; the adaptivity rule holds. Otherwise ABSTAINED with the reason | LF7(d) |
| adaptivity rule (R11D) | a controller whose decisions can depend on reading values commits only at a (design, family) pair it declared before reading any value, with at most K pairs at level K. A non-privileged controller counts as value-blind only if its encoder is (`VALUE_BLIND_ENCODERS = (DESIGN_FEATURES,)`). Otherwise it must declare its pairs, or the result is ADAPTIVITY_UNDECLARED | injections UNDECLARED_ADAPTIVITY, SET_EXCEEDED, ALLOCATION |
| independent verification | a controller's claims (`Decision.claims`, for example a certificate or an interval of its own) are recorded and have no effect. Only `Admission.certify` on the exact state commits, with BunnyNet's own interval | C19; injection FORGED_CERTIFICATE |
| deterministic replay | `replay` re-runs a controller on a recorded episode's observations and must reproduce the episode digest: every input digest, decision, observation, cost, compute charge and state digest, and the disposition | C23; LF7(b) |

## 4. State sufficiency (brief 8.3)

**Reference.** For each task, `Reference` solves the exact Bayes problem at K = 1 under the declared model over every
canonical reasoning state reachable from the task's initial support. It covers every action and every outcome, and
gives V*, every action value and the optimal decision set (STOP or an action). The reference ignores R11D's adaptivity
allocation, so it measures the information a controller needs before any restriction on where it may commit.

**Candidate encodings.**

| encoder | content |
|---|---|
| ESTIMATE | the precision-weighted point estimate only |
| ESTIMATE_INTERVAL | the estimate with BunnyNet's K = 1 disposition and interval |
| ESTIMATE_INTERVAL_BUDGET | the same with the remaining budget |
| SUFFICIENT_STATISTICS | per-source (count, sum of canonical readings), the reports, availability, spent |
| CONTRACT_SUMMARY | R11D's explicit-state contract without the raw evidence values |
| DESIGN_FEATURES | a 13-number value-blind vector: counts, availability codes, report codes, remaining budget, plausible family members, R10's pinned criterion |
| FIXED_FEATURES | 17 numbers: BunnyNet's certified flag, interval width, estimate, consistency code, then DESIGN_FEATURES |
| EXACT | the exact planning key (the reference) |

**Measures.** A controller sees an encoding together with the mask.

- **Decision collisions:** observation groups with no common optimal decision. Any rule that sees only the current
  observation is suboptimal somewhere in such a group. Reported over all reachable states and over the states the
  reference policy reaches.
- **Value aliasing:** groups that contain different V*.
- **Predictive violations:** groups whose states differ in stop value or in the distribution of the next observation.
  In those groups the encoding is not a Markov state for its own future.
- **Information loss V* − V_obs:** V_obs is the best expected utility of any controller that sees only the
  observations and remembers all of them together with its own actions, that is, any recurrent controller fed by the
  encoder. It is computed by an exact recursion over beliefs. The loss is reported as unknown (never estimated) when
  the recursion exceeds its budget.

Decision collisions and information loss answer different questions. A collision means the encoding is not enough for
a memoryless controller. Positive information loss means that even unlimited memory of the encoding's history cannot
recover the optimal decisions. "Do not assume that a small vector is sufficient merely because it reconstructs the
current estimate": ESTIMATE reconstructs the estimate exactly and is the most insufficient encoding measured.

**Constructed decision pairs.** For every aspect the brief lists, `aspect_pairs` constructs every pair of reachable
histories that differ in that aspect only and whose exact optimal next decisions are disjoint. An encoding that maps
such a pair to one encoding and one mask is insufficient for that aspect.

| aspect | construction |
|---|---|
| TASK_TARGET | the same history under the task and under a variant with the loss doubled (utility target) or u_max halved (precision target) |
| REMAINING_UNCERTAINTY | same design, reports, availability and spent; different reading values |
| MODEL_ALTERNATIVES | same readings, availability, spent and diagnostics run; different reports |
| IDENTIFIABILITY | any pair above whose BunnyNet identifiability status (UNIDENTIFIABLE at K = 1) differs |
| VERIFICATION_OBLIGATIONS | the same history with and without one more diagnostic: the obligation outstanding vs. discharged |
| EVIDENCE_PROVENANCE | the same value multiset, reports and spent, from different sources |
| REMAINING_RESOURCES | same readings, reports and availability; different spent |
| AVAILABLE_ACTIONS | same readings, reports and spent; different availability |
| RECENT_OUTCOMES | two outcomes of one action from one history |
| TERMINATION | any pair above where one history's only optimal decision is STOP and the other's exclude STOP |

Some aspects cannot produce a pair in some families: a family without diagnostics has no model alternatives. The
reported counts say so; an absent aspect is not a pass.

## 5. Reference traces (brief 8.5)

Schema `R11F_REFERENCE_TRACE_V1`, one JSON object per line. Each record holds:

- `task`: name, family, digest, budget, reward, loss, abstention value, alpha, delta, u_max, scope, sources,
  diagnostics.
- `generator`: controller, kind, encoder, value-blindness, K, `representation: HAND_DESIGNED`, `learned: false`, and
  for planners the class-optimality certificate.
- `steps`, each with:
  - the observable state: `input.history`, `input.mask` (the admissible actions), `input.remaining_budget`,
    `input.design_features` and `input.fixed_features`;
  - the decision, the outcome, the resource cost and the resulting state;
  - `labels.reference`: the exact K = 1 Bayes action values under the declared model;
  - `labels.generator`: the planner's own route values, where available.
- `termination`: the verification disposition, its reason, BunnyNet's interval, spent and compute.
- `evaluation`: **evaluator only**. It holds the world, theta, the scenario, correctness, the realized final utility,
  the actual cost and scope validity. It is never part of an input, and `validate_trace` rejects any evaluator field
  at any depth of an input.

**Kinds.**

| kind | criterion |
|---|---|
| POLICY_OPTIMAL_DECLARED_MODEL | generated by R11D's `oc_exact` with a certificate (`class_optimality`) that its plan is optimal (Bayes, declared model) over R11D's admissible class, in the world the model declares. Every decision is optimal under the generator labels, which the validator checks. The admissible class is the value-blind plans at K = 1 plus the value-adaptive plans that commit at no more than K declared pairs for each K on the ladder. The certificate compares the plan's value with the exact value-blind optimum and with the exact unrestricted optimum at each K: exact where that plan is itself valid, an upper bound on the constrained optimum where it is not |
| MODEL_RELATIVE | the same planner in a world that violates the declared model. Its values are relative to a model the world does not satisfy |
| HEURISTIC | every other generator: the hand rule, and planners without the certificate (for example where a restricted plan falls short of an unrestricted upper bound) |

The specimen is small: three traces per task, two tasks per family, from the trace seeds 2250–2251, which lie outside
every evaluation bank. A later R12 must not evaluate on them. It is a format specimen, not a training corpus.
Imitating the current planner is not assumed to solve the problems that disqualified it. Section 3 of
[R12_OBJECTIVE.md](R12_OBJECTIVE.md) states why.
