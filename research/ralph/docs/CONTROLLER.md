# RALPH controller (R9D): decision interface and deterministic reference controller

Modules: `ralph.decision` (shared Bellman operator), `ralph.contracts` (actions, rewards, episode
records), `ralph.evidence` (acquisition candidates, synthetic evidence source), `ralph.controller`
(planning oracle, acquisition problem, baselines, episodes, data-dependent stopping) and
`ralph.scenarios` (BN-C16 nonprospective mechanics fixtures). No module adds learned parameters,
trains a model or imports torch, the Tower, a frozen RALPH source or a phase module.

## 1. Decision interface

    J(a | b) = E[L(b) - L(b (+) o) | b, a] - C(a),     L = -terminal value

    Q(a | b) = -C(a) + sum_o P(o | b, a) V(b (+) o),   V(b) = max(terminal(b), max_a Q(a | b))

* **Action-outcome model.** Explicit and declared: each candidate's success probability. Under
  BunnyNet's declared linear model with known covariances, identifiability, V, every bias term
  and the admission decision depend only on designs, covariances and provenance, so a
  successful read moves the belief deterministically. Values are exact Fractions **under the
  declared rewards, costs and outcome model**; they are not empirical values.
* **Terminal values.** COMMIT (declared reward) if BunnyNet would admit the query, else ABSTAIN
  (declared reward). There is no reward entry or action for an unsupported commitment.
* **Shared operator.** `ralph.decision.plan` (full recursion or k-step lookahead), `one_step_values`
  (J) and `evaluate_policy` (exact value of a fixed policy). The same operator reproduces the
  frozen AE, AG and AJ planners bit for bit (value, action, root Q values and node counts) on
  30 + 13 + 10 cases with 0 mismatches. The comparison is sensitive: reversing the
  outcome order is detected in 3 AE cases and a zero tie tolerance in 4. The phase problems are discrete
  finite-state Bayesian problems and the BunnyNet problems are continuous linear-Gaussian
  states; only the operator is shared, never a result.
* **No optimal-EIG claim.** The uncertainty-only baseline ranks reads by Gaussian information gain
  det(P0 + G')/det(P0 + G) under a declared prior P0. It is labelled as a heuristic: entropy
  reduction is not task value (S1, S2 show it choosing the wrong read).

## 2. Hard epistemic constraints

* `run_episode` reaches COMMIT only through `BunnyNet.admit` and `BunnyNet.commit_answer` on the
  live state; every COMMIT episode has exactly one `ANSWER COMMITTED` entry in BunnyNet's audit log,
  every ABSTAIN episode none (tested for every scenario, policy and world).
* Planning sees a `DesignView`, which has no estimate field. Data are read once, when BunnyNet
  admits the answer. The stopping time and the committed design depend only on the declared
  candidates and on which acquisitions succeeded, never on observed values. A fixed-time coverage
  statement at that single look is consistent with this **provided acquisition failures are
  independent of the observation noise** (an assumption of the outcome model, not something the
  controller checks). The planned design quantities equal the live ones after every real
  acquisition (tested).
* A controller whose stopping depends on observed values (`run_sequential_sign`) declares every
  look adaptive with its index. BunnyNet refuses FIXED_TIME for such looks; UNION_SCHEDULE is
  the supported scope, conditional on per-look validity (BN-C15).
* External revisions are applied transactionally and force re-planning from the live state; an
  admission certificate issued before a revision is `REJECTED_STALE` afterwards.
* A planning node budget that runs out yields ABSTAIN with reason `RESOURCE_EXHAUSTED` and
  `resource_limited = True`, never a claim that no admissible plan exists.

## 3. BN-C16 measurements

Reproduce with `PYTHONPATH=src python -B qualification/r9d_controller_matrix.py`. Rewards:
COMMIT 1, ABSTAIN 0. Coverage: Chebyshev, α = 1/4, fixed time at the single data look. Exact
expected values under the declared model (✓ = equal to the optimum):

| Scenario | Lesson | no_acquisition | fixed_order | uncertainty_only | task_value_greedy | calibration_aware | exact_dp |
|---|---|---|---|---|---|---|---|
| S1 | most informative != most task-relevant | 0 | -1/10 | -1/10 | 9/10 ✓ | 9/10 ✓ | 9/10 ✓ |
| S2 | a calibration read beats a correlated read | 0 | -1/20 | -1/20 | 9/10 ✓ | 9/10 ✓ | 9/10 ✓ |
| S3 | complementary reads: useless alone, admissible together | 0 | -3/20 | 17/20 ✓ | 0 | 17/20 ✓ | 17/20 ✓ |
| S4 | abstention beats an unsupported commitment | 0 ✓ | -3/10 | -3/10 | 0 ✓ | -3/10 | 0 ✓ |
| S5 | an explicit outcome model changes the optimal plan | 0 | 3/4 | 3/4 | 4/5 | 17/20 ✓ | 17/20 ✓ |

Planning nodes for the optimal plan: S1 2, S2 2, S3 6, S4 7, S5 5.

Realized single episodes in the deterministic synthetic worlds:

| Scenario | Policy | World | Final | Acquired | Net | Claim holds in world |
|---|---|---|---|---|---|---|
| S1 | no_acquisition | world | ABSTAIN | – | 0 | – |
| S1 | fixed_order_1 | world | ABSTAIN | y_precise | -1/10 | – |
| S1 | uncertainty_only_1 | world | ABSTAIN | y_precise | -1/10 | – |
| S1 | task_value_greedy | world | COMMIT | x1 | 9/10 | True |
| S1 | calibration_aware_1 | world | COMMIT | x1 | 9/10 | True |
| S1 | exact_dp | world | COMMIT | x1 | 9/10 | True |
| S2 | no_acquisition | world | ABSTAIN | – | 0 | – |
| S2 | fixed_order_1 | world | ABSTAIN | corr | -1/20 | – |
| S2 | uncertainty_only_1 | world | ABSTAIN | corr | -1/20 | – |
| S2 | task_value_greedy | world | COMMIT | cal | 9/10 | True |
| S2 | calibration_aware_1 | world | COMMIT | cal | 9/10 | True |
| S2 | exact_dp | world | COMMIT | cal | 9/10 | True |
| S3 | no_acquisition | world | ABSTAIN | – | 0 | – |
| S3 | fixed_order_2 | world | ABSTAIN | field, dup | -3/20 | – |
| S3 | uncertainty_only_2 | world | COMMIT | dup, cal | 17/20 | True |
| S3 | task_value_greedy | world | ABSTAIN | – | 0 | – |
| S3 | calibration_aware_2 | world | COMMIT | dup, cal | 17/20 | True |
| S3 | exact_dp | world | COMMIT | dup, cal | 17/20 | True |
| S4 | no_acquisition | world | ABSTAIN | – | 0 | – |
| S4 | fixed_order_3 | world | ABSTAIN | r1, r2, r3 | -3/10 | – |
| S4 | uncertainty_only_3 | world | ABSTAIN | r1, r2, r3 | -3/10 | – |
| S4 | task_value_greedy | world | ABSTAIN | – | 0 | – |
| S4 | calibration_aware_3 | world | ABSTAIN | r1, r2, r3 | -3/10 | – |
| S4 | exact_dp | world | ABSTAIN | – | 0 | – |
| S5 | no_acquisition | risky_fails | ABSTAIN | – | 0 | – |
| S5 | no_acquisition | risky_succeeds | ABSTAIN | – | 0 | – |
| S5 | fixed_order_2 | risky_fails | COMMIT | safe | 3/4 | True |
| S5 | fixed_order_2 | risky_succeeds | COMMIT | risky, safe | 3/4 | True |
| S5 | uncertainty_only_2 | risky_fails | COMMIT | safe | 3/4 | True |
| S5 | uncertainty_only_2 | risky_succeeds | COMMIT | risky, safe | 3/4 | True |
| S5 | task_value_greedy | risky_fails | COMMIT | safe | 4/5 | True |
| S5 | task_value_greedy | risky_succeeds | COMMIT | safe | 4/5 | True |
| S5 | calibration_aware_2 | risky_fails | COMMIT | safe | 3/4 | True |
| S5 | calibration_aware_2 | risky_succeeds | COMMIT | risky | 19/20 | True |
| S5 | exact_dp | risky_fails | COMMIT | safe | 3/4 | True |
| S5 | exact_dp | risky_succeeds | COMMIT | risky | 19/20 | True |

### What these results do and do not show

* The exact recursion is optimal **by construction** under the declared model; the table shows
  the size of each baseline's gap on these fixtures, not a general ranking.
* Negative and mixed results are kept: the uncertainty-only rule happens to reach the optimum in
  S3; the calibration-aware rule is optimal in S1, S2, S3 and S5 but cost-blind in S4 (−3/10); in
  S5 the optimal policy realizes 3/4 in the world where the risky read fails, below the greedy
  rule's 4/5, while its expected value is higher (17/20 versus 4/5).
* S2 also shows the limit of every guarantee here: with the bias omitted from the model (declared
  independence of the field reads) BunnyNet admits, and the claim is false in the world.
  Misspecification is outside the guarantees.
* Data-dependent stopping (BN-C15 interplay): with Chebyshev multipliers the union-schedule radius
  grows with the look index and the sign is never decided on the fixture; with declared Gaussian
  noise the union-schedule radius shrinks and the sign is decided after several looks, with the
  claim labelled as floating-point verified.
* The recursion enumerates subsets of candidates; its cost grows exponentially with their number
  and is bounded only by the declared node budget.

## 4. Claim boundaries

* Fixtures are synthetic and nonprospective. Nothing here is an empirical evaluation.
* Values are exact under the declared rewards, costs and success probabilities. If those are not
  calibrated, the values are model-relative.
* "Design-determined" relies on the declared linear model with known covariances; it is a property
  of that model, checked on these fixtures, not a property of arbitrary evidence.
* RALPH trains nothing and contains no learned controller. The deterministic controller is the
  reference any later learned controller would have to be compared against.
