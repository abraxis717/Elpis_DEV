# BunnyNet: the Recurrent Sufficient Inference State in RALPH

> Preserve identifiable information. Bound residual uncertainty. Declare lost revisability.

BunnyNet implements the Recurrent Sufficient Inference State (RSIS) research formulation
within RALPH. The subsystem name recognizes Hope (@Hopegonedark on X) and her contribution
to the collaborative research discussions that motivated this work. The implementation and
mathematical claims are separately documented and qualified below. Attribution does not
assign or extinguish contributor rights. The techniques used here (generalized least
squares, sufficient statistics, the Fredholm alternative, Schur complements,
Cauchy–Schwarz and Chebyshev bounds, union-bound α-spending, S-lemma style certificates,
square-root information filtering) are established mathematics. None is claimed as the
invention of any individual contributor.

Status: research code (RESEARCH_ONLY, NO_RUNTIME_AUTHORITY). It is not packaged and not
imported by `src/`. It adds no neural parameters. **No formal (Lean or other) machine
proof exists.** "Exact" below means an identity or inequality that the code checks in
exact rational arithmetic on the instances it is given. "Certified" means a typed
disposition backed by an explicit, independently checkable witness.

## 1. Model

Observation blocks z_t = D_t ξ + ε_t (+ η_t) in a shared dictionary ξ ∈ ℝ^d, with ε_t
zero-mean and of known, exactly positive-definite covariance Σ_t. A model is ξ = L θ, so
X_t = D_t L. The target is τ = aᵀθ. An unbiased linear estimator τ̂ = wᵀz satisfies Xᵀw = a
and has variance V(w) = wᵀΣw. Inputs are `int`, `Fraction` or decimal strings. Floats and
bools are refused. Shapes, exact symmetry and positive definiteness (an LDLᵀ pivot test)
are validated. **No regularization is ever added**; a singular covariance is an
`INVALID_SPECIFICATION`.

## 2. What is implemented and how each claim is qualified

| Claim | Where | Qualification |
|---|---|---|
| a ∈ range(Xᵀ) ⇒ unbiased w with Xᵀw = a; otherwise a witness v with Xv = 0, aᵀv ≠ 0 | `identifiability.linear_identifiability` | Exact (both witnesses re-verified) |
| Nuisance model z = μ1 + Hβ + ε: Q_raw = 1ᵀΣ⁻¹1, Q_id (Schur complement), κ_id = Q_id/Q_raw, the BLUE for μ, or a witness | `identifiability.nuisance_identifiability` | Exact; no irrational whitening, no pseudoinverse |
| BLUE certificate Xᵀw* = a, Σw* = Xλ; V(w) − V(w*) = (w − w*)ᵀΣ(w − w*) | `estimators.blue`, `verify_blue_certificate`, `excess_variance_identity` | Exact; cross-checked against an independent KKT row reduction |
| Q_eff = 1/V belongs to one estimator; it is intrinsic only for the certified BLUE; zero target gives V = 0 and an undefined (not infinite) precision | `estimators.BlueResult`, `governor.PRECISION_SCOPE` | Exact |
| Sufficient state W = Σ DᵀΣ⁻¹D, c = Σ DᵀΣ⁻¹z, q = Σ zᵀΣ⁻¹z; G = LᵀWL, h = Lᵀc; J(θ) reproduced | `sufficient_state` | Exact; equals the full-history batch |
| Additive updates only for independent blocks. Declared correlation is handled by exact joint re-whitening (raw values of the group retained) or by a supplied innovation-transformed block. Otherwise `UNSUPPORTED_CORRELATION` | `sufficient_state.add_block`, `innovation_block` | Exact; the naive additive update is shown to be wrong |
| B_prov(w) = c_max‖G_bᵀw‖₁ (G_b is the bias-direction matrix, never the Gram matrix), attained by c* = c_max sign(G_bᵀw) | `provenance.provenance_bias_bound`, `worst_case_perturbation` | Exact and tight |
| Partition bias terms. DIRECTIONS: Σ_r c_r\|s_rᵀβ\|. RHO: ρ_j·sqrt(Σ_t y_tᵀΣ_t y_t). Inside correlated groups y = Σ_g⁻¹X_gβ | `provenance.partition_bias_terms` | Exact rational, with one square-root term per partition |
| Merge: W_ij = W_i + W_j, c_ij = c_i + c_j, ρ_ij² = ρ_i² + ρ_j². Nominal inference preserved; the RHO resolution loss is certified; revocation loss is reported at proposal time | `provenance.merge_partitions`, `merge_resolution_certificate`, `governor` | Exact |
| Revocation: drop a sole-source partition, or replay retained raw evidence (correlated partners use their marginal covariance); otherwise `UNSUPPORTED_UNCERTIFIED` | `provenance.replay_without_source`, `governor` | Exact |
| U = B_prov + B_quant + Σ RHO terms + k√V; with rational terms only, admitted ⇔ D ≥ 0 ∧ k²V ≤ D², where D = U_max − B_prov − B_quant | `uncertainty.admit_radius` | Exact. One square-root term: exact two-root test. Several: certified intervals, or `SEARCH_UNRESOLVED` |
| Chebyshev k² = 1/α (zero mean, known covariance); Gaussian k only with declared `GAUSSIAN_NOISE` | `uncertainty.coverage_multiplier` | Chebyshev exact. **Gaussian: floating-point quantile check with margin, labelled as such** |
| Fixed-time coverage refused at look > 1 or after an adaptive stop. Union schedule α_t = 6α/(π_up² t²) with π_up² = 987/100 > π² | `uncertainty` | Partial sums < α exact. Claim scope: union bound **conditional on per-look validity**, not an unconditional anytime-valid guarantee |
| Shared representation s = Pz with **one** P for all tasks; unbiasedness, variance and bias are checked jointly for the same w_k; rank(PᵀU) ≤ rank(P) ≤ m | `representation.verify_shared_representation` | Exact. A verified witness is an upper bound on m*. A failed witness is **not** a lower bound |
| Joint feasibility on a one-parameter family: exact L1 sublevel interval and the minimum of a quadratic on it | `representation.line_joint_feasibility` | Exact (settles the BN-C07 counterexample) |
| Rank-one exclusion by an S-lemma multiplier: Σλ_kF_k ≻ 0 | `representation.rank_one_lower_bound`, `verify_rank_one_exclusion` | Exact check of a found multiplier. A failed search is `SEARCH_UNRESOLVED`. No SDP solver |
| Historical query recoverable ⇔ a ∈ rowspace(P); otherwise a nullspace collision defeats every reconstruction function | `revision.historical_query`, `statistics_collision` | Exact |
| Discarded energy (aᵀz − aᵀP_Rz)² ≤ (r_zᵀr_z)(r_aᵀr_a) (Euclidean); the sup-norm product is not a bound (control P_R = 0, a = z = (1,1)) | `revision.discarded_energy_*` | Exact |
| B_quant = ½Σ\|u_i\|Δ_i; coefficient term ½Σδ_i\|ŝ_i\|; basis term with a declared z_max; overflow refused | `revision.quantize`, `*_bound` | Exact and attained (adversarial signs) |
| Revision dispositions: exact, approximate bounded, replay required, forward-only, unidentifiable, unsupported | `revision.assess_revision`, `governor.ExtendDictionary` | Typed; forward-only extension needs `FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY` |
| Transactions: propose (pure) → commit re-runs the governors on the live state and installs only the re-derived state | `governor.BunnyNet` | Tested against forged, edited, foreign, stale and mismatched certificates |
| Float64 square-root state RᵀR = [[W, c], [cᵀ, q]], updated by QR of [R; Σ^{-1/2}[D z]]; estimation from the SVD of R₁₁L, so the condition number enters once, not squared | `numerical.SquareRootState` | **Floating point, tolerance verdicts only** (`IDENTIFIABLE_WITHIN_TOLERANCE`, `NONIDENTIFIABLE_WITHIN_TOLERANCE`, `ILL_CONDITIONED_UNRESOLVED`); checked against the exact reference (BN-C14N). Declared correlation refused unless innovation-transformed; no downdating |

## 3. Governance

* **Structural governor**: dimensions, unique ids, one partition per source, correlation
  inside one partition only, assumption tokens (`INDEPENDENT_BLOCKS`, `BOUNDED_SYSTEMATIC_PERTURBATION`,
  `NO_SYSTEMATIC_PERTURBATION`, `FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY`) and resource bounds.
* **Epistemic governor**: reports identifiability (with a witness), the estimate, V, Q_eff and its
  scope, every bias term by partition, B_quant, coverage and its claim string, the radius
  interval and the exact admission decision. These are separate fields; no single confidence
  number is formed. A partition without declared perturbation bounds blocks admission only if the
  estimator uses it (βᵀW_jβ ≠ 0 ⇒ `UNCERTIFIED_EVIDENCE`).
* **Certificates** bind kind, prior state, proposed state, subject (transition or query, hence model,
  target and representation), estimator witness, provenance terms, assumptions, resource policy,
  verifier version and obligations. They are sealed by an HMAC under a key held by one
  `TrustedVerifier`. **The seal establishes issuance, not correctness, and a digest establishes
  identity, not correctness.** There is no caller-settable "verified" flag. Commit re-derives the
  certificate on the live state and compares it field by field.
* **Failures** return a typed disposition and the failed obligation, are written to the audit log
  and leave the state digest unchanged. A stale proposal can be re-proposed.
* **Resources**: dimension, observations, partitions, models, retained blocks, representation bytes
  (the actual canonical serialization), rational bit size, transient bits, operations, square-root
  refinements. Exhaustion is `RESOURCE_EXHAUSTED`, never infeasibility.

## 4. Qualification matrix (exact reference R9B, numerical backend R9C, controller R9D, Tower coupling R9E and R9F)

Run from `research/ralph`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests/bunnynet -p 'test_*.py'
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests/controller -p 'test_*.py'
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests/integration -p 'test_*.py'
```

The integration suite starts the Tower parity probe in fresh processes with an explicit
`PYTHONPATH` that adds `../pytorch/src`; without torch those tests are skipped.

| ID | Suite | Content |
|---|---|---|
| BN-C01 | `test_bn_c01_model_validation.py` | Types, shapes, symmetry, PD without regularization, zero target, tokens |
| BN-C02 | `test_bn_c02_blue.py` | BLUE = independent KKT; certificate obligations; excess-variance identity |
| BN-C03 | `test_bn_c03_c04_nuisance.py` | A common bias stays nonidentifiable for every n and Σ (Q_id = 0) |
| BN-C04 | `test_bn_c03_c04_nuisance.py` | A known-truth anchor restores identifiability, V = 1/n + σ_c² |
| BN-C05 | `test_bn_c05_compression.py` | Compressed variance ≥ BLUE (equality ⇔ BLUE ∈ rowspace P); covariance PΣPᵀ matters |
| BN-C06 | `test_bn_c06_c07_c08_representation.py` | One row per task alone; the shared representation needs rank two |
| BN-C07 | same | V and B separately satisfiable, jointly infeasible (bias interval [−5/4, −3/4], min V there 25/16 > 5/4) |
| BN-C08 | same | Unbiased 1; both BLUEs 2; all scores 3; rank-one worst-case excess exactly 1; with V ≤ 5/4, m* = 2 |
| BN-C09 | `test_bn_c09_revision.py` | Row-space criterion, collisions, Euclidean discarded energy, dispositions, forward-only |
| BN-C10 | `test_bn_c10_partitions.py` | Merge, resolution and revocation loss, replay, correlated-group bias terms |
| BN-C11 | `test_bn_c11_quantization.py` | Quantization bounds attained; overflow refused; L1 versus L2/L∞ |
| BN-C12 | `test_bn_c12_transactions.py` | Forged, foreign, stale and mismatched certificates; atomic failure; answer commitment |
| BN-C13 | `test_bn_c13_resources.py` | Every bound gives `RESOURCE_EXHAUSTED` with the state unchanged |
| BN-C14 | `test_bn_c14_streaming.py` | Streaming equals batch; re-whitening; innovation transform; refused correlation |
| BN-C14N | `test_bn_c14_numerical.py` | Float64 backend against the exact reference: (W, c, q), estimate and V within stated tolerances; order and merge invariance; rank transitions; error ∝ κ, not κ²; a rank-boundary case where float64 disagrees with the exact certificate; constant memory; refused correlation |
| BN-C15 | `test_bn_c15_sequential_uncertainty.py` | Sign condition, two-root test, coverage scopes, union schedule (Chebyshev radius grows: negative result) |
| BN-C16 | `tests/controller/test_bn_c16_acquisition.py` | Acquisition over BunnyNet with an explicit outcome model: informative ≠ relevant, calibration beats a correlated read, complementarity, abstention beats an unsupported commitment; exact optimality gaps of the baselines; COMMIT only through BunnyNet; data-dependent stopping needs the union schedule (BN-C15 interplay). Details: [`docs/CONTROLLER.md`](docs/CONTROLLER.md) |
| R9D operator | `tests/controller/test_decision_operator.py`, `test_phase_differential.py` | The shared Bellman operator; bit-for-bit agreement with the frozen AE, AG and AJ planners |
| BN-C17 | `tests/integration/test_bn_c17_c19_tower_parity.py` | Tower disabled-path parity: RALPH absent from the path, imported but idle, shadow, sparse shadow. One combined digest over parameters, names, `state_dict`, every cycle's logits, trace, ERSA state, clock and counters, typed commitments (including `VERIFIED_COMMIT`), a joint training step's gradients, the checkpoint bytes and the model revision; equal in all modes; two deliberate contract violations are detected |
| BN-C18 | `tests/integration/test_bn_c18_neural_scores.py` | Neural scores and pseudo-calibrations (flags, status strings, digests, provenance objects) refused; a declared calibration needs a bias bound and a justification and yields only `CALIBRATED_BY_DECLARATION`; the declared bias enters the radius exactly; an overconfident declaration admits a false claim (miscalibration is not detected) and the neural source stays revocable |
| BN-C19 | `tests/integration/test_bn_c17_c19_tower_parity.py` | External clock invariance: 1, 3 and 8 reasoning hops give identical token clocks; RALPH planning and admission between cycles move the clock 0 times; observation is checked before and after |
| BN-C20 | `tests/integration/test_bn_c20_cost_scaling.py`, `qualification/r9e_cost_scaling.py` | Measured state bytes, partition growth, arithmetic operations, transient memory, planner nodes up to the node bound and observer overhead; deterministic size and cost properties are pinned, timings are reported only. Details: [`docs/INTEGRATION.md`](docs/INTEGRATION.md) |
| R9E boundaries | `tests/integration/test_integration_boundaries.py` | The Tower never imports RALPH; RALPH never imports torch or the Tower; the shadow contract calls no Session method; the R9F coupling calls `Session.select` only, in one place; no `sys.path` changes |
| R9F mechanisms | `tests/integration/test_r9f_active.py` | Retriever contract (complete archived pages only, clock checked, budget, nothing but `select` touched); declared record grammar and source declarations; every policy on alias, duplicate, conflicting-copy, undeclared-source, contradiction and budget cases; the exact Bonferroni test boundary and adjudication; value-blind retrieval; R9D action records; negative case: the union schedule costs feasible answers |
| R9F suite | `tests/integration/test_r9f_bench.py` | Seeded suite determinism; pages equal the generated records; the generator honours declarations except the faulty source; oracle and scoring; every policy's contract on 40 tasks |
| R9F on the Tower | `tests/integration/test_r9f_tower_matrix.py`, `qualification/r9f_active_matrix.py` | The fixture reproduces Tower retrieval for all 232 suite queries; a real Session used by RALPH equals its untouched twin in every owned section, `revision_checks` differs by 2 per select, and the same continuation is identical; outcomes against an oracle on 150 tasks at two tolerances, including the negative results. Details: [`docs/ACTIVE.md`](docs/ACTIVE.md) |
| R9F replication | `tests/integration/test_r9f_replication.py`, `qualification/r9f_replication.py` | The unchanged matrix on 20 further seeds fixed in advance: every seed passes the grammar, footprint and continuation checks; the aggregate equals an independent recomputation from the per-seed outputs (tested on two seeds); where it disagrees with seed 9, `docs/ACTIVE.md` reports both |

### Numerical backend measurements (R9C)

Reproduce with `PYTHONPATH=src python -B qualification/r9c_numerical_calibration.py`. Family A:
six unit-variance rows (1, 1 + iε), z_i = 2 + iε, target (0, 1); the exact BLUE is the reference.
κ is the condition number of the square-root factor R₁₁L (that of G is κ²). Single run, float64,
one thread.

| ε | κ(R₁₁L) | square-root abs. error | square-root rel. V error | normal-equations abs. error | normal-equations rel. V error |
|---|---|---|---|---|---|
| 1e-4 | 1.17e+04 | 1.7e-12 | 2.2e-12 | 1.8e-09 | 5.7e-10 |
| 1e-5 | 1.17e+05 | 1.1e-11 | 1.7e-11 | 3.7e-07 | 7.2e-07 |
| 1e-6 | 1.17e+06 | 1.2e-10 | 1.2e-10 | 6.9e-05 | 6.1e-05 |
| 1e-7 | 1.17e+07 | 3.6e-10 | 1.2e-09 | 1.7e-05 | 4.9e-03 |
| 1e-8 | 1.17e+08 | 1.7e-08 | 7.6e-09 | 4.2e-01 | 1.5e-02 |
| 1e-9 | 1.17e+09 | 5.1e-08 | 5.5e-08 | 4.1e-02 | 1.0e+00 |

The square-root errors stay below κ·ε_mach (ε_mach ≈ 2.2e-16) in every row. The normal-equations
errors are 10³ to 10⁷ times larger and are on the κ²·ε_mach scale only as an upper envelope
(κ²·ε_mach ≈ 3 at ε = 1e-8, where the error is 0.42); at ε = 1e-9 the variance error is 100%. All six cases stay `IDENTIFIABLE_WITHIN_TOLERANCE` at the default
tolerances, which is correct here (the exact disposition is identifiable). BN-C14N also contains a
case (ε = 1e-14) where float64 cannot resolve a rank the exact reference certifies; the backend then
reports `NONIDENTIFIABLE_WITHIN_TOLERANCE` or `ILL_CONDITIONED_UNRESOLVED`, and only the exact
reference may decide.

Family B (memory): 300 random independent scalar blocks in d = 2. The square-root state is 72 bytes
after 10, 100, 300 blocks; the largest numerator or denominator in the exact W grows 19 → 37 → 39 bits.
Growth is slow here because the denominators come from a small fixed set; it is not a general rate.
At d = 2 the exact updates were not much slower than the float updates (wall clock 0.029 s versus 0.017 s for 300 blocks), so no speed
advantage is claimed. The float backend's purpose is bounded memory and a stable factorization.

### Relation to the PyTorch Tower (R9E)

The Tower owns representation, retrieval, recurrence and token context; BunnyNet owns the inference
state; RALPH decides. In R9E they meet only in shadow mode: after a Session cycle returns, a
RALPH-side, duck-typed contract copies the trace, the clock and a binding to the model revision into
plain Python. No file under `research/pytorch` changed (its source manifest is publication-pinned),
the Tower does not import RALPH, and RALPH does not import torch. Neural scores reach BunnyNet only
through an adapter that refuses them without a declared calibration. Measured: identical Tower digests
with RALPH absent, idle or observing; identical token clocks for 1, 3 and 8 reasoning hops; observation
costs 0.7 % to 2.3 % of a decode cycle on the test geometry. See [`docs/INTEGRATION.md`](docs/INTEGRATION.md).

### Bounded active coupling (R9F)

R9F permits one controller action against the Tower, `Session.select`, through a RALPH-side
retriever that checks the clock on every call and reads only complete archived pages of a declared
typed grammar. It was measured on a seeded 150-task synthetic suite (seed 9) over a real
random-weight Session, then replicated on 20 further seeds fixed in advance. The replication
results:

* RALPH's deduplicated, declared-only evidence gave the most supported correct commits in every
  seed, for example 2,150 against at most 1,439 at u_max = 3. It used 24 % fewer selects than
  alias-following pooling.
* Checking source consistency cut false claims on faulty tasks by about two thirds in every seed
  (582 to 200 at u_max = 3). Seed 9's 21 to 3 was a favourable draw.
* When every declaration held, the RALPH variants made 1, 1 and 0 false claims in 2,236 tasks
  per tolerance. The one case is a chance miss within the per-task bound. An empirical heuristic
  made 386 and 663.

The negative results are reported in full:

* Resolving a contradiction by revocation costs coverage under the union schedule. At u_max = 3
  every revocation still ended in abstention, and resolution lost to plain abstention in every
  seed. It won in every seed at u_max = 6.
* Faults of 3 to 11 were never or rarely detected. Even with checking, 26 % and 28 % of faulty
  tasks still ended in a false claim.
* Abstentions on feasible tasks rise.
* RALPH spends 1.5 to 3.1 times the pooling policies' BunnyNet evaluations.
* On raw correct commits, ignoring whether the certificate is supported, pooling usually led.

The Session used by RALPH stayed equal to an untouched twin except for `revision_checks`, which
differed by exactly 2 per select. See [`docs/ACTIVE.md`](docs/ACTIVE.md).

## 5. Claim boundaries

* The exact results hold on the instances that are checked. They are not machine-checked proofs.
* The linear-Gaussian, known-covariance model is an assumption declared by the caller. BunnyNet does
  not test model adequacy; misspecification is outside every guarantee here.
* The Gaussian quantile check is floating point, and so are all numerical-backend results.
* Coverage under the union schedule is conditional on per-look validity. With Chebyshev multipliers
  the radius grows with the number of looks (BN-C15): a valid but weak guarantee.
* The rank-one exclusion search covers a bounded multiplier grid. Failing to find a multiplier is
  `SEARCH_UNRESOLVED`, never a feasibility result.
* BunnyNet certificates are statistical admissions under declared assumptions. They are not
  Tower proof-kernel certificates, and no mapping between the two exists.
* Neural scores are not statistical evidence. They enter only through an explicit adapter that
  refuses them unless a declared calibration exists. `CALIBRATED_BY_DECLARATION` means declared, not
  validated: a miscalibrated declaration yields admitted claims that can be false (BN-C18), and a
  caller who builds evidence blocks directly bypasses the adapter.
* Tower parity is exact digest equality on one small random-weight geometry, CPU, synthetic fixtures.
  It is evidence of non-interference on those paths, not a proof for every geometry or device.
* The canonical BunnyNet state keeps one provenance entry per block for revocation and audit, so it
  grows with the number of blocks even though the statistical core does not (BN-C20).
* R9F outcomes come from one synthetic generator (seed 9 and 20 replication seeds). In it honest
  declarations are correct and conservative, and at most one source violates its declaration, by
  construction. Source declarations and the adjudication assumption are inputs that nothing here
  tests. Undetected violations produce false claims.

## 6. R9 phase record

Each phase was committed as a reviewable milestone with a separate receipt in
[`docs/receipts/`](docs/receipts/), in the Section 19 format. Full repository CI was never waited
for. `research/pytorch`, the publication pins (498/498) and the frozen RALPH pins are unchanged
throughout.

| phase | what it established | disposition | implementation | receipt |
|---|---|---|---|---|
| R9A, R9B | Mechanism ledger of the repository's Tower and RALPH sources; BunnyNet exact-rational reference (BN-C01 to BN-C15, 121 tests) | `PASS_BOUNDED_EXACT_REFERENCE` | `f50e9ac` | `38066b3`, `receipt_r9a_r9b.json` |
| R9C | float64 square-root information backend, differential against the exact reference (BN-C14N, 10 tests) | `PASS_BOUNDED_NUMERICAL_TOLERANCE` | `7cbbc0f` | `6830659`, `receipt_r9c.json` |
| R9D | RALPH decision interface and deterministic reference controller (BN-C16 and phase differential, 29 tests) | `PASS_BOUNDED_DETERMINISTIC_CONTROLLER` | `2731c9c` | `3e101aa`, `receipt_r9d.json` |
| R9E | Tower shadow coupling: disabled-path parity, neural-score refusal, clock invariance, cost and scaling (BN-C17 to BN-C20, 29 tests) | `PASS_BOUNDED_SHADOW_COUPLING` | `c0f85be` | `adce934`, `receipt_r9e.json` |
| R9F | Bounded opt-in active coupling through `Session.select` on a synthetic task, six policies, 20-seed replication (36 tests) | `PASS_BOUNDED_ACTIVE_COUPLING_MIXED_RESULTS` | `2b2083b`, `7bcc223` | `5ead063`, `receipt_r9f.json` |

What the series did not do:

* It trained no model and wrote no weights or checkpoints. R9E's parity probe takes one
  in-memory SGD step and hashes an in-memory `state_dict`, only to compare modes. The series
  added no neural parameters and did not change the Tower.
* It did not let the controller influence neural refinement (Section 13, stage 3). No
  independent qualification for that exists.
* It did not map BunnyNet certificates onto Tower proof-kernel certificates.
* It did not validate source declarations. Every certificate is conditional on them.
* It produced no formal (Lean or other) machine proof.

The R9F results do not justify large-scale training or architectural expansion. The candidate
next research steps are recorded in `receipt_r9f.json` and none has been started:

* a finite-family coverage allocation, to reduce the union cost of resolution;
* fault models with more than one violating source;
* declaration validation.

## 7. R10 phase record

R10 (branch `research/ralph-bunnynet-r10`, base `14a402d`) moves from acquiring enough declared
evidence to discriminating between competing explanations. Its design, results and claim
boundaries are in [`docs/R10.md`](docs/R10.md); each milestone has a receipt in
[`docs/receipts/`](docs/receipts/). `research/pytorch` is not modified in R10.

| phase | what it established | disposition | implementation | receipt |
|---|---|---|---|---|
| R10A | Matched baselines and fair metrics; the actual R9D controller runs on the Tower retriever through a host-independent interface (20 seeds, 3,000 tasks per tolerance) | `PASS_BOUNDED_FAIR_BENCHMARK_CONTROLLER_PARITY` | `89aa352` | `receipt_r10a.json` |
| R10B | Finite-family coverage contracts with exact budgets, value-blind geometry-aware allocation and replay; resolution useful at u_max 3, no gain in correct commitments over checking there (20 seeds) | `PASS_BOUNDED_FINITE_FAMILY_MIXED_RESULTS` | `031f95d` | `receipt_r10b.json` |
| R10C | Hull over a declared model family with a separate elimination budget (miscoverage <= alpha + delta); no false claim when the family held a valid hypothesis; out-of-scope families (colluding, common-mode) carry every robust false claim; the common-mode family returns UNIDENTIFIABLE without an independent anchor (13 worlds, 20 seeds) | `PASS_BOUNDED_MODEL_FAMILY_ROBUSTNESS_SCOPE_CONDITIONAL` | `091dcf8` | `receipt_r10c.json` |
| R10D | Discriminative acquisition by task value J under a declared family of explanations, with an explicit outcome model, the R9D exact planner and a declaration ledger; ten correlated readings have zero value where one independent calibration reading has positive value; the exact planner beats every matched baseline at u_max 6 and loses to doing nothing at u_max 3 (the design loss is optimistic); false independence is calibrated as correct (8 worlds, 20 seeds) | `PASS_BOUNDED_DISCRIMINATIVE_ACQUISITION_MIXED_RESULTS` | `f31337e` | `receipt_r10d.json` |
| R10E | Measured first, then persistent per-task state, leave-one-out by downdate, an exactly keyed verification cache and a scalar specialization with general BunnyNet as oracle: zero mismatches over 6,000 monitored arrivals and 320 planner episodes; at n = 32 the streaming monitor is 11.8x (m = 1) and 36.9x (m = 4) faster; the cache helps only repeated verification, the persistent planner saves 3% of time, memory grows with the evidence, and a compaction record costs more than it saves at four blocks per source (20 seeds) | `PASS_BOUNDED_INCREMENTAL_INFERENCE_MIXED_RESULTS` | `e34637a` | `receipt_r10e.json` |
| R10F | Independent qualification on 15 preregistered evidence worlds in three new generator families (11 held out) and 4 Tower worlds, with matched error budgets and measured latency and memory; within scope the robust family stayed under its bound in every world (worst cell 1/217); it beats the R9F check in 10 of 11 held-out worlds at u_max 6 at about the check's cost, but cannot be told apart from geometry-aware resolution across worlds (it wins with independent violators and loses with shared directions); out-of-scope tasks carry all but one of each family's false claims at u_max 6; the controller matches the design threshold on every Tower task while its planning grows steeply with the budget; one stress world was too weak (G1 fails) (20 seeds) | `PASS_BOUNDED_INDEPENDENT_QUALIFICATION_MIXED_RESULTS` | `67ace74` | `receipt_r10f.json` |

R10 is mechanically admissible: the R10 conclusion in [`docs/R10.md`](docs/R10.md#r10-conclusion) checks each admission condition. Its scientific advance is bounded. Scope-conditional model-family robustness improves on the R9 baseline across materially different synthetic worlds at matched cost. Deliberative control changed no measured decision, and nothing was tested on real evidence. R11 is not started automatically.

## 8. R11 phase record

R11 is developed on the branch `research/ralph-bunnynet-r11` from base `b6bb925`. It addresses
epistemic authority, outcome-conditioned deliberation and the foundations of a latent controller. Its
design, results and claim boundaries are in [`docs/R11.md`](docs/R11.md), and each milestone has a
receipt in [`docs/receipts/`](docs/receipts/). R11 does not modify `research/pytorch`, adds no neural
parameter and trains nothing.

| phase | what it established | disposition | implementation | receipt |
|---|---|---|---|---|
| R11A | DIRECT, VERIFY, DELIBERATE and UNRESOLVED execution modes from declared task structure. DIRECT is certified by a stopping-rule theorem or an exact special case, never by a heuristic. At select cost 1/20 every Tower task avoided the planner, with traces identical on 36,000 of 36,000 task pairs, and the regret bound held on 2,000 synthetic instances. Planning keeps positive declared value at costs 3/5 and 4/5, where the dispatcher routes to it. Latency fell 17-fold at budget 8 but by only 20–35% at budgets 2–3, and the direct path's median memory peak exceeded the warm controller's there, so the preregistered latency (E2) and memory (E3) hypotheses failed (20 seeds) | `PASS_BOUNDED_DIRECT_DISPATCH_MIXED_RESULTS` | `682979e` | `receipt_r11a.json` |
| R11B | An authority ledger that extends the R10D declaration ledger. It has eight statuses from CALLER_DECLARED to UNKNOWN and a dependency graph in which copies of one reference count as one authority unit. Admission asks three questions (validity, support, sufficiency) and can only refuse what BunnyNet admits. In held-out control worlds, REFERENCE_SUPPORTED was true more often than R10D's EXTERNALLY_CALIBRATED on authority-bearing subjects (0.58 against 0.24), and false claims fell against R10D gating in four of five worlds (−0.43 per task pooled). REFERENCE_SUPPORTED was still false in 42% of those rows. An undeclared copy seen in a single reading became authority (0.24 false claims per task in duplicated_trusted at both gate levels). False provenance declarations are out of scope, and there R11B was worse than no gate. The strict gate kept about a third of the honest answers (20 seeds) | `PASS_BOUNDED_AUTHORITY_LEDGER_MIXED_RESULTS` | `01ae8af` | `receipt_r11b.json` |
| R11C | Covariance algebra for correlated evidence: equicorrelated, bounded and low-rank D + UUᵀ. The Woodbury solve is exact against the general exact solve, and a binary64 path is within 10⁻⁸ of it or refused. Multidimensional fixtures at d = 2, 4 and 8. A preregistered stressor makes the coverage failure observable (naive miscoverage 0.569 against α = 0.10), which repairs the adequacy failure of R10F's G1 without making any procedure robust. Correct declarations held (0.099), and misdeclared ones failed with the understatement (0.20 to 0.57). The bound held within itself (0.025) and failed beyond it (0.19). Shared bias defeated every approach that answers from the correlated readings, while independent calibration kept nominal coverage in every cell, at an anchor cost. CM6 failed: one fixture's representation obligation was not evaluated (repaired and checked post hoc on a fresh bank). CE7 failed: misses ran 0.003 below the analytic prediction (20 seeds) | `BOUNDED_CORRELATION_STRESS_MIXED_RESULTS_CM6_CE7_FAILED` | `263428f` | `receipt_r11c.json` |
| R11D | Outcome-conditioned deliberation over an explicit eight-component reasoning state with one checked transition. Leaves are scored by BunnyNet's actual robust admission, with exact Bayes, rectangular robust and Pareto recursions and an adaptivity allocation over (design, family) pairs; eleven policies on six synthetic families and eight worlds. All ten preregistered hypotheses held (20 seeds). Planning beat the strongest heuristic net of compute in A, D and F (+3.67, +0.53, +1.49), almost entirely through value-blind contingent planning. Conditioning on reading values paid net of compute only in C (+0.37 [0.03, 0.71] over the value-blind exact plan), where a one-step lookahead captured nearly all of it at about 6% of the compute. R10D's optimistic design loss was reproduced (−5.46 per task) and removed. Under misspecification the planners also committed wrongly | `PASS_BOUNDED_OUTCOME_CONDITIONED_DELIBERATION_NARROW_INCREMENTAL_UTILITY` | `b809975` | `receipt_r11d.json` |
| R11E | A reference-backed track: computational quantities (integrals of integer polynomials and exponentials) whose EXACT or CERTIFIED references share no code with the procedures under test, the decision procedures or BunnyNet, cross-checked by separate methods; genuine Monte Carlo procedures with ANALYTIC declarations; four injected faults (semi-real); a reference protocol with identities, the §7.4 record, refusals and three-way labels; an ingestion contract for measured data. All eight preregistered hypotheses held (20 seeds, 18,000 tasks). Valid declarations kept Chebyshev coverage with slack; the Gaussian declaration missed at about the nominal rate; every fault defeated naive Chebyshev (0.28 to 0.89 misses per task); the robust hull held inside its at-most-one scope and failed outside it (mirrored copies: 0.240); the evidence checks closed the stale and mirrored gaps by identity, and in plugin_small protected only by abstaining. Real evidence: HOLD | `PASS_BOUNDED_COMPUTATIONAL_REFERENCE_QUALIFICATION_REAL_EVIDENCE_HOLD` | `b52b1eb` | `receipt_r11e.json` |
| R11F | A trainless, hand-designed foundation for a latent controller. It has the §8.1 function map and the §8.2 cycle: a four-field truth-free observation, checked transitions, action masks, budgets, BunnyNet-only termination under R11D's adaptivity rule, ignored controller claims and deterministic replay. Eight candidate encodings were measured exactly against the K = 1 Bayes reference over every reachable state: decision collisions, the information loss of a controller with memory, and constructed pairs for every §8.3 aspect. It adds a reference-trace schema with a class-optimality certificate, and the R12 objective and a Tower interface, both proposals. Eight of nine preregistered hypotheses held (20 seeds, 120 tasks). No compact encoding suffices without memory. With memory the per-source statistics lost nothing, but the fixed-width FIXED_FEATURES vector lost value on one task, so LF5 failed: in A2217 the pooled estimate cannot tell which of two equal-variance suspects read higher. Estimate-based encodings and R11D's own contract summary lose decision-relevant information. The exact K = 1 policy, the natural imitation target, is an invalid allocation on most tasks, and oc_exact is certified class-optimal on 89 of 120. All 7,200 loop episodes replayed, the 2,400 oc_exact episodes matched R11D's runner, and all 1,920 injected violations were refused | `BOUNDED_TRAINLESS_LATENT_FOUNDATIONS_LF5_FAILED` | `732e442` | `receipt_r11f.json` |

R11 is mechanically admissible: the R11 conclusion in [`docs/R11.md`](docs/R11.md#r11-conclusion) checks each admission condition and reports scientific admission separately for each area. The scientific advance is bounded and synthetic. Direct dispatch, the authority ledger, reference-backed evidence and exact deliberation each help within declared scopes. Correlation robustness needs declarations, bounds or independent calibration that the data cannot supply. Deliberative utility is narrow and mostly value-blind. A learned state would need per-source information and memory. Real evidence is HOLD, and the absence of positive deliberative utility for a learned controller remains a blocker for learned controller training. R12 is not started, nothing is trained, and R11 is not promoted to a neural architecture.
