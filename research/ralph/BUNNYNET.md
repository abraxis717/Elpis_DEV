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

## 4. Qualification matrix (exact reference, R9B)

Run from `research/ralph`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests/bunnynet -p 'test_*.py'
```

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
| BN-C15 | `test_bn_c15_sequential_uncertainty.py` | Sign condition, two-root test, coverage scopes, union schedule (Chebyshev radius grows: negative result) |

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
  refuses them unless a declared calibration exists.
