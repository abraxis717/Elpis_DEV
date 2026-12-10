# BunnyNet (`ralph.bunnynet`)

> Preserve identifiable information. Bound residual uncertainty. Declare lost revisability.

BunnyNet implements the Recurrent Sufficient Inference State (RSIS) research formulation
within RALPH. The subsystem name recognizes Hope (@Hopegonedark on X) and her contribution
to the collaborative research discussions that motivated this work. The implementation
and mathematical claims are separately documented and qualified in
[`research/ralph/BUNNYNET.md`](../../../BUNNYNET.md). Attribution does not assign or
extinguish contributor rights, and it does not imply that every mathematical technique
used here originated with any individual contributor (see [NOTICE](NOTICE)).

## Modules

| Module | Responsibility |
|---|---|
| `resources.py` | `ResourcePolicy`, `Meter`, `ResourceExhausted` (exhaustion is never infeasibility) |
| `exact.py` | Exact rational linear algebra: LDLᵀ positive-definiteness test, solves, RREF, nullspace, projectors, canonical digests |
| `contracts.py` | `Disposition`, assumption tokens, `LinearModel`, `BiasModel`, `NuisanceUncertainty`, `Outcome` |
| `identifiability.py` | Range test with unbiased witness or nullspace witness; nuisance model Q_raw, Q_id, κ_id |
| `estimators.py` | BLUE with exact certificate, independent KKT reference, excess-variance identity |
| `sufficient_state.py` | Exact (W, c, q) streaming in dictionary coordinates; declared correlation by joint re-whitening; innovation transform |
| `provenance.py` | Bias bounds (DIRECTIONS, RHO, CLEAN), partitions, merges, exact revocation by replay |
| `representation.py` | Shared retained representations (one P for all tasks), joint feasibility, rank certificates |
| `revision.py` | Historical recovery or collision, discarded-energy bound, quantization bounds, revision dispositions |
| `uncertainty.py` | Combined radius, exact admission, Chebyshev and Gaussian coverage, union schedule |
| `verification.py` | Sealed certificates bound to exact identities (records, not sources of trust) |
| `governor.py` | `BunnyNet` owner: structural and epistemic governors, transactional propose and commit |
| `numerical.py` | Float64 square-root information backend (R9C): QR updates of R with RᵀR = [[W, c], [cᵀ, q]], SVD estimation, tolerance verdicts only |

The exact reference uses only the Python standard library. `numerical.py` needs NumPy (already a
declared dependency of `research/pytorch`); the package `__init__` does not import it, so the exact
reference loads without NumPy. Numerical results carry the claim `NUMERICAL_FLOAT64_TOLERANCE` and
never a certified disposition; the exact reference is authoritative.

## Run the tests

```bash
cd research/ralph
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests/bunnynet -p 'test_*.py'
```
