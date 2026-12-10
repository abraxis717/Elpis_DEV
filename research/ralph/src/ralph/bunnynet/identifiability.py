"""Exact linear identifiability with constructive witnesses.

tau = a^T theta is linearly identifiable from z = X theta + eps if and only if a lies
in range(X^T). Both answers are constructive:

* identifiable: some w with X^T w = a (an unbiased linear estimator's weights);
* nonidentifiable: some v with X v = 0 and a^T v != 0. Then theta and theta + v give
  identical expected observations but different targets, for every estimator.

Failure to *find* an estimator that meets other obligations (variance, bias) is not
nonidentifiability; that is reported separately by the estimator and representation
modules.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .contracts import Disposition, validate_covariance
from .exact import (ONE, ZERO, Mat, SpecificationError, Vec, as_mat, as_vec, column, dot,
                    from_columns, is_zero_vec, matmul, matvec, nullspace, solve, solve_pd,
                    solve_pd_matrix, transpose, vec_add, vec_scale, vec_sub)
from .resources import Meter, ResourceExhausted, meter_or_default


@dataclass(frozen=True)
class IdentifiabilityResult:
    disposition: Disposition
    estimator: Vec | None = None
    witness: Vec | None = None
    reason: str = ""


def verify_unbiased_weights(X: Mat, a: Vec, w: Vec, meter: Meter | None = None) -> bool:
    """X^T w == a exactly."""
    if len(w) != len(X) or len(a) != len(X[0]):
        return False
    return matvec(transpose(X), w, meter) == tuple(a)


def verify_nonidentifiability_witness(X: Mat, a: Vec, v: Vec, meter: Meter | None = None) -> bool:
    """X v == 0 and a^T v != 0 exactly."""
    if len(v) != len(X[0]) or len(a) != len(v):
        return False
    return is_zero_vec(matvec(X, v, meter)) and dot(a, v, meter) != 0


def linear_identifiability(X, a, meter: Meter | None = None) -> IdentifiabilityResult:
    meter = meter_or_default(meter)
    try:
        X = as_mat(X, "design")
        a = as_vec(a, "target", length=len(X[0]))
        meter.dimension(len(X), "observations")
        meter.dimension(len(X[0]))
        w = solve(transpose(X), a, meter)
        if w is not None:
            if not verify_unbiased_weights(X, a, w, meter):
                raise AssertionError("internal: unbiased witness failed verification")
            return IdentifiabilityResult(Disposition.IDENTIFIABLE_CERTIFIED, estimator=w)
        for v in nullspace(X, meter):
            if dot(a, v, meter) != 0:
                if not verify_nonidentifiability_witness(X, a, v, meter):
                    raise AssertionError("internal: nullspace witness failed verification")
                return IdentifiabilityResult(Disposition.NONIDENTIFIABLE_CERTIFIED, witness=v)
        raise AssertionError("internal: Fredholm alternative violated")
    except SpecificationError as e:
        return IdentifiabilityResult(Disposition.INVALID_SPECIFICATION, reason=str(e))
    except ResourceExhausted as e:
        return IdentifiabilityResult(Disposition.RESOURCE_EXHAUSTED, reason=str(e))


def indistinguishable_parameters(X: Mat, a: Vec, v: Vec, theta0: Vec, meter: Meter | None = None):
    """From a verified witness v: two parameter values with identical E[z] and different targets."""
    if not verify_nonidentifiability_witness(X, a, v, meter):
        raise SpecificationError("witness", "not a verified nonidentifiability witness")
    theta1 = tuple(theta0)
    theta2 = vec_add(theta1, v)
    return {"theta_1": theta1, "theta_2": theta2,
            "mean_1": matvec(X, theta1, meter), "mean_2": matvec(X, theta2, meter),
            "target_1": dot(a, theta1, meter), "target_2": dot(a, theta2, meter)}


@dataclass(frozen=True)
class NuisanceIdentifiability:
    """z = mu 1 + H beta + eps with unrestricted beta (declared nuisance directions H).

    q_raw = 1^T Sigma^{-1} 1 = u^T u with u = Sigma^{-1/2} 1;
    q_id = u^T P_perp u, the Schur complement of the information matrix on mu;
    kappa_id = q_id / q_raw distinguishes nuisance overlap from scarcity of data.
    """

    disposition: Disposition
    q_raw: Fraction | None = None
    q_id: Fraction | None = None
    kappa_id: Fraction | None = None
    weights: Vec | None = None
    variance: Fraction | None = None
    witness: Vec | None = None
    reason: str = ""

    def estimate(self, z: Vec, meter: Meter | None = None) -> Fraction:
        if self.weights is None:
            raise SpecificationError("estimate", "target is not identifiable under the declared nuisance model")
        return dot(self.weights, as_vec(z, "z", length=len(self.weights)), meter)


def nuisance_identifiability(Sigma, H=None, meter: Meter | None = None) -> NuisanceIdentifiability:
    """Exact Q_id, kappa_id and the BLUE for mu without irrational whitening factors.

    With G = X^T Sigma^{-1} X for X = [1, H]: Q_id = G_mumu - G_mubeta y where y is any
    solution of G_betabeta y = G_betamu (always consistent; the value is independent of
    the choice of y). No dense pseudoinverse is formed.
    """
    meter = meter_or_default(meter)
    try:
        S = validate_covariance(as_mat(Sigma, "covariance"), meter=meter)
        n = len(S)
        ones = tuple(ONE for _ in range(n))
        s1 = solve_pd(S, ones, meter)
        q_raw = dot(ones, s1, meter)
        if H is None or (isinstance(H, (tuple, list)) and len(H) == 0):
            return NuisanceIdentifiability(Disposition.IDENTIFIABLE_CERTIFIED, q_raw, q_raw, ONE,
                                           vec_scale(s1, ONE / q_raw), ONE / q_raw)
        H = as_mat(H, "nuisance_directions", shape=(n, None))
        SH = solve_pd_matrix(S, H, meter)
        G_bb = matmul(transpose(H), SH, meter)
        g_bm = matvec(transpose(H), s1, meter)
        y = solve(G_bb, g_bm, meter)
        if y is None:
            raise AssertionError("internal: nuisance normal system inconsistent")
        q_id = q_raw - dot(g_bm, y, meter)
        if q_id < 0:
            raise AssertionError("internal: negative projected information")
        kappa = q_id / q_raw
        if q_id > 0:
            residual = vec_sub(ones, matvec(H, y, meter))
            w = vec_scale(solve_pd(S, residual, meter), ONE / q_id)
            X = tuple((ONE,) + tuple(row) for row in H)
            target = (ONE,) + tuple(ZERO for _ in range(len(H[0])))
            if not verify_unbiased_weights(X, target, w, meter):
                raise AssertionError("internal: nuisance estimator is biased")
            return NuisanceIdentifiability(Disposition.IDENTIFIABLE_CERTIFIED, q_raw, q_id, kappa, w, ONE / q_id)
        x = solve(H, ones, meter)  # q_id == 0  <=>  1 in col(H)
        if x is None:
            raise AssertionError("internal: zero projected information without a column-space witness")
        v = (ONE,) + tuple(-xi for xi in x)
        X = tuple((ONE,) + tuple(row) for row in H)
        target = (ONE,) + tuple(ZERO for _ in range(len(H[0])))
        if not verify_nonidentifiability_witness(X, target, v, meter):
            raise AssertionError("internal: nuisance witness failed")
        return NuisanceIdentifiability(Disposition.NONIDENTIFIABLE_CERTIFIED, q_raw, q_id, kappa, witness=v)
    except SpecificationError as e:
        return NuisanceIdentifiability(Disposition.INVALID_SPECIFICATION, reason=str(e))
    except ResourceExhausted as e:
        return NuisanceIdentifiability(Disposition.RESOURCE_EXHAUSTED, reason=str(e))
