"""Best linear unbiased estimation, its exact certificate, and effective precision.

A candidate w* is certified BLUE for tau = a^T theta under (X, Sigma) by

    X^T w* = a          (unbiasedness)
    Sigma w* = X lam    (stationarity, for some multiplier lam)

and then, for any other unbiased w,  V(w) - V(w*) = (w - w*)^T Sigma (w - w*) >= 0.

Effective precision 1/V(w) belongs to a particular estimator. It is reported as
intrinsic optimal information only when the BLUE certificate holds.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .contracts import Disposition, LinearModel
from .exact import (ONE, ZERO, Mat, SpecificationError, Vec, as_vec, block_diag, column, dot,
                    from_columns, identity, is_zero_vec, matmul, matvec, quad, rref, solve,
                    solve_pd_matrix, transpose, vec_sub, zeros)
from .identifiability import linear_identifiability
from .resources import Meter, ResourceExhausted, meter_or_default


@dataclass(frozen=True)
class BlueResult:
    disposition: Disposition
    weights: Vec | None = None
    multiplier: Vec | None = None
    variance: Fraction | None = None
    witness: Vec | None = None
    zero_target: bool = False
    reason: str = ""

    @property
    def effective_precision(self) -> Fraction | None:
        """1/V for V > 0. None for the zero-variance (zero-target) case; never infinity."""
        if self.variance is None or self.variance == 0:
            return None
        return ONE / self.variance


def estimator_variance(Sigma: Mat, w: Vec, meter: Meter | None = None) -> Fraction:
    return quad(tuple(w), Sigma, meter)


def effective_precision(variance: Fraction) -> Fraction | None:
    if variance < 0:
        raise SpecificationError("variance", "negative variance")
    return None if variance == 0 else ONE / variance


def verify_blue_certificate(X: Mat, Sigma: Mat, a: Vec, w: Vec, lam: Vec, meter: Meter | None = None):
    """Exact check of unbiasedness and stationarity. Returns (ok, failed_obligation)."""
    if matvec(transpose(X), w, meter) != tuple(a):
        return False, "unbiasedness X^T w = a"
    if matvec(Sigma, w, meter) != matvec(X, lam, meter):
        return False, "stationarity Sigma w = X lam"
    return True, ""


def blue(model: LinearModel, a, meter: Meter | None = None) -> BlueResult:
    """BLUE via the normal system G lam = a with G = X^T Sigma^{-1} X (exact).

    Any solution lam gives the same w* = Sigma^{-1} X lam. Nonidentifiable targets
    return the nullspace witness instead of an estimator.
    """
    meter = meter_or_default(meter)
    try:
        if not isinstance(model, LinearModel):
            raise SpecificationError("model", "LinearModel required")
        X, S = model.design, model.covariance
        a = as_vec(a, "target", length=model.p)
        meter.dimension(model.n, "observations")
        meter.dimension(model.p)
        SX = solve_pd_matrix(S, X, meter)
        G = matmul(transpose(X), SX, meter)
        lam = solve(G, a, meter)
        if lam is None:
            ident = linear_identifiability(X, a, meter)
            return BlueResult(ident.disposition, witness=ident.witness, reason=ident.reason)
        w = matvec(SX, lam, meter)
        V = dot(lam, a, meter)
        ok, failed = verify_blue_certificate(X, S, a, w, lam, meter)
        if not ok:
            raise AssertionError("internal: BLUE certificate failed: " + failed)
        return BlueResult(Disposition.IDENTIFIABLE_CERTIFIED, w, lam, V, zero_target=is_zero_vec(a))
    except SpecificationError as e:
        return BlueResult(Disposition.INVALID_SPECIFICATION, reason=str(e))
    except ResourceExhausted as e:
        return BlueResult(Disposition.RESOURCE_EXHAUSTED, reason=str(e))


def blue_kkt_reference(model: LinearModel, a, meter: Meter | None = None):
    """Independent reference: solve the KKT system [[Sigma, X],[X^T, 0]] [w; mu] = [0; a].

    Uses row reduction of the full KKT matrix rather than the LDL/normal-equation path
    of ``blue``. Returns w or None when the target is nonidentifiable.
    """
    meter = meter_or_default(meter)
    X, S = model.design, model.covariance
    n, p = model.n, model.p
    a = as_vec(a, "target", length=p)
    top = tuple(tuple(S[i]) + tuple(X[i]) for i in range(n))
    bottom = tuple(tuple(X[i][j] for i in range(n)) + tuple(ZERO for _ in range(p)) for j in range(p))
    rhs = tuple(ZERO for _ in range(n)) + a
    sol = solve(top + bottom, rhs, meter)
    if sol is None:
        return None
    return sol[:n]


def excess_variance_identity(Sigma: Mat, w: Vec, w_star: Vec, meter: Meter | None = None):
    """Return (V(w) - V(w*), (w - w*)^T Sigma (w - w*)). Equal when w* is BLUE and w unbiased."""
    lhs = estimator_variance(Sigma, w, meter) - estimator_variance(Sigma, w_star, meter)
    d = vec_sub(tuple(w), tuple(w_star))
    return lhs, quad(d, Sigma, meter)
