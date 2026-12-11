"""R11C: correlated evidence, covariance declarations and low-rank covariance structure.

This module adds no estimator. Every inference still goes through BunnyNet's exact BLUE and admission
(``bunnynet.governor``) and its sufficient state (``bunnynet.sufficient_state``). What it adds is the
covariance algebra that the R11C experiments declare, and one structured fast path that the general
exact solve qualifies.

Equicorrelated evidence
-----------------------
n readings of one quantity, each with variance s2 and pairwise correlation rho:

    Sigma(n, s2, rho) = s2 [(1 - rho) I + rho 1 1^T],    0 <= rho < 1 (positive definite).

* The variance of the mean is s2 [1 + (n - 1) rho] / n (``mean_variance``).
* The effective independent count is n_eff = n / [1 + (n - 1) rho] (``effective_count``). It increases with
  n, stays below 1 / rho for rho > 0, and tends to 1 / rho (``effective_limit``): for fixed rho > 0 more
  readings never add more than 1 / rho independent readings' worth of information.
* An estimator that declares the readings independent reports the variance s2 / n, and so understates
  the variance of the mean by the factor 1 + (n - 1) rho (``understatement``).

The fully correlated limit rho = 1 is singular and is never passed to BunnyNet as a covariance. There
every reading carries the same error, so the readings must be identical, and they are one reading
(``collapse_singular``). Readings that differ refute the declaration.

Covariance declarations
-----------------------
``CovarianceDeclaration`` is what an estimator assumes about a group of readings:

* INDEPENDENT: s2 I (the naive declaration).
* EQUICORRELATED(rho): Sigma(n, s2, rho).
* BOUNDED(rho_max): s2 (I + rho_max 1 1^T). For every 0 <= rho <= rho_max it dominates Sigma(n, s2, rho) in
  the Loewner order, because the difference is s2 [rho I + (rho_max - rho) 1 1^T], which is positive
  semidefinite. So every linear estimator's variance computed under it bounds that estimator's
  variance under any such rho, and an interval built from it keeps its coverage (conservative
  bounded-covariance inference). ``dominates(A, B)`` checks A - B positive semidefinite exactly.

A declaration is a claim about the world, not a result. Whether it holds is scored by the bench from
the generator's truth (``holds``); no estimator reads that truth.

Low-rank structure
------------------
Readings that share k common factors have covariance Sigma = D + U U^T, where D is a positive diagonal
(their independent parts) and U is the n x k matrix of factor loadings. ``LowRankCovariance`` computes
the information (X^T Sigma^-1 X, X^T Sigma^-1 z, z^T Sigma^-1 z) through the Woodbury identity

    Sigma^-1 = D^-1 - D^-1 U (I + U^T D^-1 U)^-1 U^T D^-1,

which needs a k x k solve instead of an n x n one. The exact result must equal the general exact
solve (``sufficient_state.contribution``), which is its oracle. The float64 result
(``information_float``, IEEE binary64 in plain Python arithmetic: numpy stays inside R9C's numerical
backend) is a tolerance result. It is either within ``FLOAT_TOLERANCE`` of the exact value in relative
max norm, or it is refused as ILL_CONDITIONED_UNRESOLVED. The refusal uses a first-order running-error
estimate: the same Woodbury expression evaluated on absolute values (with |M^-1| for the k x k
inverse), relative to the result, times (n + k + 4 + cond_1(M)) machine epsilons and a safety factor.
The estimate is not a proof: every accepted result is also compared with the exact oracle where the
qualification checks it (R11C CM7). The structure is used only when it is declared: a covariance that
is not of this form goes to the general solve.

Scope of numerical claims (R11C section 5.5): exact admission, float tolerance, empirical coverage
under a generator and the correctness of a covariance declaration are four different claims. A
numerically stable solution of a wrong covariance model is still a wrong inference.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction

from .bunnynet.contracts import validate_covariance
from .bunnynet.exact import (ONE, ZERO, Mat, SpecificationError, Vec, as_mat, as_vec, dot, is_symmetric, matmul,
                             matvec, q, solve_pd, solve_pd_matrix, transpose)
from .bunnynet.resources import Meter, meter_or_default
from .bunnynet.sufficient_state import SufficientStats, contribution

INDEPENDENT, EQUICORRELATED, BOUNDED = "INDEPENDENT", "EQUICORRELATED", "BOUNDED"
DECLARATION_KINDS = (INDEPENDENT, EQUICORRELATED, BOUNDED)
WITHIN_TOLERANCE, ILL_CONDITIONED = "WITHIN_TOLERANCE", "ILL_CONDITIONED_UNRESOLVED"
FLOAT_TOLERANCE = 1e-8  # relative (Frobenius / absolute) error claimed for an accepted float64 result
FLOAT_CLAIM = "NUMERICAL_FLOAT64_TOLERANCE"
_EPS = sys.float_info.epsilon  # binary64 unit roundoff times 2
_TINY = sys.float_info.min
_SAFETY = 64.0  # multiplies the first-order error estimate before it is compared with the tolerance


# --------------------------------------------------------------------------- equicorrelated algebra

def _count(n) -> int:
    if type(n) is not int or n < 1:
        raise SpecificationError("n", "positive int")
    return n


def _variance(s2) -> Fraction:
    v = q(s2, "s2")
    if v <= 0:
        raise SpecificationError("s2", "positive")
    return v


def _rho(rho, field: str = "rho") -> Fraction:
    r = q(rho, field)
    if not ZERO <= r < ONE:
        raise SpecificationError(field, "0 <= rho < 1 (the singular limit rho = 1 is collapse_singular's)")
    return r


def equicorrelated(n: int, s2, rho) -> Mat:
    """Sigma(n, s2, rho) = s2 [(1 - rho) I + rho 1 1^T], exact."""
    n, s2, rho = _count(n), _variance(s2), _rho(rho)
    return tuple(tuple(s2 if i == j else s2 * rho for j in range(n)) for i in range(n))


def bound(n: int, s2, rho_max) -> Mat:
    """s2 (I + rho_max 1 1^T): dominates Sigma(n, s2, rho) for every 0 <= rho <= rho_max."""
    n, s2, rho_max = _count(n), _variance(s2), _rho(rho_max, "rho_max")
    return tuple(tuple(s2 * (ONE + rho_max) if i == j else s2 * rho_max for j in range(n)) for i in range(n))


def mean_variance(n: int, s2, rho) -> Fraction:
    """Var(mean of n readings) = s2 [1 + (n - 1) rho] / n."""
    n, s2, rho = _count(n), _variance(s2), _rho(rho)
    return s2 * (ONE + (n - 1) * rho) / n


def understatement(n: int, rho) -> Fraction:
    """The factor by which declaring independence understates Var(mean): 1 + (n - 1) rho."""
    return ONE + (_count(n) - 1) * _rho(rho)


def effective_count(n: int, rho) -> Fraction:
    """n_eff = n / [1 + (n - 1) rho]."""
    return Fraction(_count(n)) / understatement(n, rho)


def effective_limit(rho) -> Fraction | None:
    """lim n_eff = 1 / rho as n grows (None for rho = 0: unbounded)."""
    rho = _rho(rho)
    return None if rho == 0 else ONE / rho


def collapse_singular(values) -> tuple:
    """The fully correlated limit rho = 1: (``"ONE_READING"``, value) when every reading is identical, else
    (``"REFUTED"``, None): with no independent part, differing readings contradict the declaration."""
    vals = tuple(q(v, "reading") for v in values)
    if not vals:
        raise SpecificationError("collapse_singular", "at least one reading")
    if any(v != vals[0] for v in vals):
        return "REFUTED", None
    return "ONE_READING", vals[0]


def is_psd(M: Mat, meter: Meter | None = None) -> bool:
    """Exact test that a symmetric matrix is positive semidefinite: symmetric elimination in which a zero
    pivot requires a zero row (then that coordinate is skipped) and a negative pivot refutes."""
    M = as_mat(M, "psd")
    if not is_symmetric(M):
        return False
    meter = meter_or_default(meter)
    n = len(M)
    meter.dimension(n)
    A = [list(r) for r in M]
    live = list(range(n))
    while live:
        k = live.pop(0)
        pivot = A[k][k]
        if pivot < 0:
            return False
        if pivot == 0:
            if any(A[k][j] != 0 for j in live):
                return False
            continue
        for i in live:
            if A[i][k] == 0:
                continue
            f = A[i][k] / pivot
            meter.charge(2 * len(live))
            for j in live:
                A[i][j] = meter.scalar(A[i][j] - f * A[k][j])
    return True


def dominates(A: Mat, B: Mat, meter: Meter | None = None) -> bool:
    """A >= B in the Loewner order (A - B positive semidefinite), exact."""
    A, B = as_mat(A, "A"), as_mat(B, "B")
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise SpecificationError("dominates", "shape mismatch")
    return is_psd(tuple(tuple(a - b for a, b in zip(ra, rb)) for ra, rb in zip(A, B)), meter)


@dataclass(frozen=True)
class CovarianceDeclaration:
    """What an estimator assumes about the covariance of one group of readings."""

    kind: str
    rho: Fraction = ZERO  # EQUICORRELATED: the declared rho; BOUNDED: rho_max; INDEPENDENT: 0

    def __post_init__(self):
        if self.kind not in DECLARATION_KINDS:
            raise SpecificationError("declaration.kind", f"one of {DECLARATION_KINDS}")
        object.__setattr__(self, "rho", _rho(self.rho, "declaration.rho"))
        if self.kind == INDEPENDENT and self.rho != 0:
            raise SpecificationError("declaration.rho", "INDEPENDENT declares rho = 0")

    def matrix(self, n: int, s2) -> Mat:
        if self.kind == BOUNDED:
            return bound(n, s2, self.rho)
        return equicorrelated(n, s2, self.rho)

    def mean_variance(self, n: int, s2) -> Fraction:
        """The variance of the mean of n readings that the declaration reports."""
        if self.kind == BOUNDED:
            return _variance(s2) * (ONE / _count(n) + self.rho)
        return mean_variance(n, s2, self.rho)

    def holds(self, rho_true) -> bool:
        """Whether the declared covariance dominates the true one (scoring only)."""
        rho_true = _rho(rho_true, "rho_true")
        return rho_true <= self.rho if self.kind == BOUNDED else rho_true == self.rho

    def label(self) -> str:
        return self.kind if self.kind == INDEPENDENT else f"{self.kind}({self.rho})"


# --------------------------------------------------------------------------- low-rank structure

@dataclass(frozen=True)
class FloatInformation:
    status: str  # WITHIN_TOLERANCE or ILL_CONDITIONED_UNRESOLVED
    W: tuple | None  # p x p floats
    c: tuple | None  # p floats
    q: float | None
    error_estimate: float  # first-order relative error estimate, times the safety factor
    claim: str = FLOAT_CLAIM


def _cholesky(M: list) -> list | None:
    """Lower Cholesky factor of a float SPD matrix, or None when a pivot is not positive and finite."""
    k = len(M)
    L = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1):
            s = M[i][j] - sum(L[i][t] * L[j][t] for t in range(j))
            if i == j:
                if not (s > 0.0 and math.isfinite(s)):
                    return None
                L[i][i] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


def _cholesky_solve(L: list, b: list) -> list:
    k = len(L)
    y = [0.0] * k
    for i in range(k):
        y[i] = (b[i] - sum(L[i][t] * y[t] for t in range(i))) / L[i][i]
    x = [0.0] * k
    for i in reversed(range(k)):
        x[i] = (y[i] - sum(L[t][i] * x[t] for t in range(i + 1, k))) / L[i][i]
    return x


def _norm1(A: list) -> float:
    return max(sum(abs(A[i][j]) for i in range(len(A))) for j in range(len(A[0])))


@dataclass(frozen=True)
class LowRankCovariance:
    """Sigma = D + U U^T with D a positive diagonal (n entries) and U the n x k loadings (k >= 0)."""

    diagonal: tuple
    loadings: Mat = ()

    def __post_init__(self):
        diag = as_vec(self.diagonal, "lowrank.diagonal")
        if not diag or any(x <= 0 for x in diag):
            raise SpecificationError("lowrank.diagonal", "positive entries")
        n = len(diag)
        U = tuple(tuple(q(x, "lowrank.loadings") for x in row) for row in self.loadings) if self.loadings else \
            tuple(() for _ in range(n))
        if len(U) != n or len({len(r) for r in U}) > 1:
            raise SpecificationError("lowrank.loadings", f"{n} rows of equal length")
        object.__setattr__(self, "diagonal", diag)
        object.__setattr__(self, "loadings", U)

    @property
    def n(self) -> int:
        return len(self.diagonal)

    @property
    def k(self) -> int:
        return len(self.loadings[0])

    def matrix(self) -> Mat:
        U, n = self.loadings, self.n
        return tuple(tuple((self.diagonal[i] if i == j else ZERO) + sum((U[i][r] * U[j][r] for r in range(self.k)),
                                                                        ZERO) for j in range(n)) for i in range(n))

    def _check(self, X, z) -> tuple:
        X = as_mat(X, "lowrank.design")
        z = as_vec(z, "lowrank.observations", length=len(X))
        if len(X) != self.n:
            raise SpecificationError("lowrank.design", f"{self.n} rows required")
        return X, z

    def information(self, X, z, meter: Meter | None = None) -> SufficientStats:
        """(X^T Sigma^-1 X, X^T Sigma^-1 z, z^T Sigma^-1 z) by the Woodbury identity, exact."""
        meter = meter_or_default(meter)
        X, z = self._check(X, z)
        n, k, p = self.n, self.k, len(X[0])
        inv = tuple(ONE / x for x in self.diagonal)
        A = tuple(tuple(inv[i] * X[i][j] for j in range(p)) for i in range(n))  # D^-1 X
        b = tuple(inv[i] * z[i] for i in range(n))  # D^-1 z
        W = matmul(transpose(X), A, meter)
        c = matvec(transpose(X), b, meter)
        qq = dot(z, b, meter)
        if k:
            U = self.loadings
            Ut = transpose(U)
            M = tuple(tuple((ONE if r == s else ZERO) + sum((U[i][r] * inv[i] * U[i][s] for i in range(n)), ZERO)
                            for s in range(k)) for r in range(k))  # I + U^T D^-1 U
            UtA, Utb = matmul(Ut, A, meter), matvec(Ut, b, meter)
            MinvUtA, MinvUtb = solve_pd_matrix(M, UtA, meter), solve_pd(M, Utb, meter)
            corr = matmul(transpose(UtA), MinvUtA, meter)
            W = tuple(tuple(W[i][j] - corr[i][j] for j in range(p)) for i in range(p))
            c = tuple(ci - di for ci, di in zip(c, matvec(transpose(UtA), MinvUtb, meter)))
            qq = qq - dot(Utb, MinvUtb, meter)
        return SufficientStats(W, c, qq, n)

    def oracle(self, X, z, meter: Meter | None = None) -> SufficientStats:
        """The general exact solve on the assembled n x n covariance (the independent reference)."""
        X, z = self._check(X, z)
        return contribution(X, validate_covariance(self.matrix(), "lowrank.matrix", meter), z, meter)

    def information_float(self, X, z) -> FloatInformation:
        """The Woodbury information in binary64, or ILL_CONDITIONED_UNRESOLVED when the first-order error
        estimate exceeds ``FLOAT_TOLERANCE``.

        The design columns and the observations are processed together as Y = [X | z], so the result is
        the (p + 1) x (p + 1) matrix F = Y^T Sigma^-1 Y = [[W, c], [c^T, q]]. The magnitude of every entry
        is the same expression evaluated on absolute values, |Y|^T D^-1 |Y| + |B|^T |M^-1| |B| with
        B = U^T D^-1 Y and M = I + U^T D^-1 U; its ratio to the result (max norm, per quantity W, c, q)
        measures the cancellation, and the k x k solve adds cond_1(M), an upper bound of cond_2(M)."""
        X, z = self._check(X, z)
        n, k, p = self.n, self.k, len(X[0])
        Y = [[float(v) for v in X[i]] + [float(z[i])] for i in range(n)]
        aY = [[abs(v) for v in r] for r in Y]
        inv = [1.0 / float(v) for v in self.diagonal]
        m = p + 1
        F = [[sum(Y[i][r] * inv[i] * Y[i][s] for i in range(n)) for s in range(m)] for r in range(m)]
        mag = [[sum(aY[i][r] * inv[i] * aY[i][s] for i in range(n)) for s in range(m)] for r in range(m)]
        cond = 0.0
        if k:
            U = [[float(v) for v in r] for r in self.loadings]
            aU = [[abs(v) for v in r] for r in U]
            M = [[(1.0 if r == s else 0.0) + sum(U[i][r] * inv[i] * U[i][s] for i in range(n)) for s in range(k)]
                 for r in range(k)]
            L = _cholesky(M)
            if L is None:
                return FloatInformation(ILL_CONDITIONED, None, None, None, float("inf"))
            cols = [_cholesky_solve(L, [1.0 if t == j else 0.0 for t in range(k)]) for j in range(k)]
            Minv = [[cols[j][t] for j in range(k)] for t in range(k)]
            cond = _norm1(M) * _norm1(Minv)
            B = [[sum(U[i][t] * inv[i] * Y[i][j] for i in range(n)) for j in range(m)] for t in range(k)]
            aB = [[sum(aU[i][t] * inv[i] * aY[i][j] for i in range(n)) for j in range(m)] for t in range(k)]
            S = [_cholesky_solve(L, [B[t][j] for t in range(k)]) for j in range(m)]  # S[j] = M^-1 B[:, j]
            G = [[sum(abs(Minv[t][u]) * aB[u][s] for u in range(k)) for s in range(m)] for t in range(k)]
            for r in range(m):
                for s in range(m):
                    F[r][s] -= sum(B[t][r] * S[s][t] for t in range(k))
                    mag[r][s] += sum(aB[t][r] * G[t][s] for t in range(k))

        def ratio(entries) -> float:
            entries = list(entries)
            scale = max(mag[r][s] for r, s in entries)
            return scale / max(max(abs(F[r][s]) for r, s in entries), _TINY)

        rel = max(ratio((r, s) for r in range(p) for s in range(p)), ratio((r, p) for r in range(p)),
                  ratio([(p, p)]))
        estimate = _SAFETY * _EPS * (n + k + 4 + cond) * rel
        if not math.isfinite(estimate) or estimate > FLOAT_TOLERANCE:
            return FloatInformation(ILL_CONDITIONED, None, None, None, estimate)
        W = tuple(tuple(F[r][s] for s in range(p)) for r in range(p))
        return FloatInformation(WITHIN_TOLERANCE, W, tuple(F[r][p] for r in range(p)), F[p][p], estimate)


def equicorrelated_lowrank(n: int, s2, rho) -> LowRankCovariance:
    """Sigma(n, s2, rho) as D + U U^T with D = s2 (1 - rho) I and one factor of loading sqrt(s2 rho), when
    s2 rho is a rational square; otherwise SpecificationError (the structure must be exact)."""
    n, s2, rho = _count(n), _variance(s2), _rho(rho)
    if rho == 0:
        return LowRankCovariance(tuple(s2 for _ in range(n)))
    load = _rational_sqrt(s2 * rho)
    return LowRankCovariance(tuple(s2 * (ONE - rho) for _ in range(n)), tuple((load,) for _ in range(n)))


def _rational_sqrt(x: Fraction) -> Fraction:
    from math import isqrt
    x = q(x)
    num, den = isqrt(x.numerator), isqrt(x.denominator)
    if num * num != x.numerator or den * den != x.denominator:
        raise SpecificationError("lowrank", f"{x} is not the square of a rational")
    return Fraction(num, den)


def relative_error(exact: SufficientStats, approx: FloatInformation) -> float:
    """The largest relative error of a float information against the exact one (W, c and q), each in max
    norm relative to the exact quantity's max norm."""
    if approx.W is None:
        return float("nan")
    out = 0.0
    for e, a in ((exact.W, approx.W), ((exact.c,), (approx.c,)), (((exact.q,),), ((approx.q,),))):
        E = [[float(v) for v in r] for r in e]
        scale = max(abs(v) for r in E for v in r)
        diff = max(abs(x - y) for re, ra in zip(E, a) for x, y in zip(re, ra))
        out = max(out, diff / scale if scale else diff)
    return out


__all__ = ["BOUNDED", "DECLARATION_KINDS", "EQUICORRELATED", "FLOAT_CLAIM", "FLOAT_TOLERANCE", "ILL_CONDITIONED",
           "INDEPENDENT", "WITHIN_TOLERANCE", "CovarianceDeclaration", "FloatInformation", "LowRankCovariance", "bound",
           "collapse_singular", "dominates", "effective_count", "effective_limit", "equicorrelated",
           "equicorrelated_lowrank", "is_psd", "mean_variance", "relative_error", "understatement"]
