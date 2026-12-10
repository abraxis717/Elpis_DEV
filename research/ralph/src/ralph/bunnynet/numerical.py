"""Float64 square-root information backend (R9C).

The exact backend keeps (W, c, q) as rationals. This backend keeps one upper-triangular
R in R^{(d+1) x (d+1)} with

    R^T R = [[W, c], [c^T, q]]

(the augmented information matrix in dictionary coordinates), updated by a QR
factorization of [R; Sigma^{-1/2} [D z]] for each independent block. Memory is
(d+1)^2 floats regardless of the number of blocks. Estimation for a model L uses the SVD
of R11 L, which works with the square root of G = L^T W L rather than G itself, so the
condition number enters once, not squared as in the normal equations.

Every result of this module is a floating-point result with stated tolerances
(claim "NUMERICAL_FLOAT64_TOLERANCE"). Nothing here is exact or certified; the exact
reference is authoritative and the qualification suite checks this backend against it.

Not supported (refused or delegated to the exact reference):
* declared cross-covariance: refused with UnsupportedCorrelation unless the block is
  supplied innovation-transformed (it then has no cross-covariance and is independent);
* downdating (revocation): square-root downdates are numerically delicate and are not
  implemented; revoke in the exact reference and rebuild.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .exact import SpecificationError
from .sufficient_state import EvidenceBlock, UnsupportedCorrelation

CLAIM = "NUMERICAL_FLOAT64_TOLERANCE"


class NumericalStatus(str, Enum):
    """Tolerance verdicts. Deliberately distinct from the exact backend's certified dispositions."""
    IDENTIFIABLE_WITHIN_TOLERANCE = "IDENTIFIABLE_WITHIN_TOLERANCE"
    NONIDENTIFIABLE_WITHIN_TOLERANCE = "NONIDENTIFIABLE_WITHIN_TOLERANCE"
    ILL_CONDITIONED_UNRESOLVED = "ILL_CONDITIONED_UNRESOLVED"


def _f(x) -> np.ndarray:
    return np.array([[float(v) for v in row] for row in x], dtype=np.float64)


def whiten_block(block: EvidenceBlock) -> np.ndarray:
    """Sigma^{-1/2} [D z] (rows) via a float64 Cholesky factor. Refuses declared correlation."""
    if block.cross_covariance:
        raise UnsupportedCorrelation("numerical backend accepts independent or innovation-transformed blocks only")
    S = _f(block.covariance)
    try:
        C = np.linalg.cholesky(S)
    except np.linalg.LinAlgError as e:
        raise SpecificationError("covariance", "not positive definite in float64") from e
    M = np.hstack([_f(block.design), np.array([[float(v)] for v in block.observations])])
    return np.linalg.solve(C, M)


def _normalize(R: np.ndarray) -> np.ndarray:
    signs = np.where(np.diag(R) < 0, -1.0, 1.0)
    return R * signs[:, None]


@dataclass
class NumericalEstimate:
    status: NumericalStatus
    estimate: float | None
    variance: float | None
    numerical_rank: int
    condition: float
    range_residual: float
    claim: str


class SquareRootState:
    """Upper-triangular R with R^T R = [[W, c], [c^T, q]] in float64."""

    def __init__(self, d: int):
        if type(d) is not int or d < 1:
            raise SpecificationError("d", "positive int")
        self.d = d
        self.R = np.zeros((d + 1, d + 1), dtype=np.float64)
        self.n_obs = 0
        self.blocks = 0

    def copy(self) -> "SquareRootState":
        out = SquareRootState(self.d)
        out.R = self.R.copy()
        out.n_obs, out.blocks = self.n_obs, self.blocks
        return out

    def add_whitened(self, A: np.ndarray, n_obs: int) -> None:
        if A.ndim != 2 or A.shape[1] != self.d + 1 or not np.all(np.isfinite(A)):
            raise SpecificationError("whitened block", f"finite rows of width {self.d + 1} required")
        self.R = _normalize(np.linalg.qr(np.vstack([self.R, A]), mode="r")[: self.d + 1])
        self.n_obs += n_obs
        self.blocks += 1

    def add_block(self, block: EvidenceBlock) -> None:
        if block.d != self.d:
            raise SpecificationError("block", f"dictionary dimension {block.d} != {self.d}")
        self.add_whitened(whiten_block(block), block.n)

    def merge(self, other: "SquareRootState") -> "SquareRootState":
        if other.d != self.d:
            raise SpecificationError("merge", "dictionary dimension mismatch")
        out = self.copy()
        out.R = _normalize(np.linalg.qr(np.vstack([self.R, other.R]), mode="r")[: self.d + 1])
        out.n_obs += other.n_obs
        out.blocks += other.blocks
        return out

    def information(self):
        """(W, c, q) reconstructed from R (floating point)."""
        M = self.R.T @ self.R
        d = self.d
        return M[:d, :d], M[:d, d], float(M[d, d])

    def nbytes(self) -> int:
        return int(self.R.nbytes)

    def estimate(self, a, L=None, *, rank_rtol: float = 1e-12, ident_tol: float = 1e-9,
                 nonident_tol: float = 1e-6) -> NumericalEstimate:
        """GLS estimate of a^T theta for xi = L theta from the square root of G.

        Numerical rank: singular values of B = R11 L above rank_rtol * s_max * max(B.shape).
        a is treated as in range(G) if its relative residual outside the numerical row
        space is <= ident_tol, as outside if >= nonident_tol, and unresolved in between.
        """
        d = self.d
        L = np.eye(d) if L is None else _f(L)
        a = np.array([float(v) for v in a], dtype=np.float64)
        if L.shape[0] != d or a.shape != (L.shape[1],):
            raise SpecificationError("estimate", "shape mismatch")
        R11, r12 = self.R[:d, :d], self.R[:d, d]
        B = R11 @ L
        U, s, Vt = np.linalg.svd(B, full_matrices=False)
        s_max = float(s[0]) if s.size else 0.0
        tol = rank_rtol * s_max * max(B.shape)
        r = int(np.sum(s > tol)) if s_max > 0 else 0
        claim = f"{CLAIM}(rank_rtol={rank_rtol},ident_tol={ident_tol},nonident_tol={nonident_tol})"
        a_norm = float(np.linalg.norm(a))
        if a_norm == 0.0:
            return NumericalEstimate(NumericalStatus.IDENTIFIABLE_WITHIN_TOLERANCE, 0.0, 0.0, r, float("nan"), 0.0, claim)
        Vr = Vt[:r].T
        coeff = Vr.T @ a
        resid = float(np.linalg.norm(a - Vr @ coeff)) / a_norm
        cond = s_max / float(s[r - 1]) if r else float("inf")
        if resid >= nonident_tol:
            return NumericalEstimate(NumericalStatus.NONIDENTIFIABLE_WITHIN_TOLERANCE, None, None, r, cond, resid, claim)
        if resid > ident_tol:
            return NumericalEstimate(NumericalStatus.ILL_CONDITIONED_UNRESOLVED, None, None, r, cond, resid, claim)
        # theta_hat = V_r diag(1/s) U_r^T r12 (least squares on R11 L theta ~ r12); a^T theta_hat does
        # not depend on null-space components when a is in range(G). Forming G^+ a and then
        # multiplying by B would cancel catastrophically; this form never squares 1/s.
        estimate = float(coeff @ ((U[:, :r].T @ r12) / s[:r]))
        variance = float(np.sum((coeff / s[:r]) ** 2))
        return NumericalEstimate(NumericalStatus.IDENTIFIABLE_WITHIN_TOLERANCE, estimate, variance, r, cond, resid, claim)


def normal_equations_estimate(blocks, a) -> tuple[float, float]:
    """Control: form W and c explicitly in float64 and solve W x = a (condition number squared)."""
    d = blocks[0].d
    W = np.zeros((d, d))
    c = np.zeros(d)
    for b in blocks:
        A = whiten_block(b)
        W += A[:, :d].T @ A[:, :d]
        c += A[:, :d].T @ A[:, d]
    a = np.array([float(v) for v in a])
    lam = np.linalg.solve(W, a)
    return float(lam @ c), float(lam @ a)
