"""Retrospective revisability, discarded-energy bounds and quantization.

Exact recovery. From retained s = P z, the historical query a^T z is recoverable for all
z iff a = P^T u for some u; then a^T z = u^T P z. Otherwise there is v with P v = 0 and
a^T v != 0, and the histories z and z + v share every retained value while their
answers differ. That holds for ANY reconstruction function, linear or not, because it
sees the same input for both histories.

Discarded energy. For an orthogonal projector P_R with r_a = (I - P_R) a and
r_z = (I - P_R) z:  (a^T z - a^T P_R z)^2 = (r_a^T r_z)^2 <= (r_z^T r_z)(r_a^T r_a).
The Euclidean form is used; a supremum-norm substitute is wrong (see the controls).

Quantization. Stored coordinates with deterministic errors |e_i| <= Delta_i / 2 give
|u^T s_hat - u^T s| <= (1/2) sum_i |u_i| Delta_i. Quantized coefficients u_hat add
(1/2) sum_i delta_i |s_hat_i|, computed from the stored values. Saturation is refused.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import floor

from .contracts import Disposition, positive
from .exact import (ONE, ZERO, Mat, SpecificationError, Vec, as_mat, as_vec, dot, identity,
                    is_symmetric, is_zero_vec, mat_sub, matmul, matvec, nullspace, solve,
                    solve_pd, transpose, vec_add, vec_scale, vec_sub)
from .resources import Meter, meter_or_default


@dataclass(frozen=True)
class RecoveryResult:
    disposition: Disposition
    coefficients: Vec | None = None
    history_a: Vec | None = None
    history_b: Vec | None = None
    retained_a: Vec | None = None
    retained_b: Vec | None = None
    answer_a: Fraction | None = None
    answer_b: Fraction | None = None


def historical_query(P, a, meter: Meter | None = None) -> RecoveryResult:
    """EXACT_REVISION with u (P^T u = a), or UNSUPPORTED_UNCERTIFIED with a collision pair."""
    meter = meter_or_default(meter)
    P = as_mat(P, "P")
    a = as_vec(a, "query", length=len(P[0]))
    u = solve(transpose(P), a, meter)
    if u is not None:
        return RecoveryResult(Disposition.EXACT_REVISION, coefficients=u)
    for v in nullspace(P, meter):
        if dot(a, v, meter) != 0:
            z1 = tuple(ZERO for _ in a)
            z2 = tuple(v)
            return RecoveryResult(Disposition.UNSUPPORTED_UNCERTIFIED, None, z1, z2,
                                  matvec(P, z1, meter), matvec(P, z2, meter), dot(a, z1, meter), dot(a, z2, meter))
    raise AssertionError("internal: query outside the row space without a nullspace witness")


def statistics_collision(X: Mat, Sigma: Mat, new_column: Vec, meter: Meter | None = None) -> RecoveryResult:
    """Two histories with identical (X^T Sigma^{-1} z, z^T Sigma^{-1} z) but different
    new_column^T Sigma^{-1} z, i.e. different answers under an out-of-span future model.

    With v such that X^T Sigma^{-1} v = 0 and x'^T Sigma^{-1} v != 0, use z = -v/2 and z = +v/2:
    h is 0 for both and q = v^T Sigma^{-1} v / 4 for both.
    """
    meter = meter_or_default(meter)
    X = as_mat(X, "design")
    x = as_vec(new_column, "new_column", length=len(X))
    Sinv_rows = transpose(tuple(solve_pd(Sigma, col, meter) for col in transpose(X)))  # Sigma^{-1} X
    A = transpose(Sinv_rows)  # X^T Sigma^{-1}  (p x n)
    sx = solve_pd(Sigma, x, meter)  # Sigma^{-1} x'
    u = solve(transpose(A), sx, meter)
    if u is not None:
        return RecoveryResult(Disposition.EXACT_REVISION, coefficients=u)
    for v in nullspace(A, meter):
        if dot(sx, v, meter) != 0:
            z1 = vec_scale(v, Fraction(-1, 2))
            z2 = vec_scale(v, Fraction(1, 2))
            stats = lambda z: matvec(A, z, meter) + (dot(z, solve_pd(Sigma, z, meter), meter),)
            return RecoveryResult(Disposition.UNSUPPORTED_UNCERTIFIED, None, z1, z2, stats(z1), stats(z2),
                                  dot(sx, z1, meter), dot(sx, z2, meter))
    raise AssertionError("internal: no collision for an out-of-span column")


def validate_projector(PR: Mat) -> Mat:
    PR = as_mat(PR, "projector")
    if not is_symmetric(PR) or matmul(PR, PR) != PR:
        raise SpecificationError("projector", "must be exactly symmetric and idempotent")
    return PR


def discarded_energy_bound_sq(PR: Mat, a: Vec, energy_sq: Fraction, meter: Meter | None = None) -> Fraction:
    """Squared bound E^2 (r_a^T r_a) on (a^T z - a^T P_R z)^2, given certified r_z^T r_z <= E^2."""
    PR = validate_projector(PR)
    a = as_vec(a, "a", length=len(PR))
    if Fraction(energy_sq) < 0:
        raise SpecificationError("energy_sq", "must be nonnegative")
    r_a = vec_sub(a, matvec(PR, a, meter))
    return Fraction(energy_sq) * dot(r_a, r_a, meter)


def discarded_energy_terms(PR: Mat, a: Vec, z: Vec, meter: Meter | None = None) -> dict:
    """Exact quantities for the Euclidean inequality and the (wrong) supremum-norm substitute."""
    PR = validate_projector(PR)
    a = as_vec(a, "a", length=len(PR))
    z = as_vec(z, "z", length=len(PR))
    r_a = vec_sub(a, matvec(PR, a, meter))
    r_z = vec_sub(z, matvec(PR, z, meter))
    err = dot(a, z, meter) - dot(a, matvec(PR, z, meter), meter)
    return {"error": err, "error_sq": err * err, "r_z_sq": dot(r_z, r_z, meter), "r_a_sq": dot(r_a, r_a, meter),
            "euclidean_bound_sq": dot(r_z, r_z, meter) * dot(r_a, r_a, meter),
            "sup_norm_product": max(abs(x) for x in r_a) * max(abs(x) for x in r_z)}


@dataclass(frozen=True)
class UniformQuantizer:
    """Codes in [lo_code, hi_code]; value = code * step. Round to nearest (ties away from zero)."""
    step: Fraction
    lo_code: int
    hi_code: int

    def __post_init__(self):
        object.__setattr__(self, "step", positive(self.step, "quantizer.step"))
        if type(self.lo_code) is not int or type(self.hi_code) is not int or self.lo_code > self.hi_code:
            raise SpecificationError("quantizer.codes", "integer lo_code <= hi_code")

    def canonical(self) -> str:
        return f"Quantizer({self.step},{self.lo_code},{self.hi_code})"


@dataclass(frozen=True)
class QuantizedVector:
    disposition: Disposition
    codes: tuple = ()
    values: Vec = ()
    errors: Vec = ()
    overflow_index: int | None = None


def quantize(values: Vec, quantizer: UniformQuantizer) -> QuantizedVector:
    """Exact deterministic rounding; OVERFLOW (no silent saturation) outside the code range."""
    values = as_vec(values, "values")
    codes, out, errs = [], [], []
    for i, v in enumerate(values):
        x = v / quantizer.step
        code = floor(x + Fraction(1, 2)) if x >= 0 else -floor(-x + Fraction(1, 2))
        if not quantizer.lo_code <= code <= quantizer.hi_code:
            return QuantizedVector(Disposition.OVERFLOW, overflow_index=i)
        qv = code * quantizer.step
        e = qv - v
        assert abs(e) <= quantizer.step / 2
        codes.append(code)
        out.append(qv)
        errs.append(e)
    return QuantizedVector(Disposition.EXACT_REVISION, tuple(codes), tuple(out), tuple(errs))


def quantization_bound(u: Vec, steps: Vec) -> Fraction:
    """B_quant = (1/2) sum_i |u_i| Delta_i for stored coordinates with |error_i| <= Delta_i / 2."""
    if len(u) != len(steps) or any(s < 0 for s in steps):
        raise SpecificationError("steps", "one nonnegative step per stored coordinate")
    return sum((abs(ui) * si for ui, si in zip(u, steps)), ZERO) / 2


def coefficient_quantization_bound(coefficient_steps: Vec, stored: Vec) -> Fraction:
    """(1/2) sum_i delta_i |s_hat_i| for quantized estimator coefficients, from the stored values."""
    if len(coefficient_steps) != len(stored) or any(s < 0 for s in coefficient_steps):
        raise SpecificationError("coefficient_steps", "one nonnegative step per coefficient")
    return sum((d * abs(s) for d, s in zip(coefficient_steps, stored)), ZERO) / 2


def basis_quantization_bound(u: Vec, basis_steps: Mat, z_abs_bound: Fraction) -> Fraction:
    """(1/2) sum_i |u_i| sum_j delta_ij * z_max when P itself is quantized and the estimator was
    designed for the nominal P. Needs a declared bound ||z||_inf <= z_max."""
    if Fraction(z_abs_bound) < 0:
        raise SpecificationError("z_abs_bound", "nonnegative")
    return sum((abs(ui) * sum(row, ZERO) for ui, row in zip(u, basis_steps)), ZERO) * Fraction(z_abs_bound) / 2


@dataclass(frozen=True)
class RevisionAssessment:
    disposition: Disposition
    reason: str
    payload: tuple = ()


def assess_revision(*, dictionary_dim: int, new_model_map: Mat | None = None,
                    new_feature_coords: Vec | None = None, raw_retained: bool = False,
                    approx_bound_sq: Fraction | None = None, forward_only: bool = False,
                    identifiable: bool | None = None) -> RevisionAssessment:
    """Classify a requested retrospective revision into exactly one supported disposition.

    * a model expressible in the retained dictionary (map L of shape d x p'):  EXACT_REVISION,
      or UNIDENTIFIABLE when the revised target is not identifiable from the retained state;
    * a feature outside the dictionary: REPLAY_REQUIRED when raw evidence is retained,
      APPROXIMATE_REVISION with a certified squared error bound, FORWARD_ONLY_EXTENSION when
      only future evidence will carry it, otherwise UNSUPPORTED_UNCERTIFIED.
    New directions enrolled forward-only never recover discarded history.
    """
    if new_model_map is not None:
        L = as_mat(new_model_map, "model map")
        if len(L) != dictionary_dim:
            return RevisionAssessment(Disposition.UNSUPPORTED_UNCERTIFIED, "model map rows must equal the dictionary dimension")
        if identifiable is False:
            return RevisionAssessment(Disposition.UNIDENTIFIABLE, "revised target not identifiable from retained statistics")
        return RevisionAssessment(Disposition.EXACT_REVISION, "G = L^T W L and h = L^T c from the retained dictionary state")
    if new_feature_coords is None:
        return RevisionAssessment(Disposition.UNSUPPORTED_UNCERTIFIED, "no revision requested")
    if raw_retained:
        return RevisionAssessment(Disposition.REPLAY_REQUIRED, "feature outside the dictionary; raw evidence retained")
    if approx_bound_sq is not None:
        return RevisionAssessment(Disposition.APPROXIMATE_REVISION, "certified discarded-energy bound", (("error_bound_sq", Fraction(approx_bound_sq)),))
    if forward_only:
        return RevisionAssessment(Disposition.FORWARD_ONLY_EXTENSION, "enrolled for future evidence only; history carries no information on it")
    return RevisionAssessment(Disposition.UNSUPPORTED_UNCERTIFIED, "feature outside the retained dictionary and no raw evidence")
