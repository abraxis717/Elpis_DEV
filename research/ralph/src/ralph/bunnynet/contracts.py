"""Typed BunnyNet contracts: dispositions, declared models and declared bounds.

Each disposition names exactly one kind of outcome. In particular:

* a certified NONIDENTIFIABLE result carries a nullspace witness;
* SEARCH_UNRESOLVED means a bounded search ended without a conclusion;
* RESOURCE_EXHAUSTED means a declared resource bound was reached;
* INVALID_SPECIFICATION means the declared model itself is malformed.

None of these is ever reported as one of the others, and no single "confidence"
number is formed from them.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .exact import (Mat, SpecificationError, as_mat, as_vec, canonical, is_symmetric,
                    is_positive_definite, q, shape)
from .resources import Meter


class Disposition(str, Enum):
    # Identifiability and estimator search
    IDENTIFIABLE_CERTIFIED = "IDENTIFIABLE_CERTIFIED"
    NONIDENTIFIABLE_CERTIFIED = "NONIDENTIFIABLE_CERTIFIED"
    SEARCH_UNRESOLVED = "SEARCH_UNRESOLVED"
    INVALID_SPECIFICATION = "INVALID_SPECIFICATION"
    RESOURCE_EXHAUSTED = "RESOURCE_EXHAUSTED"
    # Feasibility of declared obligations
    FEASIBLE_CERTIFIED = "FEASIBLE_CERTIFIED"
    INFEASIBLE_CERTIFIED = "INFEASIBLE_CERTIFIED"
    # Inference admission
    ADMITTED = "ADMITTED"
    NOT_ADMITTED = "NOT_ADMITTED"
    UNCERTIFIED_EVIDENCE = "UNCERTIFIED_EVIDENCE"
    UNSUPPORTED_ASSUMPTION = "UNSUPPORTED_ASSUMPTION"
    # Retrospective revision
    EXACT_REVISION = "EXACT_REVISION"
    APPROXIMATE_REVISION = "APPROXIMATE_REVISION"
    REPLAY_REQUIRED = "REPLAY_REQUIRED"
    FORWARD_ONLY_EXTENSION = "FORWARD_ONLY_EXTENSION"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"
    UNSUPPORTED_UNCERTIFIED = "UNSUPPORTED_UNCERTIFIED"
    # Transactions and representation
    COMMITTED = "COMMITTED"
    REJECTED_STRUCTURAL = "REJECTED_STRUCTURAL"
    REJECTED_STALE = "REJECTED_STALE"
    REJECTED_CERTIFICATE = "REJECTED_CERTIFICATE"
    UNSUPPORTED_CORRELATION = "UNSUPPORTED_CORRELATION"
    OVERFLOW = "OVERFLOW"


# Assumption tokens. A caller declares them; BunnyNet records them in every
# certificate and refuses claims whose required tokens are absent.
LINEAR_MODEL = "LINEAR_MODEL"
KNOWN_COVARIANCE = "KNOWN_COVARIANCE"
ZERO_MEAN_NOISE = "ZERO_MEAN_NOISE"
GAUSSIAN_NOISE = "GAUSSIAN_NOISE"
INDEPENDENT_BLOCKS = "INDEPENDENT_BLOCKS"
BOUNDED_SYSTEMATIC_PERTURBATION = "BOUNDED_SYSTEMATIC_PERTURBATION"
NO_SYSTEMATIC_PERTURBATION = "NO_SYSTEMATIC_PERTURBATION"
FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY = "FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY"
KNOWN_ASSUMPTIONS = frozenset({
    LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, GAUSSIAN_NOISE, INDEPENDENT_BLOCKS,
    BOUNDED_SYSTEMATIC_PERTURBATION, NO_SYSTEMATIC_PERTURBATION,
    FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY,
})
BASE_ASSUMPTIONS = frozenset({LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE})


def assumptions(*tokens: str) -> frozenset:
    out = frozenset(tokens)
    unknown = out - KNOWN_ASSUMPTIONS
    if unknown:
        raise SpecificationError("assumptions", f"unknown tokens {sorted(unknown)}")
    return out


def nonnegative(x, field: str) -> Fraction:
    v = q(x, field)
    if v < 0:
        raise SpecificationError(field, "must be nonnegative")
    return v


def positive(x, field: str) -> Fraction:
    v = q(x, field)
    if v <= 0:
        raise SpecificationError(field, "must be positive")
    return v


def validate_covariance(S: Mat, field: str = "covariance", meter: Meter | None = None) -> Mat:
    if not is_symmetric(S):
        raise SpecificationError(field, "covariance must be exactly symmetric")
    if not is_positive_definite(S, meter):
        raise SpecificationError(field, "covariance must be positive definite (no regularization is applied)")
    return S


@dataclass(frozen=True)
class LinearModel:
    """z = X theta + eps (+ eta), eps zero-mean with known positive-definite covariance."""

    design: Mat
    covariance: Mat

    def __post_init__(self):
        X = as_mat(self.design, "design")
        n, _ = shape(X)
        S = as_mat(self.covariance, "covariance", shape=(n, n))
        validate_covariance(S)
        object.__setattr__(self, "design", X)
        object.__setattr__(self, "covariance", S)

    @property
    def n(self) -> int:
        return len(self.design)

    @property
    def p(self) -> int:
        return len(self.design[0])

    def canonical(self) -> str:
        return "LinearModel" + canonical((self.design, self.covariance))


def target_vector(a, p: int, field: str = "target"):
    return as_vec(a, field, length=p)


@dataclass(frozen=True)
class BiasModel:
    """Systematic perturbation eta = directions @ c with ||c||_inf <= radius.

    ``directions`` is the systematic-bias direction matrix (named G_b in the
    specification), never the sufficient-state Gram matrix. ``justification``
    records where the bound comes from; an empty justification is refused, so a
    bound cannot be introduced anonymously to make an admission pass.
    """

    directions: Mat
    radius: Fraction
    justification: str

    def __post_init__(self):
        object.__setattr__(self, "directions", as_mat(self.directions, "bias.directions"))
        object.__setattr__(self, "radius", nonnegative(self.radius, "bias.radius"))
        if not isinstance(self.justification, str) or not self.justification.strip():
            raise SpecificationError("bias.justification", "a declared bias bound needs a justification")

    def canonical(self) -> str:
        return "BiasModel" + canonical((self.directions, self.radius, self.justification))


@dataclass(frozen=True)
class NuisanceUncertainty:
    """H = H_nominal + Delta_H with ||Delta_H||_op <= operator_bound and ||beta||_2 <= magnitude_bound."""

    operator_bound: Fraction
    magnitude_bound: Fraction
    justification: str

    def __post_init__(self):
        object.__setattr__(self, "operator_bound", nonnegative(self.operator_bound, "nuisance.operator_bound"))
        object.__setattr__(self, "magnitude_bound", nonnegative(self.magnitude_bound, "nuisance.magnitude_bound"))
        if not isinstance(self.justification, str) or not self.justification.strip():
            raise SpecificationError("nuisance.justification", "a declared nuisance bound needs a justification")

    def canonical(self) -> str:
        return "NuisanceUncertainty" + canonical((self.operator_bound, self.magnitude_bound, self.justification))


@dataclass(frozen=True)
class Outcome:
    """A typed result: a disposition, the obligation that decided it, and exact details."""

    disposition: Disposition
    obligation: str = ""
    details: tuple = ()

    @property
    def ok(self) -> bool:
        return self.disposition in (Disposition.IDENTIFIABLE_CERTIFIED, Disposition.FEASIBLE_CERTIFIED,
                                    Disposition.ADMITTED, Disposition.EXACT_REVISION,
                                    Disposition.APPROXIMATE_REVISION, Disposition.COMMITTED)

    def detail(self, key, default=None):
        for k, v in self.details:
            if k == key:
                return v
        return default
