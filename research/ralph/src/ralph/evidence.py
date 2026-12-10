"""Evidence candidates and evidence sources for the RALPH controller (R9D).

A Candidate is a declared acquisition: which source and BunnyNet partition it belongs to,
its design rows in dictionary coordinates, its noise covariance, its provenance (clean or
with declared bias bounds), its cost and its declared success probability. The success
probability is the explicit action-outcome model used by planning: the acquisition returns
evidence with probability ``success`` and nothing otherwise. It is a declaration, not a
measurement; values computed from it are model-relative.

An evidence source returns observations for a candidate, or None when the acquisition
fails. ``SyntheticLinearWorld`` is a deterministic synthetic source for qualification only:
z = D xi + eta + eps with a fixed true xi, declared systematic perturbations eta and fixed
noise draws eps. It is not an evaluation bank and makes no empirical claim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from .bunnynet.contracts import validate_covariance
from .bunnynet.exact import ONE, ZERO, Mat, SpecificationError, Vec, as_mat, as_vec, canonical, matvec, q, vec_add
from .bunnynet.provenance import BlockProvenance
from .bunnynet.sufficient_state import EvidenceBlock


@dataclass(frozen=True)
class Candidate:
    cid: str
    source: str
    partition: str
    design: Mat
    covariance: Mat
    cost: Fraction
    provenance: BlockProvenance
    success: Fraction = ONE

    def __post_init__(self):
        for name in ("cid", "source", "partition"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise SpecificationError(f"candidate.{name}", "non-empty str")
        X = as_mat(self.design, f"candidate {self.cid}.design")
        object.__setattr__(self, "design", X)
        object.__setattr__(self, "covariance", validate_covariance(
            as_mat(self.covariance, f"candidate {self.cid}.covariance", shape=(len(X), len(X)))))
        cost = q(self.cost, f"candidate {self.cid}.cost")
        if cost < 0:
            raise SpecificationError(f"candidate {self.cid}.cost", "nonnegative")
        object.__setattr__(self, "cost", cost)
        p = q(self.success, f"candidate {self.cid}.success")
        if not ZERO < p <= ONE:
            raise SpecificationError(f"candidate {self.cid}.success", "must lie in (0, 1]")
        object.__setattr__(self, "success", p)
        if not isinstance(self.provenance, BlockProvenance):
            raise SpecificationError(f"candidate {self.cid}.provenance", "BlockProvenance required")

    @property
    def block_id(self) -> str:
        return f"acq:{self.cid}"

    @property
    def n(self) -> int:
        return len(self.design)

    def block(self, observations) -> EvidenceBlock:
        return EvidenceBlock(self.block_id, self.source, self.design, self.covariance,
                             as_vec(observations, f"candidate {self.cid}.observations", length=self.n))

    def placeholder(self) -> EvidenceBlock:
        """Design-only block for planning; its observed values are never read by planning."""
        return self.block((ZERO,) * self.n)

    def canonical(self) -> str:
        return "Candidate" + canonical((self.cid, self.source, self.partition, self.design, self.covariance,
                                        self.cost, self.provenance, self.success))


@dataclass(frozen=True)
class SyntheticLinearWorld:
    """Deterministic synthetic evidence: z = D xi + systematic[cid] + noise[cid]; failures return None."""

    xi: Vec
    systematic: tuple = ()  # ((cid, eta), ...)
    noise: tuple = ()  # ((cid, eps), ...)
    failures: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        object.__setattr__(self, "xi", as_vec(self.xi, "world.xi"))
        object.__setattr__(self, "systematic", tuple((c, as_vec(v, f"world.systematic[{c}]")) for c, v in self.systematic))
        object.__setattr__(self, "noise", tuple((c, as_vec(v, f"world.noise[{c}]")) for c, v in self.noise))
        object.__setattr__(self, "failures", frozenset(self.failures))

    def truth(self, a: Vec) -> Fraction:
        """tau = a^T xi under the identity model; for synthetic checks only."""
        a = as_vec(a, "target", length=len(self.xi))
        return sum((x * y for x, y in zip(a, self.xi)), ZERO)

    def acquire(self, candidate: Candidate):
        if candidate.cid in self.failures:
            return None
        z = matvec(candidate.design, self.xi)
        for extra in (dict(self.systematic).get(candidate.cid), dict(self.noise).get(candidate.cid)):
            if extra is not None:
                if len(extra) != candidate.n:
                    raise SpecificationError(f"world[{candidate.cid}]", "perturbation length must match the design rows")
                z = vec_add(z, extra)
        return z
