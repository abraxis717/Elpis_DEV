"""Finite-family coverage contracts (R10B).

A finite family is a set of candidate estimators of one target, each computed on its own BunnyNet
evidence state, with miscoverage allocations alpha_j fixed before the data look. By the union bound,

    P(the interval of some member j misses) <= sum_j alpha_j <= alpha_total,

provided every member's interval is valid under that member's own assumptions (Chebyshev,
k_j^2 = 1 / alpha_j). Any one member may therefore be selected after the data look (selection
semantics ``DATA_DEPENDENT_ONE_MEMBER``) and its interval keeps miscoverage alpha_total,
*conditional on the validity of the selected member*. Whether the selected member is valid is a
separate question (for example a revocation decided by a test with its own budget delta); it is
not answered by this contract.

The infinite schedule alpha_t = 6 alpha / (pi_up^2 t^2) (``UNION_SCHEDULE``) is one allocation of
this kind that needs no fixed family size. Its later looks get small allocations. Both are kept.

The contract binds the total budget, every member's identity (name, the digest of the BunnyNet state
its estimator is computed on and the transitions that derive it from the base state), the base
state (the evidence authority), the declared assumptions, model, target and tolerance, every
allocation with its status, the selection semantics, the observation scope, the allocation rule and
the verifier version. BunnyNet checks, at every ``FINITE_FAMILY`` admission and again when the answer
is committed: the contract is internally valid (``violations``), the query is the contract's, the live
state is the selected member's state, the declared assumptions include the contract's, and the
verifier version matches.

Checked by replay when the base state is available (``family.verify_family``): the members are
derived from the declared base state by the recorded transitions, and the allocations are exactly
the declared rule's output on the members' design quantities with the recorded rule inputs. That
detects allocations moved after the data look and members taken from another evidence authority.
Not machine-checked (declared, procedural): that the rule inputs themselves (priority, weights) were
fixed before the data look, and that missingness is not informative about the values. An honest
declaration of a data-dependent allocation is refused (``OBSERVATION_SCOPES``).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .exact import ONE, ZERO, SpecificationError, canonical, digest, q

SELECTIONS = ("DATA_DEPENDENT_ONE_MEMBER",)
OBSERVATION_SCOPES = ("ALLOCATION_FIXED_BEFORE_THE_DATA_LOOK",)
ALLOCATED = "ALLOCATED"
ZERO_VARIANCE = "ZERO_VARIANCE_EXACT"


@dataclass(frozen=True)
class FamilyMember:
    name: str
    state_digest: str
    alpha: Fraction
    transitions: tuple = ()  # canonical texts of the transitions applied to the base state
    status: str = ALLOCATED  # ALLOCATED, ZERO_VARIANCE_EXACT, or the reason the member is excluded

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise SpecificationError("family.member.name", "non-empty str")
        if not isinstance(self.state_digest, str) or len(self.state_digest) != 64:
            raise SpecificationError("family.member.state_digest", "sha256 hex digest")
        object.__setattr__(self, "alpha", q(self.alpha, "family.member.alpha"))
        object.__setattr__(self, "transitions", tuple(str(t) for t in self.transitions))
        if not isinstance(self.status, str) or not self.status:
            raise SpecificationError("family.member.status", "non-empty str")

    def canonical(self) -> str:
        return "FamilyMember" + canonical((self.name, self.state_digest, self.alpha, self.transitions, self.status))


@dataclass(frozen=True)
class FamilyContract:
    alpha_total: Fraction
    base_digest: str
    model: str
    target: tuple
    u_max: Fraction
    assumptions: tuple
    members: tuple
    selection: str
    observation_scope: str
    allocation_rule: str
    verifier_version: str
    rule_inputs: tuple = ()  # ((key, value), ...): the declared inputs of the allocation rule, for replay

    def __post_init__(self):
        object.__setattr__(self, "alpha_total", q(self.alpha_total, "family.alpha_total"))
        object.__setattr__(self, "u_max", q(self.u_max, "family.u_max"))
        object.__setattr__(self, "target", tuple(q(x, "family.target") for x in self.target))
        object.__setattr__(self, "assumptions", tuple(sorted(str(a) for a in self.assumptions)))
        if any(not isinstance(m, FamilyMember) for m in self.members):
            raise SpecificationError("family.members", "FamilyMember objects required")
        object.__setattr__(self, "members", tuple(self.members))
        object.__setattr__(self, "rule_inputs", tuple(self.rule_inputs))

    def canonical(self) -> str:
        return "FamilyContract" + canonical((self.alpha_total, self.base_digest, self.model, self.target, self.u_max,
                                             self.assumptions, self.members, self.selection, self.observation_scope,
                                             self.allocation_rule, self.verifier_version, self.rule_inputs))

    def digest(self) -> str:
        return digest(self)

    def member(self, name: str) -> FamilyMember | None:
        return next((m for m in self.members if m.name == name), None)

    @property
    def allocated(self) -> Fraction:
        return sum((m.alpha for m in self.members), ZERO)

    def violations(self) -> tuple:
        """Internal validity: exact budget, allocations in [0, 1), unique names and digests, known semantics."""
        out = []
        if not ZERO < self.alpha_total < ONE:
            out.append("alpha_total must lie in (0, 1)")
        if not self.members:
            out.append("a family needs at least one member")
        if self.allocated > self.alpha_total:
            out.append(f"allocations sum to {self.allocated} > alpha_total {self.alpha_total}")
        for m in self.members:
            if not ZERO <= m.alpha < ONE:
                out.append(f"member {m.name}: allocation {m.alpha} outside [0, 1)")
            if m.alpha > 0 and m.status != ALLOCATED:
                out.append(f"member {m.name}: positive allocation with status {m.status}")
            if m.status == ALLOCATED and m.alpha == 0:
                out.append(f"member {m.name}: ALLOCATED with a zero allocation")
        names = [m.name for m in self.members]
        if len(set(names)) != len(names):
            out.append("member names must be unique")
        states = [m.state_digest for m in self.members]
        if len(set(states)) != len(states):
            out.append("two members share one evidence state (one estimator counted twice)")
        if self.selection not in SELECTIONS:
            out.append(f"unknown selection semantics {self.selection!r}")
        if self.observation_scope not in OBSERVATION_SCOPES:
            out.append(f"unknown observation scope {self.observation_scope!r}")
        if not isinstance(self.base_digest, str) or len(self.base_digest) != 64:
            out.append("base_digest must be a sha256 hex digest")
        return tuple(out)

    def binding_violations(self, member: str, *, state_digest: str, assumptions, model: str, target, u_max,
                           verifier_version: str) -> tuple:
        """The query and the live state against the contract (checked by BunnyNet at admission)."""
        out = []
        m = self.member(member)
        if m is None:
            out.append(f"member {member!r} is not in the family")
        elif m.state_digest != state_digest:
            out.append("the live state is not the member's evidence state "
                       "(stale, or evaluated against a different evidence authority)")
        if (model, tuple(target), Fraction(u_max)) != (self.model, self.target, self.u_max):
            out.append("the query's model, target or tolerance differs from the contract's")
        if not set(self.assumptions) <= set(assumptions):
            out.append("the state's declared assumptions do not include the contract's")
        if self.verifier_version != verifier_version:
            out.append(f"contract issued for verifier {self.verifier_version!r}, not {verifier_version!r}")
        return tuple(out)


__all__ = ["ALLOCATED", "FamilyContract", "FamilyMember", "OBSERVATION_SCOPES", "SELECTIONS", "ZERO_VARIANCE"]
