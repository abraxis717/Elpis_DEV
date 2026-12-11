"""Finite-family construction and allocation from design quantities only (R10B).

``build_family`` derives each member's evidence state from a base state through BunnyNet's own pure
structural governor, reads the member's design quantities (identifiability, V, bias terms) through
the epistemic governor and discards the estimate, computes allocations by a declared rule, and
returns a ``FamilyContract`` with one record per member, including excluded ones and why.

Admission geometry (Chebyshev, rational bias B_j, variance V_j, tolerance U):

    U_j = B_j + sqrt(V_j / alpha_j) <= U   <=>   U - B_j > 0  and  alpha_j >= V_j / (U - B_j)^2.

``required_alpha`` returns that bound exactly when B_j is rational. With square-root bias terms it
uses a certified rational upper bound of B_j, so the returned allocation is sufficient (not minimal)
and is labelled inexact. This is the condition for this Chebyshev union-allocation construction; it
is not claimed to be necessary for coverage in general. The admission itself is always re-decided
exactly by BunnyNet; nothing here is trusted by the verifier.

Separately handled: zero variance (the interval is the bias bound; no allocation needed),
bias at or above the tolerance, unidentifiable members, unsupported assumptions or uncertified
evidence, members whose required allocation is 1 or more, resource exhaustion, and refused transitions.

Rules (``RULES``): ``INFINITE_SCHEDULE`` (alpha_j = 6 alpha / (pi_up^2 j^2) by declared position,
as the union schedule), ``EQUAL``, ``GEOMETRY`` (required allocations in declared priority order
while the budget lasts, then scaled up to the budget), ``UTILITY`` (the subset maximizing declared
weights whose required allocations fit, then scaled up) and ``SINGLE`` (the whole budget to one
named member). Every rule reads designs and declarations only.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from .contracts import Disposition
from .exact import ONE, ZERO, SpecificationError, q
from .family_contract import (ALLOCATED, OBSERVATION_SCOPES, SELECTIONS, ZERO_VARIANCE, FamilyContract,
                              FamilyMember)
from .governor import AdmissionQuery, BunnyNetState, EpistemicGovernor, Rejection, StructuralGovernor
from .resources import Meter, ResourceExhausted
from .sufficient_state import UnsupportedCorrelation
from .uncertainty import PI_SQUARED_UPPER, CoverageSpec, sqrt_interval
from .verification import VERIFIER_VERSION

D = Disposition
RULES = ("INFINITE_SCHEDULE", "EQUAL", "GEOMETRY", "UTILITY", "SINGLE")
OK = "OK"
_PROBE = CoverageSpec("CHEBYSHEV", Fraction(1, 2))  # any valid coverage: only design quantities are read


@dataclass(frozen=True)
class MemberDesign:
    """Design-level facts of one member. Deliberately carries no estimate."""

    name: str
    transitions: tuple
    state_digest: str
    status: str  # OK, ZERO_VARIANCE_EXACT, or the exclusion reason
    variance: Fraction | None = None
    bias_rational: Fraction | None = None
    bias_sqrt_terms: tuple = ()
    required: Fraction | None = None  # sufficient allocation for admission at the tolerance
    required_exact: bool = True
    detail: str = ""


def required_alpha(variance, bias_rational, sqrt_terms, u_max) -> tuple:
    """(status, required allocation or None, exact?) for the Chebyshev construction."""
    V, B, U = q(variance), q(bias_rational), q(u_max)
    terms = tuple(q(s) for s in sqrt_terms if s != 0)
    if V < 0 or B < 0:
        raise SpecificationError("required_alpha", "variance and bias must be nonnegative")
    lo = hi = B
    for s in terms:
        a, b = sqrt_interval(s, 64)
        lo, hi = lo + a, hi + b
    if U - lo < 0:
        return "BIAS_EXCEEDS_TOLERANCE", None, not terms
    if V == 0:
        return (ZERO_VARIANCE, ZERO, True) if U - hi >= 0 else ("BIAS_BOUND_UNRESOLVED", None, False)
    if U - lo == 0:
        return "BIAS_EXCEEDS_TOLERANCE", None, not terms
    if U - hi <= 0:
        return "BIAS_BOUND_UNRESOLVED", None, False
    need = V / ((U - hi) * (U - hi))
    if need >= ONE:
        return "INADMISSIBLE_AT_ANY_ALLOCATION", need, not terms
    return OK, need, not terms


def _refused_digest(name: str, reason: str) -> str:
    return hashlib.sha256(f"REFUSED_MEMBER:{name}:{reason}".encode()).hexdigest()


def member_designs(state: BunnyNetState, members, *, model: str, target, u_max) -> tuple:
    """``members``: ((name, transitions), ...). Pure: the base state is not changed."""
    structural, epistemic = StructuralGovernor(), EpistemicGovernor()
    out, names = [], set()
    for name, transitions in members:
        if name in names:
            raise SpecificationError("family.members", f"duplicate member {name!r}")
        names.add(name)
        transitions = tuple(transitions)
        texts = tuple(t.canonical() for t in transitions)
        st, failure = state, ""
        try:
            for t in transitions:
                st = structural.apply(st, t, Meter(st.policy))[0]
        except Rejection as r:
            failure = f"{r.disposition.value}: {r.obligation}"
        except (UnsupportedCorrelation, ResourceExhausted, SpecificationError) as e:
            failure = f"{type(e).__name__}: {e}"
        if failure:
            out.append(MemberDesign(name, texts, _refused_digest(name, failure), "TRANSITION_REFUSED", detail=failure))
            continue
        rep = epistemic.assess(st, AdmissionQuery(model, tuple(target), u_max, _PROBE), Meter(st.policy))
        if rep.identifiability is not D.IDENTIFIABLE_CERTIFIED or rep.variance is None:
            status = ("UNIDENTIFIABLE" if rep.disposition is D.NONIDENTIFIABLE_CERTIFIED else rep.disposition.value)
            out.append(MemberDesign(name, texts, st.digest(), status, detail=rep.obligation))
            continue
        if rep.disposition in (D.UNCERTIFIED_EVIDENCE, D.UNSUPPORTED_ASSUMPTION, D.RESOURCE_EXHAUSTED,
                               D.INVALID_SPECIFICATION):
            out.append(MemberDesign(name, texts, st.digest(), rep.disposition.value, rep.variance, rep.bias_rational,
                                    rep.bias_sqrt_terms, detail=rep.obligation))
            continue
        status, need, exact = required_alpha(rep.variance, rep.bias_rational, rep.bias_sqrt_terms, u_max)
        out.append(MemberDesign(name, texts, st.digest(), status, rep.variance, rep.bias_rational, rep.bias_sqrt_terms,
                                need, exact))
    return tuple(out)


def _scale(chosen: dict, total: Fraction) -> dict:
    s = sum(chosen.values(), ZERO)
    return {k: v * total / s for k, v in chosen.items()} if s > 0 else dict(chosen)


def allocate(designs, rule: str, alpha_total, *, priority=None, weights=None, single=None) -> dict:
    """{member: (alpha, status)} from design records only."""
    if rule not in RULES:
        raise SpecificationError("family.rule", f"one of {RULES}")
    total = q(alpha_total, "family.alpha_total")
    names = [d.name for d in designs]
    order = list(priority) if priority is not None else names
    if sorted(order) != sorted(names):
        raise SpecificationError("family.priority", "must order exactly the members")
    by = {d.name: d for d in designs}
    out = {d.name: (ZERO, d.status) for d in designs}  # excluded unless allocated below
    ok = [n for n in order if by[n].status == OK]
    for n in names:
        if by[n].status == ZERO_VARIANCE:
            out[n] = (ZERO, ZERO_VARIANCE)
    if rule == "INFINITE_SCHEDULE":
        for j, n in enumerate(names, start=1):
            if by[n].status == OK:
                out[n] = (6 * total / (PI_SQUARED_UPPER * j * j), ALLOCATED)
    elif rule == "EQUAL":
        for n in ok:
            out[n] = (total / len(ok), ALLOCATED)
    elif rule == "SINGLE":
        if single not in by:
            raise SpecificationError("family.single", "name the member that receives the budget")
        for n in ok:
            out[n] = (ZERO, "EXCLUDED_BY_RULE")
        if by[single].status == OK:
            out[single] = (total, ALLOCATED)
    elif rule == "GEOMETRY":
        chosen, used = {}, ZERO
        for n in ok:
            if used + by[n].required <= total:
                chosen[n] = by[n].required
                used += by[n].required
            else:
                out[n] = (ZERO, "BUDGET_EXHAUSTED")
        for n, a in _scale(chosen, total).items():
            out[n] = (a, ALLOCATED)
    else:  # UTILITY
        w = {n: q((weights or {}).get(n, 0), f"family.weight[{n}]") for n in names}
        if any(v < 0 for v in w.values()):
            raise SpecificationError("family.weights", "nonnegative")
        best, best_key = (), None
        for r in range(len(ok) + 1):
            for subset in combinations(ok, r):
                if sum((by[n].required for n in subset), ZERO) > total:
                    continue
                key = (sum((w[n] for n in subset), ZERO), len(subset), tuple(-order.index(n) for n in subset))
                if best_key is None or key > best_key:
                    best, best_key = subset, key
        for n in ok:
            if n not in best:
                out[n] = (ZERO, "NOT_CHOSEN_BY_UTILITY")
        for n, a in _scale({n: by[n].required for n in best}, total).items():
            out[n] = (a, ALLOCATED)
    for n, (a, status) in out.items():
        if a == 0 and status == ALLOCATED:
            out[n] = (ZERO, "ZERO_ALLOWANCE_BY_RULE")
    return out


def _rule_inputs(rule: str, priority, weights, single, provenance: str) -> tuple:
    out = []
    if priority is not None:
        out.append(("priority", tuple(priority)))
    if rule == "UTILITY":
        out.append(("weights", tuple(sorted((str(k), q(v, "family.weight")) for k, v in (weights or {}).items()))))
    if rule == "SINGLE":
        out.append(("single", single))
    if provenance:
        out.append(("provenance", str(provenance)))
    return tuple(out)


def build_family(state: BunnyNetState, members, *, model: str = "identity", target=(1,), u_max, alpha_total,
                 rule: str, priority=None, weights=None, single=None, provenance: str = "",
                 selection: str = SELECTIONS[0], observation_scope: str = OBSERVATION_SCOPES[0]) -> tuple:
    """(FamilyContract, member designs). The contract's base is ``state``; nothing is changed.

    ``provenance`` states where the rule inputs come from (for example the development seeds that
    estimated the weights); it is recorded, not verified."""
    designs = member_designs(state, members, model=model, target=target, u_max=u_max)
    alloc = allocate(designs, rule, alpha_total, priority=priority, weights=weights, single=single)
    contract = FamilyContract(alpha_total, state.digest(), model, tuple(target), u_max, tuple(state.assumptions),
                              tuple(FamilyMember(d.name, d.state_digest, alloc[d.name][0], d.transitions,
                                                 alloc[d.name][1]) for d in designs),
                              selection, observation_scope, rule, VERIFIER_VERSION,
                              _rule_inputs(rule, priority, weights, single, provenance))
    return contract, designs


def verify_family(contract: FamilyContract, state: BunnyNetState, members) -> tuple:
    """Replay: violations of ``contract`` against a re-derivation from the base ``state``.

    Detects a different evidence authority (base digest), members whose transitions or states do
    not derive from the base, and allocations that are not the declared rule's output on the
    members' design quantities with the recorded inputs (for example budget moved after the data
    look). It cannot detect rule inputs that were themselves chosen after the data look."""
    out = list(contract.violations())
    if contract.base_digest != state.digest():
        out.append("the contract's base is not this evidence state (different evidence authority, or stale)")
        return tuple(out)
    inputs = dict(contract.rule_inputs)
    try:
        rebuilt, _ = build_family(state, members, model=contract.model, target=contract.target, u_max=contract.u_max,
                                  alpha_total=contract.alpha_total, rule=contract.allocation_rule,
                                  priority=inputs.get("priority"), weights=dict(inputs.get("weights", ())),
                                  single=inputs.get("single"), provenance=inputs.get("provenance", ""),
                                  selection=contract.selection, observation_scope=contract.observation_scope)
    except SpecificationError as e:
        return tuple(out + [f"replay refused: {e}"])
    if rebuilt.digest() == contract.digest():
        return tuple(out)
    if contract.verifier_version != rebuilt.verifier_version:
        out.append("verifier version differs")
    mine = {m.name: m for m in contract.members}
    for m in rebuilt.members:
        c = mine.pop(m.name, None)
        if c is None:
            out.append(f"member {m.name} missing from the contract")
        elif c.state_digest != m.state_digest or c.transitions != m.transitions:
            out.append(f"member {m.name}: evidence state does not derive from the base by its transitions")
        elif (c.alpha, c.status) != (m.alpha, m.status):
            out.append(f"member {m.name}: allocation ({c.alpha}, {c.status}) is not the rule's ({m.alpha}, {m.status})")
    out += [f"member {n} is not derived from the declared members" for n in mine]
    if len(out) == len(contract.violations()):
        out.append("contract fields differ from the replay")
    return tuple(out)


def family_query(contract: FamilyContract, member: str) -> AdmissionQuery:
    return AdmissionQuery(contract.model, contract.target, contract.u_max,
                          CoverageSpec("CHEBYSHEV", contract.alpha_total, "FINITE_FAMILY", adaptive=True, family=contract,
                                       member=member))


__all__ = ["MemberDesign", "OK", "RULES", "allocate", "build_family", "family_query", "member_designs",
           "required_alpha", "verify_family"]
