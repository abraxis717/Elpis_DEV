"""R10B: finite-family allocation for the contradiction-resolution path (R9F synthetic worlds).

R9F's ``ralph_resolve`` reports one member of a family fixed before the data look (all sources,
then all sources but one, bias-declared sources first) and admits it under BunnyNet's infinite
UNION_SCHEDULE at the member's position: alpha_t = 6 alpha / (pi_up^2 t^2). Later members get small
allocations, which is why resolution rarely committed at u_max = 3. R10B keeps that schedule and
adds finite-family allocations with an explicit ``FamilyContract`` (``bunnynet.family``).

Every variant here sees the same delivered readings (exhaustive retrieval under the task's select
budget, de-duplicated, declared sources only) and the same data look; they differ only in how the
answer budget is allocated:

* ``no_check``: all sources, fixed-time alpha (R10A ``dedup_certified``).
* ``check_abstain``: as ``no_check``, abstain on any inconsistent pair (alpha; the test only
  removes commitments).
* ``resolve_union``: R9F's resolution with the union schedule, at the matched answer budget
  alpha - ALPHA_TEST (the elimination test has its own ALPHA_TEST).
* ``resolve_infinite``, ``resolve_equal``, ``resolve_geometry``, ``resolve_utility``: the same
  resolution with a finite family and allocation rule INFINITE_SCHEDULE, EQUAL, GEOMETRY or UTILITY
  at alpha - ALPHA_TEST. ``resolve_infinite`` must decide exactly as ``resolve_union`` (parity check).
* ``resolve_oracle_allocation`` (evaluator reference, not a procedure): the whole answer budget to
  the member the data look selected. Choosing the allocation after the look voids the union bound;
  it shows the ceiling of allocation alone and is never certified as a family.

The family has only the members the declared selection rule can select from the design: with fewer
than three declared sources ``adjudicate`` cannot revoke, so the family is {all}. Allocations read
designs and declared weights only; for every task and rule the allocation is recomputed on the
design-only state (values replaced by zeros) and compared (``value_blind``), and the contract is
replayed against the live base (``replay_ok``). UTILITY weights are the development frequencies with
which the data look selected each member (``r10b_selection_table``), never truth or fault labels.

Missingness: which readings a task delivers is decided by the generator's counts and the Tower's
retrieval, not by the reading values, so conditioning on the delivered design is not informative
here. This is a property of this generator, stated, not verified by BunnyNet.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

from ..bunnynet import AdmissionQuery, CoverageSpec, Disposition as D, RevokeSource
from ..bunnynet.family import build_family, family_query, verify_family
from ..contracts import Act, Step
from .tower_active import (ADJUDICATION_ASSUMPTION, ALPHA_TEST, Outcome, Task, TowerRetriever, _admit_and_commit,
                           _bunnynet, _declared, _reading_id, adjudicate, consistency_edges, family_order, gather)

RULE_VARIANTS = {"resolve_infinite": "INFINITE_SCHEDULE", "resolve_equal": "EQUAL", "resolve_geometry": "GEOMETRY",
                 "resolve_utility": "UTILITY"}
VARIANTS = ("no_check", "check_abstain", "resolve_union") + tuple(RULE_VARIANTS)
REFERENCES = ("resolve_oracle_allocation",)
ERROR_BUDGET = {"no_check": ("alpha", "0"), "check_abstain": ("alpha", "0")} | {
    v: ("alpha - ALPHA_TEST", "ALPHA_TEST") for v in ("resolve_union",) + tuple(RULE_VARIANTS) + REFERENCES}


def answer_alpha(task: Task) -> Fraction:
    return task.alpha - ALPHA_TEST


def family_members(sources, registry) -> tuple:
    """Members the declared selection rule can select, fixed from the design before the data look."""
    if len(sources) < 3:
        return (("all", ()),)
    return (("all", ()),) + tuple((f"-{s}", (RevokeSource(s),)) for s in family_order(sources, registry))


def member_weights(members, table: dict) -> dict:
    """Declared UTILITY weights: development frequency with which the data look selected the member."""
    out = {}
    for name, _ in members:
        if name == "all":
            n, k = table["tasks_with_3plus_sources"], table["selected"].get("all", 0)
        else:
            n, k = table["present"].get(name[1:], 0), table["selected"].get(name[1:], 0)
        out[name] = Fraction(k, n) if n else Fraction(0)
    return out


def _fresh(declared, registry):
    return _bunnynet(declared, registry, values=True, block_id=_reading_id)


def _fixed(task: Task, alpha) -> AdmissionQuery:
    return AdmissionQuery("identity", (1,), task.u_max, CoverageSpec("CHEBYSHEV", alpha))


def _union(task: Task, alpha, look: int) -> AdmissionQuery:
    return AdmissionQuery("identity", (1,), task.u_max, CoverageSpec("CHEBYSHEV", alpha, "UNION_SCHEDULE", look, True))


def family_task(base: Outcome, task: Task, declared, registry, *, table: dict, provenance: str) -> tuple:
    """({variant: Outcome}, record) for one task on the delivered declared readings.

    ``base`` carries the retrieval counters; every variant starts from a copy of it."""
    sources = tuple(sorted({r.source for r in declared}))
    members = family_members(sources, registry)
    names = [n for n, _ in members]
    a_ans = answer_alpha(task)
    live, design = _fresh(declared, registry), _bunnynet(declared, registry, values=False, block_id=_reading_id)
    weights = member_weights(members, table)
    contracts, record = {}, {"members": names, "rules": {}}
    for variant, rule in RULE_VARIANTS.items():
        kw = dict(weights=weights, provenance=provenance) if rule == "UTILITY" else {}
        c, designs = build_family(live.state, members, u_max=task.u_max, alpha_total=a_ans, rule=rule, priority=names,
                                  **kw)
        blind, _ = build_family(design.state, members, u_max=task.u_max, alpha_total=a_ans, rule=rule, priority=names,
                                **kw)
        contracts[variant] = c
        record["rules"][rule] = {
            "alloc": [[m.name, str(m.alpha), m.status] for m in c.members], "sum": str(c.allocated),
            "within_budget": c.allocated <= a_ans and not c.violations(),
            "value_blind": [(m.alpha, m.status) for m in c.members] == [(m.alpha, m.status) for m in blind.members],
            "replay_ok": verify_family(c, live.state, members) == ()}
        if "designs" not in record:
            record["designs"] = [[d.name, d.status, str(d.required) if d.required is not None else None,
                                  d.required_exact] for d in designs]
            ok = [d.required for d in designs if d.status == "OK"]
            record["feasible_whole_family"] = len(ok) == len(designs) and sum(ok, Fraction(0)) <= a_ans
    # ---- the single data look, shared by every variant
    edges, _ = consistency_edges(declared, registry)
    revoked, resolved = adjudicate(edges, sources)
    record.update(edges=[list(e) for e in edges], revoked=revoked, resolved=resolved)
    member = "all" if revoked is None else f"-{revoked}"
    outs = {}

    def start(name: str) -> Outcome:
        o = replace(base, policy=name, steps=list(base.steps), notes=list(base.notes))
        o.assessments += len(sources) if name != "no_check" else 0
        o.inconsistent_pairs = edges if name != "no_check" else ()
        return o

    def revoke(o: Outcome):
        bn = _fresh(declared, registry)
        if revoked is None:
            return bn
        result = bn.apply(RevokeSource(revoked))
        o.steps.append(Step(Act.REVISE, f"RevokeSource:{revoked}", Fraction(0), result.disposition.value,
                            (("inconsistent_pairs", edges),)))
        if result.disposition is not D.COMMITTED:
            o.reason = "REVOCATION_REFUSED: " + result.disposition.value
            return None
        o.revoked = revoked
        o.sources_used = tuple(s for s in sources if s != revoked)
        o.readings_used = sum(1 for r in declared if r.source != revoked)
        return bn

    o = start("no_check")
    _admit_and_commit(o, _fresh(declared, registry), _fixed(task, task.alpha))
    outs["no_check"] = o
    o = start("check_abstain")
    if edges:
        o.reason = "CONTRADICTION_DETECTED: " + ";".join(f"{a}~{b}" for a, b in edges)
    else:
        _admit_and_commit(o, _fresh(declared, registry), _fixed(task, task.alpha))
    outs["check_abstain"] = o
    for name in ("resolve_union",) + tuple(RULE_VARIANTS) + REFERENCES:
        o = start(name)
        outs[name] = o
        if not resolved:
            o.reason = f"CONTRADICTION_UNRESOLVED under {ADJUDICATION_ASSUMPTION}: " + \
                ";".join(f"{a}~{b}" for a, b in edges)
            continue
        bn = revoke(o)
        if bn is None:
            continue
        if name == "resolve_union":
            o.member_look = 1 if revoked is None else 2 + family_order(sources, registry).index(revoked)
            _admit_and_commit(o, bn, _union(task, a_ans, o.member_look))
        elif name in RULE_VARIANTS:
            o.member_look = names.index(member) + 1
            _admit_and_commit(o, bn, family_query(contracts[name], member))
        else:  # evaluator reference: allocation chosen after the look; reported, never certified as a family
            _admit_and_commit(o, bn, _fixed(task, a_ans))
            o.coverage = "REFERENCE_ONLY:ALLOCATION_CHOSEN_AFTER_THE_DATA_LOOK:" + o.coverage
    for o in outs.values():
        o.steps.append(Step(Act.COMMIT if o.decision == "COMMIT" else Act.ABSTAIN, None, Fraction(0),
                            o.reason.split(":")[0].split(" ")[0]))
    u, f = outs["resolve_union"], outs["resolve_infinite"]  # same decision; same interval when committed
    record["union_parity"] = u.decision == f.decision and (u.decision != "COMMIT" or (u.estimate, u.radius)
                                                             == (f.estimate, f.radius))
    return outs, record


def blocked_task(base: Outcome, reason: str) -> dict:
    """Every variant abstains for a retrieval-level reason (no declared evidence, conflicting duplicate)."""
    outs = {}
    for name in VARIANTS + REFERENCES:
        o = replace(base, policy=name, steps=list(base.steps), notes=list(base.notes), reason=reason)
        o.steps.append(Step(Act.ABSTAIN, None, Fraction(0), reason.split(":")[0]))
        outs[name] = o
    return outs


def exhaustive_retrieval(session, encode, task: Task, registry) -> tuple:
    """(base Outcome with the retrieval counters, declared readings, blocked reason or '').

    Every alias is followed within the task's select budget; readings are de-duplicated by
    (source, index); undeclared sources are excluded. The same retrieval as R10A ``dedup_certified``."""
    retriever = TowerRetriever(session, encode, budget=task.select_budget)
    base = Outcome("retrieval", task.entity)
    try:
        g = gather(retriever, task.entity, follow="all", dedup=True, log=base.steps)
    finally:
        base.selects, base.visits, base.pages = retriever.calls, retriever.visits, retriever.pages
        base.refused_records = retriever.refused
    declared = _declared(base, g, registry)
    if not declared:
        return base, declared, "NO_DECLARED_EVIDENCE"
    if g.conflicting & set(base.sources_used):
        return base, declared, "CONFLICTING_DUPLICATE_READING: " + ",".join(sorted(g.conflicting))
    return base, declared, ""


def selection_table(session, encode, tasks, registry) -> dict:
    """Observable data-look outcomes over tasks with at least three declared sources (UTILITY weights)."""
    n3, present, selected = 0, {}, {}
    for task in tasks:
        _, declared, blocked = exhaustive_retrieval(session, encode, task, registry)
        if blocked:
            continue
        sources, sel = selection_counts(declared, registry)
        if len(sources) < 3:
            continue
        n3 += 1
        for src in sources:
            present[src] = present.get(src, 0) + 1
        selected[sel] = selected.get(sel, 0) + 1
    return {"tasks_with_3plus_sources": n3, "present": present, "selected": selected}


def selection_counts(declared, registry) -> tuple:
    """(sources, selected member key or 'unresolved') for the development selection table."""
    sources = tuple(sorted({r.source for r in declared}))
    edges, _ = consistency_edges(declared, registry)
    revoked, resolved = adjudicate(edges, sources)
    return sources, ("unresolved" if not resolved else ("all" if revoked is None else revoked))


__all__ = ["ERROR_BUDGET", "REFERENCES", "RULE_VARIANTS", "VARIANTS", "answer_alpha", "blocked_task",
           "exhaustive_retrieval", "family_members", "family_task", "member_weights", "selection_counts", "selection_table"]
