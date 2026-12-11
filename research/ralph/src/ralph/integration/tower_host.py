"""The Tower retriever as a host for the R9D controller (R10A adapter).

``TowerHost`` adapts the read-only ``TowerRetriever`` (``Session.select`` only, clock-checked,
budgeted; unchanged from R9F) to the host-independent interface of ``ralph.hosted``:

* Offers: ``select:<name>`` for every name of the task's entity that is known and not yet
  queried, in discovery order. Kind ``entity`` for the task's own name, ``alias`` otherwise.
* Execution: one ``TowerRetriever.select``. Evidence is re-derived from every page in hand with the
  R9F record adapter (``attribute`` with de-duplication by reading identity (source, index)), and
  only readings not delivered before are delivered. Undeclared sources are excluded (counted).
  Two copies of one declared reading with different values block every commitment
  (``CONFLICTING_DUPLICATE_READING``), as in R9F.
* Evidence classes: declared sources with the same variance and bias bound form one class
  (``registry_classes``). Planning places hypothetical readings in the class's first source.

The adapter decides nothing a policy decides: it never chooses between offers of one kind beyond
taking the first in discovery order, never stops, and never commits. The controller (an unchanged
R9D policy over ``ralph.hosted.RetrievalProblem``) decides whether to execute another select; the
answer goes through BunnyNet ``admit`` and ``commit_answer`` only.

Variants (``CONTROLLER_VARIANTS``):

* ``controller``: fixed-time admission at alpha (the plan admits the same query).
* ``controller_check``: as ``controller``; after the last select the R9F consistency test
  (``consistency_edges``, its own test level ``ALPHA_TEST``) runs, and any inconsistent pair means
  abstain. The test can only remove commitments, so the false-claim bound stays alpha.
* ``controller_resolve``: the R9F resolution with a *matched total error budget*: delta =
  ``ALPHA_TEST`` for the elimination test and alpha - delta for the answer, so the bound on
  P(false claim) under the declarations and the single-violation assumption is
  (alpha - delta) + delta = alpha. (R9F's ``ralph_resolve`` spends alpha on the answer *and*
  ALPHA_TEST on the test; it is kept unchanged as a legacy policy and reported with its total.)

R11A direct variants (``DIRECT_VARIANTS``): ``direct``, ``direct_check`` and ``direct_resolve`` are the
planner-free counterparts of the three controller variants. Each has the same host, the same
planning query (so the same stopping criterion and, for ``direct_resolve``, the same matched
alpha - delta budget) and the same finalizer, run through ``ralph.hosted.run_direct_episode``: no
``DesignBank``, no yield model, no ``ralph.decision`` call. ``dispatch_tower`` decides the mode in
O(1) from the declared structure: the offer protocol above guarantees the stopping-rule condition
D1 (at most one evidence kind on offer at every step), and the direct runner enforces it at every
step. ``run_dispatched`` runs the decided mode; the controller is the DELIBERATE route.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from ..bunnynet import AddPartition, AdmissionQuery, BunnyNet, CoverageSpec, Disposition as D, RevokeSource
from ..bunnynet.exact import SpecificationError
from ..contracts import Act, Step, TerminalRewards
from ..controller import ExactPolicy
from ..dispatch import Mode, TaskStructure, dispatch
from ..hosted import (DesignBank, Delivery, EvidenceClass, EvidenceItem, Finalization, MemoPolicy, Offer,
                      run_direct_episode, run_hosted_episode)
from .tower_active import (ADJUDICATION_ASSUMPTION, ALPHA_TEST, ASSUMPTIONS, Outcome, Task, TowerRetriever,
                           adjudicate, attribute, consistency_edges, family_order)

CONTROLLER_VARIANTS = ("controller", "controller_check", "controller_resolve")
DIRECT_VARIANTS = ("direct", "direct_check", "direct_resolve")
COUNTERPART = dict(zip(DIRECT_VARIANTS, CONTROLLER_VARIANTS))
VERIFICATION = {"direct": "",
                "direct_check": f"CONSISTENCY_CHECK: abstain on any inconsistent pair at alpha_test={ALPHA_TEST}",
                "direct_resolve": "FINITE_FAMILY_REVISION: adjudicate a star, revoke it, answer at the next look of "
                                  "the union schedule (matched alpha - delta)"}
STOPPING_PROTOCOL = ("TowerHost.offers: the entity's own select first, then alias selects, all of kind 'alias'; at most "
                     "one evidence kind is on offer at every step (checked by run_direct_episode)")
REWARDS = TerminalRewards(1, 0)


def class_name(decl) -> str:
    return f"v{decl.variance}" + ("" if decl.bias_bound is None else f"_b{decl.bias_bound}")


def registry_classes(registry) -> tuple:
    """(EvidenceClass, ...) and {source: class name}: sources with equal declarations share a class."""
    classes, member = {}, {}
    for src in sorted(registry):
        decl = registry[src]
        name = class_name(decl)
        member[src] = name
        if name not in classes:
            classes[name] = EvidenceClass(name, src, (1,), decl.variance, decl.provenance())
    return tuple(classes.values()), member


def answer_alpha(task: Task, variant: str) -> Fraction:
    return task.alpha - ALPHA_TEST if variant == "controller_resolve" else task.alpha


def planning_query(task: Task, variant: str) -> AdmissionQuery:
    a = answer_alpha(task, variant)
    cov = CoverageSpec("CHEBYSHEV", a, "UNION_SCHEDULE", 1, True) if variant == "controller_resolve" \
        else CoverageSpec("CHEBYSHEV", a)
    return AdmissionQuery("identity", (1,), task.u_max, cov)


def live_bunnynet(registry) -> BunnyNet:
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    for src in sorted(registry):
        if bn.apply(AddPartition(src)).disposition is not D.COMMITTED:
            raise RuntimeError(f"partition {src} refused")
    return bn


class TowerHost:
    def __init__(self, retriever: TowerRetriever, task: Task, registry: dict):
        self.retriever, self.task, self.registry = retriever, task, registry
        _, self.member = registry_classes(registry)
        self.pages: dict = {}
        self.queried: list = []
        self.names: tuple = (task.entity,)
        self.delivered: dict = {}  # (source, index) -> Reading
        self.gathered = None

    def offers(self) -> tuple:
        return tuple(Offer(f"select:{n}", "entity" if n == self.task.entity else "alias")
                     for n in self.names if n not in self.queried)

    def execute(self, oid: str) -> Delivery:
        kind, _, name = oid.partition(":")
        if kind != "select" or name not in self.names or name in self.queried:
            raise SpecificationError("offer", f"{oid!r} is not offered")
        got = self.retriever.select(name.encode() + b" val")
        self.queried.append(name)
        self.pages.update(got)  # the same page from two selects is one page
        g = attribute(self.pages, self.task.entity, dedup=True)
        self.gathered = g
        self.names = self.names + tuple(n for n in g.names if n not in self.names)
        new = [r for r in g.readings if r.source in self.registry and r.key not in self.delivered]
        for r in new:
            self.delivered[r.key] = r
        items = tuple(EvidenceItem(f"{r.source}{r.index}", self.member[r.source], r.source, r.source, (1,),
                                   self.registry[r.source].variance, self.registry[r.source].provenance(),
                                   Fraction(r.value)) for r in new)
        clash = sorted(g.conflicting & {r.source for r in self.delivered.values()})
        return Delivery(items, "SELECTED", "CONFLICTING_DUPLICATE_READING: " + ",".join(clash) if clash else "",
                        (("pages", len(got)), ("new_readings", len(new)),
                         ("undeclared_seen", sum(r.source not in self.registry for r in g.readings)),
                         ("duplicates_skipped", g.duplicates_skipped)))

    def readings(self) -> list:
        return sorted(self.delivered.values(), key=lambda r: (r.source, r.index))


@dataclass
class ControllerRun:
    outcome: Outcome
    episode: object
    planning_nodes: int = 0
    bank_views_before: int = 0
    bank_views_after: int = 0
    live_assessments: int = 0
    meta: dict = field(default_factory=dict)


def _finalizer(variant: str, task: Task, registry: dict, host: TowerHost, record: dict):
    if variant == "controller":
        return None

    def finalize(bn: BunnyNet) -> Finalization:
        readings = host.readings()
        sources = tuple(sorted({r.source for r in readings}))
        edges, _ = consistency_edges(readings, registry, alpha_test=ALPHA_TEST)
        record["edges"], record["consistency_assessments"] = edges, len(sources)
        detail = (("inconsistent_pairs", edges), ("alpha_test", ALPHA_TEST))
        base = planning_query(task, variant)
        if variant == "controller_check":
            if edges:
                return Finalization(base, (), "CONTRADICTION_DETECTED: " + ";".join(f"{a}~{b}" for a, b in edges),
                                    detail)
            return Finalization(base, (), "", detail)
        revoked, resolved = adjudicate(edges, sources)
        if not resolved:
            return Finalization(base, (), f"CONTRADICTION_UNRESOLVED under {ADJUDICATION_ASSUMPTION}: "
                                + ";".join(f"{a}~{b}" for a, b in edges), detail)
        if revoked is None:
            record["look"] = 1
            return Finalization(base, (), "", detail + (("member_look", 1),))
        look = 2 + family_order(sources, registry).index(revoked)
        record["look"], record["revoked"] = look, revoked
        cov = CoverageSpec("CHEBYSHEV", answer_alpha(task, variant), "UNION_SCHEDULE", look, True)
        return Finalization(AdmissionQuery("identity", (1,), task.u_max, cov), (RevokeSource(revoked),), "",
                            detail + (("member_look", look), ("revoked", revoked)))

    return finalize


def run_controller(variant: str, session, encode, task: Task, registry: dict, *, model, cache: dict,
                   max_nodes: int = 20000) -> ControllerRun:
    """One task through the actual R9D controller (``ExactPolicy`` over ``RetrievalProblem``).

    ``cache`` holds, across tasks, one ``DesignBank`` per planning query (views carry no values)
    and one ``MemoPolicy`` around ``ExactPolicy`` (exact choices, reused by belief key)."""
    if variant not in CONTROLLER_VARIANTS:
        raise SpecificationError("variant", f"one of {CONTROLLER_VARIANTS}")
    query = planning_query(task, variant)
    banks = cache.setdefault("banks", {})
    if query not in banks:
        banks[query] = DesignBank(registry_classes(registry)[0], query, assumptions=ASSUMPTIONS)
    bank = banks[query]
    policy = cache.setdefault("policy", MemoPolicy(ExactPolicy(max_nodes)))
    retriever = TowerRetriever(session, encode, budget=task.select_budget)
    host = TowerHost(retriever, task, registry)
    bn = live_bunnynet(registry)
    hits0, misses0 = policy.hits, policy.misses
    record: dict = {}
    before = bank.views_computed
    out = Outcome(variant, task.entity)
    try:
        ep = run_hosted_episode(bn, host, query, REWARDS, policy, bank=bank, model=model, budget=task.select_budget,
                                finalize=_finalizer(variant, task, registry, host, record))
    finally:
        out.selects, out.visits, out.pages = retriever.calls, retriever.visits, retriever.pages
        out.refused_records = retriever.refused
    deliveries, answer = _fill_outcome(out, ep, host, bn, record, registry)
    # BunnyNet evaluations made for this task outside planning: one live design check per delivery,
    # admit and commit_answer where reached, one single-source assessment per source in the test
    live = deliveries + answer
    out.assessments = live + record.get("consistency_assessments", 0)
    return ControllerRun(out, ep, ep.planning_nodes, before, bank.views_computed, live,
                         {"query": query.canonical(), "controller_selects": deliveries,
                          "resource_limited": ep.resource_limited, "plan_cache_hits": policy.hits - hits0,
                          "plans_computed": policy.misses - misses0, **_trace(host, bn)})


def _trace(host: TowerHost, bn: BunnyNet) -> dict:
    """Evaluator-side trace identity of one run: the selects in order, the evidence blocks in the live
    state at the end and the live state's digest (values, partitions, revisions and epoch included)."""
    return {"offers": tuple(host.queried), "evidence": tuple(sorted(bn.state.block_ids())),
            "state": bn.state.digest()}


def _fill_outcome(out: Outcome, ep, host: TowerHost, bn: BunnyNet, record: dict, registry: dict) -> tuple:
    """Fill the R9F ``Outcome`` of one episode (controller or direct); returns (deliveries, answer looks)."""
    readings = host.readings()
    revoked = record.get("revoked")
    used = [r for r in readings if r.source != revoked]
    g = host.gathered
    out.decision = "COMMIT" if ep.final is Act.COMMIT else "ABSTAIN"
    out.reason = ep.reason
    out.estimate, out.radius = ep.estimate, ep.radius_upper
    out.coverage = ep.coverage_claim
    out.readings_used = len(used)
    out.sources_used = tuple(sorted({r.source for r in used}))
    if g is not None:
        out.distinct_readings = len({r.key for r in g.readings})
        out.duplicates_skipped = g.duplicates_skipped
        out.undeclared_excluded = sum(r.source not in registry for r in g.readings)
    out.aliases_followed = max(0, len(host.queried) - 1)
    out.inconsistent_pairs = tuple(record.get("edges", ()))
    out.revoked = revoked if any(s.act is Act.REVISE and s.disposition == D.COMMITTED.value for s in ep.steps) else None
    out.member_look = record.get("look")
    out.audit_commits = sum(1 for _, kind, disp, _ in bn.audit_log() if kind == "ANSWER" and disp == D.COMMITTED.value)
    deliveries = sum(1 for s in ep.steps if s.act is Act.ACQUIRE)
    answer = {"LIVE": 1, "ANSWER": 2}.get(ep.reason.split("_")[0], 0) if ep.final is not Act.COMMIT else 2
    out.steps = list(ep.steps)
    if ep.final is not Act.COMMIT:
        out.steps.append(Step(Act.ABSTAIN, None, Fraction(0), ep.reason.split(":")[0].split(" ")[0]))
    return deliveries, answer


# --------------------------------------------------------------------------- R11A: the direct path and dispatch

def tower_structure(task: Task, *, cost, tolerance, verification: str = "", irreversible: bool = False,
                    authority_supported: bool = False) -> TaskStructure:
    """The declared structure of one retrieval task: the terminal rewards, the select budget, the declared
    select cost, the regret tolerance and the offer protocol that guarantees the stopping-rule condition."""
    return TaskStructure(REWARDS, task.select_budget, cost, tolerance, STOPPING_PROTOCOL, irreversible,
                         authority_supported, verification)


def dispatch_tower(task: Task, variant: str, *, cost, tolerance, irreversible: bool = False,
                   authority_supported: bool = False):
    """O(1) dispatch of one retrieval task; ``variant`` (``DIRECT_VARIANTS``) names the declared
    verification procedure. Builds nothing and reads no evidence."""
    if variant not in DIRECT_VARIANTS:
        raise SpecificationError("variant", f"one of {DIRECT_VARIANTS}")
    return dispatch(tower_structure(task, cost=cost, tolerance=tolerance, verification=VERIFICATION[variant],
                                    irreversible=irreversible, authority_supported=authority_supported))


def run_direct(variant: str, session, encode, task: Task, registry: dict, *, cost) -> ControllerRun:
    """One task through the planner-free direct path (``ralph.hosted.run_direct_episode``) with the
    counterpart controller variant's planning query and finalizer."""
    if variant not in DIRECT_VARIANTS:
        raise SpecificationError("variant", f"one of {DIRECT_VARIANTS}")
    base = COUNTERPART[variant]
    query = planning_query(task, base)
    retriever = TowerRetriever(session, encode, budget=task.select_budget)
    host = TowerHost(retriever, task, registry)
    bn = live_bunnynet(registry)
    record: dict = {}
    out = Outcome(variant, task.entity)
    try:
        ep = run_direct_episode(bn, host, query, REWARDS, budget=task.select_budget, cost=cost,
                                finalize=_finalizer(base, task, registry, host, record), name=variant)
    finally:
        out.selects, out.visits, out.pages = retriever.calls, retriever.visits, retriever.pages
        out.refused_records = retriever.refused
    deliveries, answer = _fill_outcome(out, ep, host, bn, record, registry)
    # one live assessment before every select and one after the last (none after a refused unit)
    live = deliveries + (0 if ep.reason.startswith("EVIDENCE_REFUSED") else 1) + answer
    out.assessments = live + record.get("consistency_assessments", 0)
    return ControllerRun(out, ep, 0, 0, 0, live, {"query": query.canonical(), "direct_selects": deliveries,
                                                  **_trace(host, bn)})


def run_dispatched(variant: str, session, encode, task: Task, registry: dict, *, cost, tolerance, model=None,
                   cache=None, irreversible: bool = False, authority_supported: bool = False):
    """(ControllerRun, DispatchDecision): dispatch, then run the decided mode. DIRECT runs ``direct``
    (the declared verification was judged unnecessary), VERIFY runs ``variant``, DELIBERATE runs the
    counterpart controller (it needs the declared yield model and a cache), UNRESOLVED abstains
    without a select."""
    decision = dispatch_tower(task, variant, cost=cost, tolerance=tolerance, irreversible=irreversible,
                              authority_supported=authority_supported)
    if decision.mode is Mode.DIRECT:
        return run_direct("direct", session, encode, task, registry, cost=cost), decision
    if decision.mode is Mode.VERIFY:
        return run_direct(variant, session, encode, task, registry, cost=cost), decision
    if decision.mode is Mode.DELIBERATE:
        if model is None or cache is None:
            raise SpecificationError("model", "the DELIBERATE route needs the declared yield model and a cache")
        return run_controller(COUNTERPART[variant], session, encode, task, registry, model=model, cache=cache), decision
    out = Outcome(variant, task.entity)
    out.reason = f"UNRESOLVED: {decision.certificate}"
    out.steps = [Step(Act.ABSTAIN, None, Fraction(0), decision.certificate)]
    return ControllerRun(out, None, 0, 0, 0, 0, {"dispatch": decision.summary()}), decision


# --------------------------------------------------------------------------- the declared yield model

def observe_yields(session, encode, tasks, registry) -> dict:
    """Observed deliveries of exhaustive retrieval (every offer executed in discovery order).

    Returns {kind: {(units, reveals): count}} with units ((class, new readings), ...) and reveals
    (("alias", new names),). Only observable quantities are recorded: no value, truth or fault
    label. Exhaustive retrieval observes every select's yield regardless of any stopping rule."""
    table: dict = {}
    for task in tasks:
        host = TowerHost(TowerRetriever(session, encode, budget=task.select_budget), task, registry)
        while True:
            offers = host.offers()
            if not offers or len(host.queried) >= task.select_budget:
                break
            before = len(offers)
            delivery = host.execute(offers[0].oid)
            units = {}
            for item in delivery.items:
                units[item.cls] = units.get(item.cls, 0) + 1
            revealed = len(host.offers()) - (before - 1)
            key = (tuple(sorted(units.items())), (("alias", revealed),) if revealed else ())
            bucket = table.setdefault(offers[0].kind, {})
            bucket[key] = bucket.get(key, 0) + 1
    return table


def yield_model_from_table(table: dict, select_cost, *, provenance: str):
    """Exact empirical frequencies of an observed-yield table as a declared ``YieldModel``."""
    from ..hosted import YieldModel, YieldOutcome
    kinds = {}
    for kind, bucket in sorted(table.items()):
        total = sum(bucket.values())
        kinds[kind] = (select_cost, tuple(YieldOutcome(Fraction(n, total), units, reveals)
                                          for (units, reveals), n in sorted(bucket.items())))
    return YieldModel(kinds, provenance=provenance)


__all__ = ["CONTROLLER_VARIANTS", "COUNTERPART", "ControllerRun", "DIRECT_VARIANTS", "REWARDS", "STOPPING_PROTOCOL",
           "TowerHost", "VERIFICATION", "answer_alpha", "class_name", "dispatch_tower", "live_bunnynet",
           "observe_yields", "planning_query", "registry_classes", "run_controller", "run_direct", "run_dispatched",
           "tower_structure", "yield_model_from_table"]
