"""Host-independent action interface for the R9D controller (R10A).

The R9D controller plans with the shared Bellman operator (``ralph.decision.plan``) through the
policy classes of ``ralph.controller`` (``ExactPolicy``, ``LookaheadPolicy``, ...). Its own
acquisition problem needs every candidate's design before the read. A host such as the Tower
retriever offers actions whose yield is unknown until they run: a select returns however many
readings its pages hold. This module lets the *unchanged* R9D policies drive such a host. It adds
no policy engine: the policies call ``plan`` on the problem defined here, and the problem only
states beliefs, actions, costs, the declared outcome model and terminal values.

Pieces
------
* ``Offer``: an action a host currently offers (identity and kind).
* ``EvidenceClass``: a declared class of exchangeable evidence units: one design row, one
  covariance and one provenance, placed in the class's representative partition for planning.
* ``YieldModel``: the explicit, declared action-outcome model. For each offer kind it gives a
  declared cost and a finite distribution over design-level outcomes: how many new evidence
  units of each class the action delivers and how many new offers of each kind it reveals. It is
  a declaration and the values computed from it are model-relative (``VALUE_SCOPE``).
* ``DesignBank``: an R9D ``PlanningOracle`` over hypothetical class units on an evidence-free
  base state. It returns R9D ``DesignView`` objects, which have no estimate field.
* ``RetrievalProblem``: the ``ralph.decision`` protocol over beliefs (class counts, offers still
  available by kind, actions executed). Offers of one kind are exchangeable under the yield model,
  so the controller decides *whether* to execute an action of a kind; the adapter executes the
  host's first offer of that kind (``Step.detail`` records both).
* ``run_hosted_episode``: the R9D episode discipline. Choose, execute, enter every delivered unit
  through ``BunnyNet.apply(AddEvidence)``, re-plan from the live counts. After the last action the
  answer is read once through ``BunnyNet.admit`` and ``BunnyNet.commit_answer``; otherwise ABSTAIN.

Planned equals live
-------------------
Planning uses the bank, not the live state, so the class declaration must represent the live
state exactly: after every delivery the bank's view for the live class counts is compared with
the live state's own design view (disposition, identifiability, variance, bias terms, k^2 and
radius). A difference raises ``PlanningModelMismatch``: the integration is misconfigured, and the
episode does not continue on a planning view that no longer describes its evidence.

What planning may read
----------------------
Only design-level facts: class counts, offer kinds, costs and the bank's views. Delivered values
are entered into BunnyNet and read once, at the answer. A host may additionally *block* the
episode (for example on an identity conflict between two copies of one reading); a blocked belief
has the ABSTAIN terminal value, so blocking can only remove commitments.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .bunnynet.contracts import Disposition
from .bunnynet.exact import ONE, ZERO, SpecificationError, canonical, q
from .bunnynet.governor import AddEvidence, AddPartition, AdmissionQuery, BunnyNet
from .bunnynet.provenance import BlockProvenance
from .bunnynet.sufficient_state import EvidenceBlock
from .contracts import DESIGN_DETERMINED_SCOPE, Act, Episode, Step, TerminalRewards
from .controller import DesignView, PlanningOracle, Policy
from .decision import PlanningExhausted
from .evidence import Candidate

D = Disposition
HOSTED_SCOPE = ("HOSTED_DESIGN_DETERMINED: planning used the declared yield model and class design views only; "
                "the host's delivered values were read once, at commitment")


class PlanningModelMismatch(RuntimeError):
    """The declared evidence classes do not reproduce the live state's design view."""


@dataclass(frozen=True)
class Offer:
    oid: str
    kind: str

    def __post_init__(self):
        for name in ("oid", "kind"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise SpecificationError(f"offer.{name}", "non-empty str")


@dataclass(frozen=True)
class EvidenceClass:
    """Exchangeable evidence units: one row ``design`` with variance ``variance`` and ``provenance``.

    ``partition`` is the representative partition that planning places hypothetical units in."""

    name: str
    partition: str
    design: tuple
    variance: Fraction
    provenance: BlockProvenance

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or not isinstance(self.partition, str) or not self.partition:
            raise SpecificationError("class", "name and partition must be non-empty str")
        v = q(self.variance, f"class {self.name}.variance")
        if v <= 0:
            raise SpecificationError(f"class {self.name}.variance", "positive")
        object.__setattr__(self, "variance", v)
        object.__setattr__(self, "design", tuple(q(x, f"class {self.name}.design") for x in self.design))
        if not isinstance(self.provenance, BlockProvenance):
            raise SpecificationError(f"class {self.name}.provenance", "BlockProvenance required")

    def candidate(self, i: int) -> Candidate:
        return Candidate(f"{self.name}#{i}", self.partition, self.partition, (self.design,), ((self.variance,),),
                         ZERO, self.provenance)


@dataclass(frozen=True)
class YieldOutcome:
    probability: Fraction
    units: tuple  # ((class, count), ...) new evidence units delivered
    reveals: tuple = ()  # ((kind, count), ...) new offers revealed

    def __post_init__(self):
        p = q(self.probability, "yield.probability")
        if not ZERO < p <= ONE:
            raise SpecificationError("yield.probability", "must lie in (0, 1]")
        object.__setattr__(self, "probability", p)
        for field, items in (("units", self.units), ("reveals", self.reveals)):
            clean = tuple(sorted((str(k), int(n)) for k, n in items if n))
            if any(n < 0 for _, n in clean) or len({k for k, _ in clean}) != len(clean):
                raise SpecificationError(f"yield.{field}", "distinct names with nonnegative counts")
            object.__setattr__(self, field, clean)


class YieldModel:
    """Declared costs and outcome distributions per offer kind.

    ``kinds``: {kind: (cost, (YieldOutcome, ...))}. Probabilities of each kind sum to one exactly.
    ``provenance`` says where the declaration comes from (for example, observed deliveries on
    development seeds); it is recorded, not checked."""

    def __init__(self, kinds: dict, *, provenance: str):
        if not isinstance(provenance, str) or not provenance.strip():
            raise SpecificationError("yield_model.provenance", "a declared outcome model needs a stated provenance")
        self.kinds = {}
        for kind, (cost, outcomes) in kinds.items():
            cost = q(cost, f"yield_model[{kind}].cost")
            if cost < 0:
                raise SpecificationError(f"yield_model[{kind}].cost", "nonnegative")
            outcomes = tuple(outcomes)
            if not outcomes or any(not isinstance(o, YieldOutcome) for o in outcomes):
                raise SpecificationError(f"yield_model[{kind}]", "YieldOutcome objects required")
            if sum(o.probability for o in outcomes) != ONE:
                raise SpecificationError(f"yield_model[{kind}]", "probabilities must sum to 1")
            self.kinds[kind] = (cost, outcomes)
        self.provenance = provenance

    def cost(self, kind: str) -> Fraction:
        return self.kinds[kind][0]

    def outcomes(self, kind: str) -> tuple:
        return self.kinds[kind][1]

    def max_units(self, cls: str) -> int:
        return max((dict(o.units).get(cls, 0) for _, outs in self.kinds.values() for o in outs), default=0)

    def canonical(self) -> str:
        return "YieldModel" + canonical(tuple(sorted((k, c, tuple((o.probability, o.units, o.reveals) for o in outs))
                                                     for k, (c, outs) in self.kinds.items())))


class DesignBank:
    """R9D ``PlanningOracle`` over hypothetical class units on an evidence-free base state.

    ``view(counts)`` is the design view of a state holding ``counts`` units of each class (one block
    per unit). Views are cached by the oracle and may be shared across episodes: they depend only on
    designs, covariances, provenance and the query, never on values."""

    def __init__(self, classes, query: AdmissionQuery, *, assumptions, cap: int = 64, policy=None):
        self.classes = tuple(classes)
        if not self.classes or any(not isinstance(c, EvidenceClass) for c in self.classes):
            raise SpecificationError("bank.classes", "EvidenceClass objects required")
        if len({c.name for c in self.classes}) != len(self.classes):
            raise SpecificationError("bank.classes", "duplicate class name")
        if type(cap) is not int or cap < 1:
            raise SpecificationError("bank.cap", "positive int")
        self.cap, self.query = cap, query
        kwargs = {} if policy is None else {"policy": policy}
        base = BunnyNet(len(self.classes[0].design), assumptions=assumptions, **kwargs)
        for pid in sorted({c.partition for c in self.classes}):
            if base.apply(AddPartition(pid)).disposition is not D.COMMITTED:
                raise SpecificationError("bank.partition", f"partition {pid!r} refused")
        self.base_digest = base.state.digest()
        self.oracle = PlanningOracle(base.state, [c.candidate(i) for c in self.classes for i in range(1, cap + 1)],
                                     query)
        self.order = tuple(c.name for c in self.classes)

    def view(self, counts) -> DesignView:
        counts = dict(counts)
        if set(counts) - set(self.order):
            raise SpecificationError("bank.counts", f"unknown class {sorted(set(counts) - set(self.order))}")
        over = {k: n for k, n in counts.items() if n > self.cap}
        if over:
            raise PlanningExhausted(self.cap, max(over.values()))
        return self.oracle.view({f"{c}#{i}" for c, n in counts.items() for i in range(1, n + 1)})

    @property
    def views_computed(self) -> int:
        return len(self.oracle._views)


@dataclass(frozen=True)
class RetrievalBelief:
    counts: tuple = ()  # ((class, n), ...) live plus hypothetical units, n > 0, class order
    available: tuple = ()  # ((kind, n), ...) offers not yet executed, n > 0, sorted by kind
    executed: int = 0
    blocked: bool = False


def _bag(items, order=None) -> tuple:
    merged = {}
    for k, n in items:
        merged[k] = merged.get(k, 0) + n
    keys = sorted(merged, key=(lambda k: order.index(k)) if order else None)
    return tuple((k, merged[k]) for k in keys if merged[k] > 0)


class RetrievalProblem:
    """``ralph.decision`` protocol for acquisition with unknown yield under a declared yield model."""

    def __init__(self, bank: DesignBank, model: YieldModel, rewards: TerminalRewards, budget: int):
        if not isinstance(rewards, TerminalRewards):
            raise SpecificationError("rewards", "TerminalRewards required")
        if type(budget) is not int or budget < 0:
            raise SpecificationError("budget", "nonnegative int")
        unknown = {c for _, outs in model.kinds.values() for o in outs for c, _ in o.units} - set(bank.order)
        if unknown:
            raise SpecificationError("yield_model.units", f"classes {sorted(unknown)} are not declared to the bank")
        self.bank, self.model, self.rewards, self.budget = bank, model, rewards, budget

    def key(self, b: RetrievalBelief):
        return (b.counts, b.available, b.executed, b.blocked)

    def signature(self) -> tuple:
        """Everything the problem's values depend on besides the belief."""
        return (self.bank.query.canonical(), self.bank.base_digest, self.bank.order, self.model.canonical(),
                self.rewards.commit, self.rewards.abstain, self.budget)

    def terminal(self, b: RetrievalBelief):
        if not b.blocked and self.bank.view(b.counts).disposition is D.ADMITTED:
            return self.rewards.commit, "COMMIT"
        return self.rewards.abstain, "ABSTAIN"

    def actions(self, b: RetrievalBelief) -> tuple:
        if b.blocked or b.executed >= self.budget:
            return ()
        return tuple(k for k, n in b.available if n > 0 and k in self.model.kinds)

    def cost(self, b: RetrievalBelief, kind: str) -> Fraction:
        return self.model.cost(kind)

    def outcomes(self, b: RetrievalBelief, kind: str) -> tuple:
        merged, order = {}, []
        for o in self.model.outcomes(kind):
            nb = RetrievalBelief(_bag(b.counts + o.units, self.bank.order),
                                 _bag(b.available + ((kind, -1),) + o.reveals), b.executed + 1, b.blocked)
            if nb not in merged:
                order.append(nb)
                merged[nb] = ZERO
            merged[nb] += o.probability
        return tuple((merged[nb], nb) for nb in order)

    @staticmethod
    def label(kind: str) -> str:
        return f"ACQUIRE({kind})"


class MemoPolicy(Policy):
    """Caches an R9D policy's choice by (problem signature, belief key).

    The R9D policies are deterministic functions of (problem, belief), and the signature plus the
    key determine every value the recursion computes, so a cached choice equals a fresh one (tested).
    ``nodes`` counts the planning nodes of fresh plans only; ``hits`` and ``misses`` are reported."""

    def __init__(self, inner: Policy):
        super().__init__()
        if not isinstance(inner, Policy):
            raise SpecificationError("policy", "an R9D Policy is required")
        self.inner, self.name = inner, inner.name
        self.cache: dict = {}
        self.hits = self.misses = 0

    def choose(self, problem, b):
        key = (problem.signature(), problem.key(b))
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        before = self.inner.nodes
        choice = self.inner.choose(problem, b)
        self.nodes += self.inner.nodes - before
        self.misses += 1
        self.cache[key] = choice
        return choice


# --------------------------------------------------------------------------- the host side

@dataclass(frozen=True)
class EvidenceItem:
    """One delivered evidence unit: its identity (the BunnyNet block id), class, partition, source,
    design row, variance, provenance and observed value. Planning never reads ``value``."""

    item_id: str
    cls: str
    partition: str
    source: str
    design: tuple
    variance: Fraction
    provenance: BlockProvenance
    value: Fraction

    def block(self) -> EvidenceBlock:
        return EvidenceBlock(self.item_id, self.source, (self.design,), ((self.variance,),), (self.value,))


@dataclass(frozen=True)
class Delivery:
    items: tuple  # EvidenceItem, new units only (the host de-duplicates by identity)
    status: str = "DELIVERED"
    blocked: str = ""  # non-empty: the host blocks every commitment (reason)
    detail: tuple = ()  # adapter facts for the step record


@dataclass(frozen=True)
class Finalization:
    """What happens between the last action and the single answer look (adapter-supplied)."""

    query: AdmissionQuery
    revisions: tuple = ()  # BunnyNet transitions applied through BunnyNet.apply before the answer
    abstain: str = ""  # non-empty: abstain with this reason instead of answering
    detail: tuple = ()


def run_hosted_episode(bn: BunnyNet, host, query: AdmissionQuery, rewards: TerminalRewards, policy: Policy, *,
                       bank: DesignBank, model: YieldModel, budget: int, finalize=None,
                       live_check: bool = True) -> Episode:
    """One R9D controller episode against a host whose action yields are unknown in advance.

    ``host`` offers ``offers() -> (Offer, ...)`` (not yet executed, deterministic order) and
    ``execute(oid) -> Delivery``. ``bank.query`` must equal ``query``: planning admits what the
    episode will be asked to admit. ``finalize(bn) -> Finalization`` may replace the answer query
    and apply revisions after the last action (a data look of its own, declared by the caller)."""
    if bank.query != query:
        raise SpecificationError("bank.query", "planning must use the episode's admission query")
    steps, cost, executed, nodes0 = [], ZERO, 0, policy.nodes
    counts, blocked, limited = {}, "", False
    rewards_problem = RetrievalProblem(bank, model, rewards, budget)

    def belief(offers) -> RetrievalBelief:
        return RetrievalBelief(_bag(counts.items(), bank.order), _bag((o.kind, 1) for o in offers), executed,
                               bool(blocked))

    def abstain(reason, looks=0):
        return Episode(policy.name, tuple(steps), Act.ABSTAIN, reason, cost, rewards.abstain, None, None, looks, "",
                       policy.nodes - nodes0, limited)

    while True:
        offers = tuple(host.offers())
        b = belief(offers)
        try:
            choice = policy.choose(rewards_problem, b)
        except PlanningExhausted as e:
            limited = True
            return abstain(f"RESOURCE_EXHAUSTED: {e}")
        if choice is None:
            break
        if choice not in rewards_problem.actions(b):
            raise SpecificationError("policy", f"{policy.name} chose infeasible action {choice!r}")
        offer = next(o for o in offers if o.kind == choice)  # adapter: first offer of the chosen kind
        delivery = host.execute(offer.oid)
        executed += 1
        cost += model.cost(choice)
        for item in delivery.items:
            out = bn.apply(AddEvidence(item.partition, item.block(), item.provenance))
            if out.disposition is not D.COMMITTED:
                raise PlanningModelMismatch(f"delivered unit {item.item_id} refused: {out.disposition.value}")
            counts[item.cls] = counts.get(item.cls, 0) + 1
        if delivery.blocked and not blocked:
            blocked = delivery.blocked
        steps.append(Step(Act.ACQUIRE, offer.oid, model.cost(choice), delivery.status,
                          (("controller_choice", choice), ("adapter_offer", offer.oid),
                           ("units", len(delivery.items))) + tuple(delivery.detail)))
        if live_check:
            try:
                planned = bank.view(_bag(counts.items(), bank.order))
            except PlanningExhausted as e:
                limited = True
                return abstain(f"RESOURCE_EXHAUSTED: {e}")
            live = DesignView.of(bn.assess(query), None, None)  # the estimate is discarded here
            fields = ("disposition", "identifiability", "variance", "bias_rational", "bias_sqrt_terms",
                      "k_squared", "radius_upper")
            diff = [f for f in fields if getattr(planned, f) != getattr(live, f)]
            if diff:
                raise PlanningModelMismatch(f"planned and live design views differ in {diff}")
    limited = limited or bank.oracle.resource_limited
    if blocked:
        return abstain(f"HOST_BLOCKED: {blocked}")
    try:
        view = bank.view(_bag(counts.items(), bank.order))
    except PlanningExhausted as e:
        return abstain(f"RESOURCE_EXHAUSTED: {e}")
    if view.disposition is not D.ADMITTED:
        return abstain(view.disposition.value + (f": {view.obligation}" if view.obligation else ""))

    def commit(out, rep):
        return Episode(policy.name, tuple(steps), Act.COMMIT, D.ADMITTED.value, cost, rewards.commit,
                       out.detail("estimate"), out.detail("radius_upper"), 1,
                       rep.coverage_claim + "; " + HOSTED_SCOPE + "; " + DESIGN_DETERMINED_SCOPE,
                       policy.nodes - nodes0, limited)

    return _answer(bn, query, finalize, steps, abstain, commit)


def _answer(bn: BunnyNet, query: AdmissionQuery, finalize, steps: list, abstain, commit) -> Episode:
    """The answer discipline shared by the controller and the direct path, after the last action on an
    admitted design: the caller's declared finalization (revisions and the answer query), then the
    single look at observed values: ``BunnyNet.admit`` and ``BunnyNet.commit_answer`` on the live state."""
    answer = query
    if finalize is not None:
        fin = finalize(bn)
        if fin.detail:
            steps.append(Step(Act.CONTINUE, None, ZERO, "FINALIZE", tuple(fin.detail)))
        for t in fin.revisions:
            out = bn.apply(t)
            steps.append(Step(Act.REVISE, type(t).__name__, ZERO, out.disposition.value,
                              (("transition", t.canonical()),)))
            if out.disposition is not D.COMMITTED:
                return abstain(f"REVISION_{out.disposition.value}", 1)
        if fin.abstain:
            return abstain(fin.abstain, 1)
        answer = fin.query
    rep, cert = bn.admit(answer)  # the single look at observed values
    if cert is None:
        return abstain(f"LIVE_{rep.disposition.value}", 1)
    out = bn.commit_answer(answer, cert)
    if out.disposition is not D.COMMITTED:
        return abstain(f"ANSWER_{out.disposition.value}", 1)
    steps.append(Step(Act.COMMIT, None, ZERO, out.disposition.value, out.details))
    return commit(out, rep)


DIRECT_SCOPE = ("DIRECT: acquisitions in the host's declared order until the live state was admitted; no planner "
                "was constructed or searched; the stopping test is the live assessment's disposition, which is "
                "design-determined")


def run_direct_episode(bn: BunnyNet, host, query: AdmissionQuery, rewards: TerminalRewards, *, budget: int, cost,
                       finalize=None, name: str = "direct") -> Episode:
    """The R11A direct path: the planner-free counterpart of ``run_hosted_episode``.

    While the live state's own assessment of ``query`` is not ADMITTED (its disposition does not depend
    on observed values), execute the host's first offer, up to ``budget`` actions, each at the declared
    ``cost``. Then the same answer discipline (``_answer``): optional finalization, one ``admit`` and one
    ``commit_answer``. Nothing here builds a ``DesignBank`` or calls ``ralph.decision``.

    The stopping-rule certificate (``ralph.dispatch``, D1) needs at most one evidence kind on offer at
    every step. The runner checks it before every action; if two kinds are offered it abstains with
    DIRECT_PRECONDITION_VIOLATED and acquires nothing more. A delivered unit that BunnyNet refuses ends
    the episode with an abstention (fail closed); the controller raises ``PlanningModelMismatch`` there."""
    if not isinstance(rewards, TerminalRewards):
        raise SpecificationError("rewards", "TerminalRewards required")
    if type(budget) is not int or budget < 0:
        raise SpecificationError("budget", "nonnegative int")
    cost = q(cost, "cost")
    if cost < 0:
        raise SpecificationError("cost", "nonnegative")
    steps, executed, blocked = [], 0, ""
    total = [ZERO]

    def abstain(reason, looks=0):
        return Episode(name, tuple(steps), Act.ABSTAIN, reason, total[0], rewards.abstain, None, None, looks, "", 0,
                       False)

    while True:
        rep = bn.assess(query)  # design-determined: the estimate is not read
        if rep.disposition is D.ADMITTED or blocked or executed >= budget:
            break
        offers = tuple(host.offers())
        if not offers:
            break
        kinds = sorted({o.kind for o in offers})
        if len(kinds) > 1:
            return abstain(f"DIRECT_PRECONDITION_VIOLATED: {len(kinds)} evidence kinds offered ({','.join(kinds)}); "
                           "the stopping-rule certificate needs at most one")
        offer = offers[0]
        delivery = host.execute(offer.oid)
        executed += 1
        total[0] += cost
        for item in delivery.items:
            out = bn.apply(AddEvidence(item.partition, item.block(), item.provenance))
            if out.disposition is not D.COMMITTED:
                steps.append(Step(Act.ACQUIRE, offer.oid, cost, delivery.status, (("refused", item.item_id),)))
                return abstain(f"EVIDENCE_REFUSED: {item.item_id}: {out.disposition.value}")
        if delivery.blocked and not blocked:
            blocked = delivery.blocked
        steps.append(Step(Act.ACQUIRE, offer.oid, cost, delivery.status,
                          (("direct_offer", offer.oid), ("units", len(delivery.items))) + tuple(delivery.detail)))
    if blocked:
        return abstain(f"HOST_BLOCKED: {blocked}")
    if rep.disposition is not D.ADMITTED:
        return abstain(rep.disposition.value + (f": {rep.obligation}" if rep.obligation else ""))

    def commit(out, rep):
        return Episode(name, tuple(steps), Act.COMMIT, D.ADMITTED.value, total[0], rewards.commit,
                       out.detail("estimate"), out.detail("radius_upper"), 1,
                       rep.coverage_claim + "; " + DIRECT_SCOPE + "; " + DESIGN_DETERMINED_SCOPE, 0, False)

    return _answer(bn, query, finalize, steps, abstain, commit)


__all__ = ["DIRECT_SCOPE", "DesignBank", "Delivery", "EvidenceClass", "EvidenceItem", "Finalization", "HOSTED_SCOPE",
           "MemoPolicy", "Offer", "PlanningModelMismatch", "RetrievalBelief", "RetrievalProblem", "YieldModel",
           "YieldOutcome", "run_direct_episode", "run_hosted_episode"]
