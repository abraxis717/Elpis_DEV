"""Bounded opt-in active coupling (R9F): RALPH acquires typed evidence through ``Session.select``.

Permitted Tower operation. Exactly one: ``Session.select``. It is read-only with respect to the
context (the Session asserts an unchanged stamp), does not advance the token clock, and increments
the diagnostic counter ``revision_checks`` (MECHANISM_LEDGER 2.6). ``TowerRetriever`` is the only
caller. It receives the session and a host-supplied ``encode`` callable that turns query bytes into
the Tower's token tensor, so RALPH still imports neither torch nor the Tower. It checks the clock
before and after every call, enforces a per-task select budget and counts calls, HARP posting
visits and pages. Nothing here writes tokens, touches tensors, recurrent state, the index or the
APRA ``control`` slot.

Declared record adapter. Pages of the archive are owned bytes, not neural outputs. A page is read
as evidence only if it matches a restricted grammar that is also a valid typed record of the
Tower's own fixture grammar:

    MEASUREMENT  "<ENT> val: <integer> src: <SS><k>"   one reading k of source SS about ENT
    ALIAS        "Key <ALIAS> links to <ENT>"          readings under ALIAS are about ENT

and the reading is interpreted through a ``SourceDeclaration``: z = theta(ENT) + eta + eps with
Var(eps) = variance and |eta| <= bias_bound (or no systematic perturbation for a clean source).
The declarations are inputs, not findings. A source without a declaration is exploratory only: it
is never entered into BunnyNet (entered with unbounded provenance, it would make every estimator
it influences UNCERTIFIED_EVIDENCE).

Policies (all use the same retrieval primitive and adapter, and are compared in R9F):

* ``single_pool``: one select; every declared reading of the entity in hand (readings under an
  alias count when the alias link arrived in the same select), one block per page (mirrored pages
  count again); one fixed-time admission.
* ``follow_pool``: as ``single_pool`` but follows every alias link once found.
* ``empirical``: follows aliases, de-duplicates readings, ignores declarations; commits the sample
  mean with radius 2 s / sqrt(n) when n >= 2 and the radius is within tolerance. A common heuristic,
  not a certified procedure.
* ``ralph_no_check``: RALPH retrieval (stop as soon as the design is admitted, value-blind;
  de-duplicated readings; undeclared sources excluded) and one fixed-time admission.
* ``ralph_check_abstain``: as ``ralph_no_check``, plus the consistency test below; any
  inconsistent pair means abstain. The only estimator ever reported is the all-sources one, so its
  fixed-time coverage is unchanged: the test can only remove commitments (P(commit and miss) <=
  P(miss) <= alpha under the declarations).
* ``ralph_resolve``: as ``ralph_no_check``, plus contradiction resolution. After the single data
  look, every pair of declared sources is tested for consistency with their declarations (exact
  rational test, Bonferroni over pairs at ``ALPHA_TEST``). Under the declared adjudication
  assumption that at most one source violates its declaration, a source that is the common
  endpoint of at least two inconsistent pairs while no other pair is inconsistent (a star in the
  inconsistency graph) is revoked through BunnyNet; any other pattern of inconsistency is
  unresolved and the answer is abstained. (Under that assumption a star around an honest source
  needs a false edge between two honest sources, which has probability at most ``ALPHA_TEST``.)
  The reported estimator is one member of a family fixed before the data look (all sources =
  look 1, then all sources but one, bias-declared sources first), admitted under BunnyNet's
  UNION_SCHEDULE at that member's look index, so the union bound covers the data-dependent choice
  among members, conditional on the declarations of the sources the member uses. Its retrieval
  stop rule uses the union look-1 admission.

Retrieval decisions never read values: the design admission that stops retrieval depends only on
designs, covariances and provenance (DESIGN_DETERMINED_SCOPE), and is computed on placeholder zeros.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from ..bunnynet import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE, LINEAR_MODEL,
                        NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, AddEvidence, AddPartition, AdmissionQuery,
                        BunnyNet, CoverageSpec, Disposition as D, EvidenceBlock, RevokeSource)
from ..bunnynet.contracts import BiasModel
from ..bunnynet.exact import SpecificationError, q
from ..bunnynet.provenance import BlockProvenance
from ..contracts import Act, Step
from .tower_contract import ContractViolation, clock_of, plain

PAGE = 32
MEASUREMENT = re.compile(rb"([A-Z]{5}) val: ([0-9]{1,6}) src: ([A-Z]{2})([0-9]{1,3}) *")
ALIAS = re.compile(rb"Key ([A-Z]{5}) links to ([A-Z]{5}) *")
ASSUMPTIONS = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
               BOUNDED_SYSTEMATIC_PERTURBATION)
ALPHA_TEST = Fraction(1, 20)
ADJUDICATION_ASSUMPTION = "AT_MOST_ONE_SOURCE_VIOLATES_ITS_DECLARATION"
POLICIES = ("single_pool", "follow_pool", "empirical", "ralph_no_check", "ralph_check_abstain", "ralph_resolve")
CHECK_MODE = {"ralph_no_check": None, "ralph_check_abstain": "abstain", "ralph_resolve": "resolve"}


class SelectBudgetExhausted(RuntimeError):
    """The per-task select budget is spent. A resource limit, not a statement about the task."""


@dataclass(frozen=True)
class SourceDeclaration:
    source: str
    variance: Fraction
    bias_bound: Fraction | None  # None: clean (NO_SYSTEMATIC_PERTURBATION declared for this source)
    justification: str

    def __post_init__(self):
        if not re.fullmatch(r"[A-Z]{2}", self.source or ""):
            raise SpecificationError("declaration.source", "two uppercase letters")
        v = q(self.variance, "declaration.variance")
        if v <= 0:
            raise SpecificationError("declaration.variance", "positive")
        object.__setattr__(self, "variance", v)
        if self.bias_bound is not None:
            b = q(self.bias_bound, "declaration.bias_bound")
            if b < 0:
                raise SpecificationError("declaration.bias_bound", "nonnegative")
            object.__setattr__(self, "bias_bound", b)
        if not isinstance(self.justification, str) or not self.justification.strip():
            raise SpecificationError("declaration.justification", "a declaration needs a written justification")

    def provenance(self) -> BlockProvenance:
        if self.bias_bound is None:
            return BlockProvenance(clean=True)
        return BlockProvenance(bias=BiasModel(((1,),), self.bias_bound, self.justification))


@dataclass(frozen=True)
class Reading:
    entity: str  # the name the page uses (the entity or one of its aliases)
    value: int
    source: str
    index: int
    address: int

    @property
    def key(self) -> tuple:
        return (self.source, self.index)


@dataclass(frozen=True)
class AliasLink:
    alias: str
    entity: str
    address: int


@dataclass(frozen=True)
class Task:
    entity: str
    u_max: Fraction
    alpha: Fraction = Fraction(1, 4)
    select_budget: int = 4

    def __post_init__(self):
        if not re.fullmatch(r"[A-Z]{5}", self.entity or ""):
            raise SpecificationError("task.entity", "five uppercase letters")
        object.__setattr__(self, "u_max", q(self.u_max, "task.u_max"))
        object.__setattr__(self, "alpha", q(self.alpha, "task.alpha"))
        if type(self.select_budget) is not int or self.select_budget < 1:
            raise SpecificationError("task.select_budget", "positive int")


@dataclass
class Outcome:
    policy: str
    entity: str
    decision: str = "ABSTAIN"  # COMMIT or ABSTAIN
    reason: str = ""
    estimate: Fraction | float | None = None
    radius: Fraction | float | None = None
    coverage: str = ""
    selects: int = 0
    visits: int = 0
    pages: int = 0
    readings_used: int = 0
    distinct_readings: int = 0  # distinct (source, index) attributed to the entity, declared or not
    sources_used: tuple = ()
    duplicates_skipped: int = 0
    duplicates_counted: int = 0
    aliases_followed: int = 0
    undeclared_excluded: int = 0
    inconsistent_pairs: tuple = ()
    revoked: str | None = None
    member_look: int | None = None
    audit_commits: int = 0
    assessments: int = 0  # BunnyNet assess / admit / commit_answer evaluations (internal reasoning cost)
    refused_records: int = 0  # select records outside the archived evidence extent or incomplete
    steps: list = field(default_factory=list)  # R9D action vocabulary: ACQUIRE, REVISE, COMMIT, ABSTAIN
    notes: list = field(default_factory=list)


class TowerRetriever:
    """The one permitted Tower operation, with clock checks, a budget and cost counters.

    Only complete ASCII pages that lie inside the archived evidence extent
    ``[raw.oldest, evidence_end)`` are returned. Records outside it (the user's active turn, a
    pinned instruction prefix, a partial tail page) are counted in ``refused`` and never read as
    evidence."""

    def __init__(self, session, encode, *, budget: int):
        if type(budget) is not int or budget < 1:
            raise SpecificationError("retriever.budget", "positive int")
        self.session = session
        self.encode = encode
        self.budget = budget
        self.calls = 0
        self.visits = 0
        self.pages = 0
        self.refused = 0

    def select(self, query: bytes) -> tuple:
        if not isinstance(query, bytes) or not 3 <= len(query) <= 256:
            raise SpecificationError("query", "3 to 256 bytes")
        if self.calls >= self.budget:
            raise SelectBudgetExhausted(f"select budget {self.budget} spent")
        before = clock_of(self.session)
        ids, visits, records = self.session.select(self.encode(query))
        if clock_of(self.session) != before:
            raise ContractViolation("Session.select moved the token clock")
        self.calls += 1
        self.visits += int(visits)
        pages = []
        for address, tokens in plain(records):
            address = int(address)
            if not before.raw_oldest <= address <= before.evidence_end - PAGE:
                self.refused += 1
                continue
            values = _flatten(tokens)
            # select returns up to two tokens of left context, clipped at the archive origin
            page = values[address - max(before.raw_oldest, address - 2):]
            if len(page) == PAGE and all(type(v) is int and 0 <= v <= 127 for v in page):
                pages.append((address, bytes(page)))
            else:
                self.refused += 1
        self.pages += len(pages)
        return tuple(pages)


def _flatten(x) -> list:
    if isinstance(x, tuple):
        out = []
        for v in x:
            out.extend(_flatten(v))
        return out
    return [x]


def parse_pages(pages) -> tuple:
    readings, links = [], []
    for address, page in pages:
        m = MEASUREMENT.fullmatch(page)
        if m:
            readings.append(Reading(m[1].decode(), int(m[2]), m[3].decode(), int(m[4]), address))
            continue
        m = ALIAS.fullmatch(page)
        if m:
            links.append(AliasLink(m[1].decode(), m[2].decode(), address))
    return readings, links


# --------------------------------------------------------------------------- evidence gathering

@dataclass
class Gathered:
    readings: list
    names: tuple = ()
    duplicates_skipped: int = 0
    duplicates_counted: int = 0
    conflicting: set = field(default_factory=set)
    aliases_followed: int = 0
    budget_exhausted: bool = False


def alias_closure(entity: str, links) -> tuple:
    """The entity and every name linked to it, directly or through other aliases, in discovery order.

    Only links *into* a known name are followed ("Key A links to E" makes A a name of E)."""
    names, grew = [entity], True
    while grew:
        grew = False
        for link in links:
            if link.entity in names and link.alias not in names:
                names.append(link.alias)
                grew = True
    return tuple(names)


def attribute(pages: dict, entity: str, *, dedup: bool) -> Gathered:
    """Readings about ``entity`` among the pages in hand (address -> bytes), in address order.

    A reading is identified by (source, index). With ``dedup`` the first page of a reading counts
    and later copies are skipped; without it every copy counts. Copies with different values mark
    their source as conflicting either way."""
    readings, links = parse_pages(sorted(pages.items()))
    names = alias_closure(entity, links)
    g = Gathered([], names)
    first = {}
    for r in readings:
        if r.entity not in names:
            continue
        prev = first.get(r.key)
        if prev is not None:
            if prev.value != r.value:
                g.conflicting.add(r.source)
            if dedup:
                g.duplicates_skipped += 1
                continue
            g.duplicates_counted += 1
        else:
            first[r.key] = r
        g.readings.append(r)
    return g


def gather(retriever: TowerRetriever, entity: str, *, follow: str, dedup: bool, stop=None, log=None) -> Gathered:
    """Query the entity, then (``follow``) its aliases: 'none' (one select), 'all' (every alias
    found) or 'needed' (until ``stop(readings)`` holds). Evidence is re-derived from all pages in
    hand after each select, so readings that arrived before their alias link was found count.
    Each select is appended to ``log`` as an R9D ``Step(ACQUIRE, "select:<name>", 1, ...)``."""
    if follow not in ("none", "all", "needed"):
        raise SpecificationError("follow", "none, all or needed")
    pages, queried, exhausted = {}, [], False
    g = Gathered([], (entity,))
    while True:
        name = next((n for n in g.names if n not in queried), None)
        if name is None or (queried and follow == "none"):
            break
        try:
            got = retriever.select(name.encode() + b" val")
        except SelectBudgetExhausted:
            exhausted = True
            if log is not None:
                log.append(Step(Act.ACQUIRE, f"select:{name}", Fraction(0), "SELECT_BUDGET_EXHAUSTED"))
            break
        queried.append(name)
        pages.update(got)  # the same page from two selects is one page
        held = len(g.readings)
        g = attribute(pages, entity, dedup=dedup)
        if log is not None:
            log.append(Step(Act.ACQUIRE, f"select:{name}", Fraction(1), "SELECTED",
                            (("pages", len(got)), ("new_readings", len(g.readings) - held))))
        if follow == "needed" and stop is not None and stop(g.readings):
            break
    g.aliases_followed = max(0, len(queried) - 1)
    g.budget_exhausted = exhausted
    return g


# --------------------------------------------------------------------------- BunnyNet helpers

def _bunnynet(readings, registry, *, values: bool, block_id) -> BunnyNet:
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    for source in sorted({r.source for r in readings}):
        if bn.apply(AddPartition(source)).disposition is not D.COMMITTED:
            raise RuntimeError(f"partition {source} refused")
    for r in readings:
        decl = registry[r.source]
        block = EvidenceBlock(block_id(r), r.source, ((1,),), ((decl.variance,),), (r.value if values else 0,))
        out = bn.apply(AddEvidence(r.source, block, decl.provenance()))
        if out.disposition is not D.COMMITTED:
            raise RuntimeError(f"evidence {block.block_id} refused: {out.disposition.value} {out.obligation}")
    return bn


def _reading_id(r: Reading) -> str:
    return f"{r.source}{r.index}"


def _page_id(r: Reading) -> str:
    return f"page{r.address}"


def _query(task: Task, *, look: int = 1, union: bool = False) -> AdmissionQuery:
    cov = (CoverageSpec("CHEBYSHEV", task.alpha, "UNION_SCHEDULE", look, True) if union
           else CoverageSpec("CHEBYSHEV", task.alpha))
    return AdmissionQuery("identity", (1,), task.u_max, cov)


def family_order(sources, registry) -> tuple:
    """Pre-declared (before the data look) order of leave-one-out members: bias-declared sources first."""
    return tuple(sorted(sources, key=lambda s: (registry[s].bias_bound is None, s)))


def consistency_edges(readings, registry, *, alpha_test: Fraction = ALPHA_TEST) -> tuple:
    """Pairs of sources whose estimates are inconsistent with their declarations (exact test).

    For sources i, j with estimates t_i, t_j, variances V_i, V_j and bias bounds B_i, B_j, under the
    declarations E[t_i - t_j] lies in [-(B_i + B_j), B_i + B_j] and Var = V_i + V_j (independent
    partitions), so by Chebyshev P(|t_i - t_j| - B_i - B_j > k sqrt(V_i + V_j)) <= 1/k^2. With
    k^2 = pairs / alpha_test the chance of any false edge is at most alpha_test (Bonferroni).
    """
    by = {}
    for r in readings:
        by.setdefault(r.source, []).append(r)
    sources = sorted(by)
    pairs = [(a, b) for i, a in enumerate(sources) for b in sources[i + 1:]]
    if not pairs:
        return (), {}
    k2 = Fraction(len(pairs)) / alpha_test
    stats = {}
    for s in sources:
        rep = _bunnynet(by[s], registry, values=True, block_id=_reading_id).assess(
            AdmissionQuery("identity", (1,), 10 ** 9, CoverageSpec("CHEBYSHEV", Fraction(1, 2))))
        if rep.estimate is None or rep.bias_sqrt_terms:
            raise RuntimeError(f"source {s}: no rational single-source estimate")
        stats[s] = (rep.estimate, rep.variance, rep.bias_rational or Fraction(0))
    edges = []
    for a, b in pairs:
        (ta, va, ba), (tb, vb, bb) = stats[a], stats[b]
        dev = abs(ta - tb) - ba - bb
        if dev > 0 and dev * dev > k2 * (va + vb):
            edges.append((a, b))
    return tuple(edges), stats


def adjudicate(edges, sources) -> tuple:
    """(revoked source or None, resolved). A star with >= 2 edges names its centre; one edge or
    any other pattern cannot be resolved under the single-violation assumption."""
    if not edges:
        return None, True
    nodes = sorted({x for e in edges for x in e})
    centres = [n for n in nodes if all(n in e for e in edges)]
    if len(edges) >= 2 and len(centres) == 1 and len(sources) >= 3:
        return centres[0], True
    return None, False


# --------------------------------------------------------------------------- policies

def run_policy(policy: str, session, encode, task: Task, registry: dict) -> Outcome:
    if policy not in POLICIES:
        raise SpecificationError("policy", f"one of {POLICIES}")
    retriever = TowerRetriever(session, encode, budget=task.select_budget)
    out = Outcome(policy, task.entity)
    try:
        if policy in ("single_pool", "follow_pool"):
            g = gather(retriever, task.entity, follow="none" if policy == "single_pool" else "all", dedup=False,
                       log=out.steps)
            _pooled(out, g, task, registry)
        elif policy == "empirical":
            g = gather(retriever, task.entity, follow="all", dedup=True, log=out.steps)
            _empirical(out, g, task)
        else:
            def admitted_by_design(readings):
                declared = [r for r in readings if r.source in registry]
                if not declared:
                    return False
                bn = _bunnynet(declared, registry, values=False, block_id=_reading_id)
                out.assessments += 1
                return bn.assess(_query(task, union=policy == "ralph_resolve")).disposition is D.ADMITTED
            g = gather(retriever, task.entity, follow="needed", dedup=True, stop=admitted_by_design, log=out.steps)
            _ralph(out, g, task, registry, check=CHECK_MODE[policy])
        out.steps.append(Step(Act.COMMIT if out.decision == "COMMIT" else Act.ABSTAIN, None, Fraction(0),
                              out.reason.split(":")[0].split(" ")[0]))
    finally:
        out.selects, out.visits, out.pages = retriever.calls, retriever.visits, retriever.pages
        out.refused_records = retriever.refused
    return out


def _declared(out: Outcome, g: Gathered, registry: dict) -> list:
    declared = [r for r in g.readings if r.source in registry]
    out.undeclared_excluded = len(g.readings) - len(declared)
    out.distinct_readings = len({r.key for r in g.readings})
    out.duplicates_skipped, out.duplicates_counted = g.duplicates_skipped, g.duplicates_counted
    out.aliases_followed = g.aliases_followed
    out.readings_used = len(declared)
    out.sources_used = tuple(sorted({r.source for r in declared}))
    return declared


def _admit_and_commit(out: Outcome, bn: BunnyNet, query: AdmissionQuery) -> None:
    rep, cert = bn.admit(query)
    out.assessments += 1
    out.coverage = rep.coverage_claim
    if cert is None:
        out.reason = rep.disposition.value + (f": {rep.obligation}" if rep.obligation else "")
        out.estimate, out.radius = rep.estimate, rep.radius_upper
        return
    result = bn.commit_answer(query, cert)  # re-verifies the admission on the live state
    out.assessments += 1
    if result.disposition is not D.COMMITTED:
        out.reason = "COMMIT_REFUSED: " + result.disposition.value
        return
    out.decision, out.reason = "COMMIT", "ADMITTED"
    out.estimate, out.radius = rep.estimate, rep.radius_upper
    # audit entries are (epoch, kind, disposition, obligation); count committed answers
    out.audit_commits = sum(1 for _, kind, disp, _ in bn.audit_log() if kind == "ANSWER" and disp == D.COMMITTED.value)


def _pooled(out: Outcome, g: Gathered, task: Task, registry: dict) -> None:
    declared = _declared(out, g, registry)
    if not declared:
        out.reason = "NO_DECLARED_EVIDENCE"
        return
    _admit_and_commit(out, _bunnynet(declared, registry, values=True, block_id=_page_id), _query(task))


def _empirical(out: Outcome, g: Gathered, task: Task) -> None:
    values = [r.value for r in g.readings]
    out.readings_used, out.duplicates_skipped = len(values), g.duplicates_skipped
    out.distinct_readings = len({r.key for r in g.readings})
    out.aliases_followed = g.aliases_followed
    out.sources_used = tuple(sorted({r.source for r in g.readings}))
    out.coverage = "HEURISTIC_EMPIRICAL_2SE (no declared model; not a certified statement)"
    if len(values) < 2:
        out.reason = "FEWER_THAN_TWO_READINGS"
        return
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    radius = 2 * sd / math.sqrt(len(values))
    out.estimate, out.radius = mean, radius
    if radius <= float(task.u_max):
        out.decision, out.reason = "COMMIT", "EMPIRICAL_RADIUS_WITHIN_TOLERANCE"
    else:
        out.reason = "EMPIRICAL_RADIUS_TOO_WIDE"


def _ralph(out: Outcome, g: Gathered, task: Task, registry: dict, *, check: str | None) -> None:
    declared = _declared(out, g, registry)
    if g.budget_exhausted:
        out.notes.append("select budget exhausted during retrieval")
    if not declared:
        out.reason = "NO_DECLARED_EVIDENCE" + (" (undeclared sources are exploratory only)" if g.readings else "")
        return
    if g.conflicting & set(out.sources_used):
        out.reason = "CONFLICTING_DUPLICATE_READING: " + ",".join(sorted(g.conflicting))
        return
    bn = _bunnynet(declared, registry, values=True, block_id=_reading_id)
    if check is None:
        _admit_and_commit(out, bn, _query(task))
        return
    sources = out.sources_used
    edges, _ = consistency_edges(declared, registry)
    out.assessments += len(sources)
    out.inconsistent_pairs = edges
    if check == "abstain":
        if edges:
            out.reason = "CONTRADICTION_DETECTED: " + ";".join(f"{a}~{b}" for a, b in edges)
            return
        _admit_and_commit(out, bn, _query(task))
        return
    revoked, resolved = adjudicate(edges, sources)
    if not resolved:
        out.reason = f"CONTRADICTION_UNRESOLVED under {ADJUDICATION_ASSUMPTION}: " + ";".join(f"{a}~{b}" for a, b in edges)
        return
    look = 1
    if revoked is not None:
        look = 2 + family_order(sources, registry).index(revoked)
        result = bn.apply(RevokeSource(revoked))
        out.steps.append(Step(Act.REVISE, f"RevokeSource:{revoked}", Fraction(0), result.disposition.value,
                              (("inconsistent_pairs", edges), ("member_look", look))))
        if result.disposition is not D.COMMITTED:
            out.reason = "REVOCATION_REFUSED: " + result.disposition.value
            return
        out.revoked = revoked
        out.sources_used = tuple(s for s in sources if s != revoked)
        out.readings_used = sum(1 for r in declared if r.source != revoked)
    out.member_look = look
    _admit_and_commit(out, bn, _query(task, look=look, union=True))
