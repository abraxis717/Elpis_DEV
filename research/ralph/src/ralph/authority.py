"""R11B: epistemic authority, provenance dependency and model scope.

This module extends the R10D declaration ledger (``discriminative.declaration_ledger``); it is not a
second provenance system. BunnyNet's state stays the record of the evidence (sources, partitions,
blocks and their declared bias provenance), and the R10D ``Instrument`` stays the record of each
source's observation semantics: its design row on (theta, c), its variance, its nuisance direction
(the chain offset c) and its bias bound. R11B adds two things: the *authority* behind each declaration
and the dependency structure between declarations. It then re-reads the R10D tests in that light.

Declaration record
------------------
``bind(instrument, authority)`` binds an R10D instrument to its ``Authority`` under one digest. The
instrument is None for a reference that delivers no evidence here. The record holds:

* the source identity (``subject``) and its observation semantics (the instrument's row and chain);
* the calibration reference (``calibrated_against``), or a declared root of trust (``root``);
* the variance, nuisance direction and bias bound (the instrument's own fields);
* the independence claims (``independent_of``), the declared provenance edges (``edges``) and the
  claim that those edges are complete (``provenance_complete``);
* the applicability scope (``scope``, the regimes it applies to), the validity period
  (``valid_from`` and ``valid_until``, in epochs) and the ``revision``;
* the supporting records (``support``: identities, which are data, not proof) and the assumption
  dependencies (``depends_on``).

The verification status is not part of the record. ``authority_ledger`` computes it from BunnyNet's
evidence, the declared family's tests and the declarations. A caller supplies neither the status nor
the ledger: ``authority_admit`` computes the ledger itself on the live state.

Statuses
--------
CALLER_DECLARED        Nothing in the evidence bears on it, or the evidence cannot test it. It rests
                       on the declaration. A root of trust rests on the caller by definition.
UNSUPPORTED            The support it claims fails: a circular calibration; tests only against copies or
                       derivatives of itself; declared complete provenance that the evidence contradicts
                       (identical readings with another reference, undeclared); or a dependency on a
                       failed declaration.
EVIDENCE_CONSISTENT    Tested without contradiction, but not against a reference whose separation from
                       it is supported. Consistency is not correctness.
REFERENCE_SUPPORTED    Tested without contradiction against a reference whose own calibration traces to
                       a declared root of trust, valid at the epoch and in scope for the regime, with
                       supported separation from the subject. It is conditional on that root and on
                       the declared provenance being complete.
REFUTED                Contradicted, with the fault attributable. For an instrument: R10D eliminated
                       every explanation that relies on it. For the chain: more separated authority
                       units contradict it than the declared fault budget allows to be wrong.
EXPIRED                Its validity period, or one on its calibration trace, does not cover the epoch,
                       and no current reference test re-establishes it.
CONFLICTING_AUTHORITY  It and an authority disagree, and the fault cannot be attributed. A calibration that
                       is lapsed or circular has no current authority to set against a separated, traced
                       reference: when the two disagree, the disagreement is attributed to the lapsed or
                       circular calibration (EXPIRED or UNSUPPORTED), and the reference is not impugned.
UNKNOWN                There is no authority record, or the declared family was refuted (its scope is
                       in doubt).

R10D names. Every row keeps the R10D status as ``historical``. R10D's EXTERNALLY_CALIBRATED said
that a declaration was tested without contradiction against an instrument on another chain. That is
not authority: R11B grants REFERENCE_SUPPORTED only under the conditions above. EVIDENCE_BACKED
maps to EVIDENCE_CONSISTENT. UNVERIFIED maps by its basis: NOT_TESTED to CALLER_DECLARED,
CONTESTED to CONFLICTING_AUTHORITY, and FAMILY_REFUTED to UNKNOWN.

Dependency graph
----------------
Edges (``EDGE_KINDS``) have three origins:

* the declarations: ``Authority.edges`` and calibration links;
* the model: field instruments on one chain share its offset (COMMON_NUISANCE);
* the evidence: two references whose aligned readings are identical, at least
  ``MIRROR_MIN_READINGS`` of them (MIRRORED).

An evidence edge that no declared edge covers contradicts the complete provenance that both of its
ends declared. The evidence cannot tell which of the two copied the other, so neither can lend or
receive support.

The relation of two subjects is one of four:

* KNOWN_DEPENDENT: an edge joins them, one lies on the other's calibration trace, or their traces
  share a reference that is not a root of trust;
* SUPPORTED_SEPARATION: none of the above holds, both declare complete provenance that is not
  contradicted, and both trace to roots;
* DECLARED_INDEPENDENT: none of the above holds, and one declares independence of the other;
* UNKNOWN: otherwise. The absence of a known dependency edge does not establish independence.

A test against a partner joined by a data edge (``DATA_EDGES``: MIRRORED, DERIVED, SHARED_ORIGIN,
PREPROCESSING) carries no evidential weight. A test against a partner that shares only a calibration
(a common nuisance, or a calibration reference) is consistency evidence: it can test the declared
relative bias, but not the shared component. Subjects joined by KNOWN_DEPENDENT relations form one
authority unit, and a unit counts once. Copies, mirrors and derived sources of one reference are one
authority, however many of them agree. Majority agreement is not authority.

Evidence edges are only ever subtracted from authority. A spurious MIRRORED edge can remove support,
but it cannot create any. An undeclared dependency that leaves no identical readings is not detected
(``AUTHORITY_SCOPE``).

Model scope and three-question admission
----------------------------------------
``ScopeContract`` records an answer's scope:

* the explanations it includes and those it excludes (eliminated, or outside the declared family);
* the unresolved alternatives that survive under another model;
* the assumptions, and the supporting declarations with their statuses;
* the observation limitations.

``authority_admit`` asks three questions and records each answer separately. It commits only when all
three are answered yes:

Q1 VALIDITY     Is the inference mathematically valid under the stated assumptions? BunnyNet identifies
                the target and bounds the estimator's uncertainty on the live state. Its dispositions
                ADMITTED, NOT_ADMITTED and an unresolved radius search pass Q1, whether or not the bound
                meets the tolerance. Any other disposition fails Q1.
Q2 SUPPORT      Are those assumptions supported by the available authority, for this use? Q2 has two
                parts, recorded separately. Status: every declaration the estimator relies on has a
                status that the gate level accepts. PERMISSIVE accepts any status that has not failed.
                STRICT also requires REFERENCE_SUPPORTED for every authority-bearing declaration (the
                chain's calibration, and every reference instrument that is not a root of trust).
                Scope: the task's regime lies in the declared scope of every relied-on declaration.
                STRICT also requires every relied-on declaration to declare its scope.
Q3 SUFFICIENCY  Is the resulting uncertainty sufficient for the task? BunnyNet ADMITTED the query: the
                certified radius meets the tolerance, and a certificate was issued.

A yes to Q1 does not imply a yes to Q2, and a yes to both does not imply a yes to Q3. Q2 and Q3 are
answered whenever Q1 holds; when Q1 fails, they are NOT_EVALUATED (there is no estimator to rely on).
The contract keeps mathematical validity, operational support and sufficiency as separate
dispositions.

The commitment is then ``BunnyNet.commit_answer``, which re-verifies the certificate on the live state,
unchanged. The gate can refuse an admission. It cannot admit what BunnyNet refuses, and it adds no path
around the transaction verification. The readings that the ledger reads must reproduce the live state
exactly (``design_state``), so evidence cannot be added, withheld or altered between the ledger and the
certificate. Each ledger row is bound to the digest of the declaration it assesses, and the ledger to
the state and context digests: the verification status is part of the declaration's record without
being supplied by the caller.
"""
from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, replace
from fractions import Fraction

from .bunnynet.contracts import Disposition
from .bunnynet.exact import SpecificationError, canonical, q
from .bunnynet.governor import AdmissionQuery, BunnyNet, BunnyNetState, RevokeSource, StructuralGovernor
from .bunnynet.resources import Meter
from .bunnynet.robust import robust_assess
from .discriminative import (FAMILY_KINDS, INDEPENDENT_FIELD, NC_MODEL, SHARED_CHAIN, STANDARD, Instrument,
                             _chain_status, build_family, declaration_ledger, design_state, present_sources)

D = Disposition
AUTHORITY_STATUSES = ("CALLER_DECLARED", "UNSUPPORTED", "EVIDENCE_CONSISTENT", "REFERENCE_SUPPORTED", "REFUTED",
                      "EXPIRED", "CONFLICTING_AUTHORITY", "UNKNOWN")
FAILED = frozenset({"UNSUPPORTED", "REFUTED", "EXPIRED", "CONFLICTING_AUTHORITY", "UNKNOWN"})
EDGE_KINDS = ("SHARED_ORIGIN", "CALIBRATION_CHAIN", "PREPROCESSING", "MIRRORED", "DERIVED", "COMMON_NUISANCE",
              "SHARED_REFERENCE_STANDARD")
DATA_EDGES = frozenset({"SHARED_ORIGIN", "PREPROCESSING", "MIRRORED", "DERIVED"})
RELATIONS = ("KNOWN_DEPENDENT", "SUPPORTED_SEPARATION", "DECLARED_INDEPENDENT", "UNKNOWN")
REFERENCE_ROWS = (INDEPENDENT_FIELD, STANDARD)
CHAIN = "CHAIN:" + SHARED_CHAIN
PERMISSIVE, STRICT = "PERMISSIVE", "STRICT"
LEVELS = (PERMISSIVE, STRICT)
MIRROR_MIN_READINGS = 2
AUTHORITY_SCOPE = ("AUTHORITY_UNDER_DECLARED_PROVENANCE: REFERENCE_SUPPORTED is conditional on the named roots of "
                   "trust and on the declared provenance being complete; an undeclared dependency is detected only "
                   f"when it leaves at least {MIRROR_MIN_READINGS} identical aligned readings of two references; the "
                   "epoch and the regime are declared by the caller")


@dataclass(frozen=True)
class Authority:
    subject: str
    calibrated_against: str = ""
    root: bool = False
    independent_of: tuple = ()
    edges: tuple = ()  # ((kind, other subject), ...), declared
    provenance_complete: bool = False
    scope: tuple = ()  # regimes; () means not declared
    valid_from: int = 0
    valid_until: int | None = None  # the last epoch of validity; None: no expiry declared
    revision: int = 0
    support: tuple = ()
    depends_on: tuple = ()
    justification: str = ""

    def __post_init__(self):
        if not isinstance(self.subject, str) or not self.subject:
            raise SpecificationError("authority.subject", "non-empty str")
        for name in ("independent_of", "edges", "scope", "support", "depends_on"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "edges", tuple(tuple(e) for e in self.edges))
        for edge in self.edges:
            if len(edge) != 2:
                raise SpecificationError("authority.edges", "(kind, other subject) pairs")
            kind, other = edge
            if kind not in EDGE_KINDS:
                raise SpecificationError("authority.edges", f"kind {kind!r} not in {EDGE_KINDS}")
            if not isinstance(other, str) or not other or other == self.subject:
                raise SpecificationError("authority.edges", "another subject")
        for name in ("independent_of", "scope", "support", "depends_on"):
            if not all(isinstance(x, str) and x for x in getattr(self, name)):
                raise SpecificationError(f"authority.{name}", "non-empty str entries")
        if self.subject in self.depends_on or self.subject in self.independent_of:
            raise SpecificationError("authority", "a declaration neither depends on nor is independent of itself")
        if not isinstance(self.calibrated_against, str) or not isinstance(self.justification, str):
            raise SpecificationError("authority", "str calibrated_against and justification")
        for name in ("root", "provenance_complete"):
            if type(getattr(self, name)) is not bool:
                raise SpecificationError(f"authority.{name}", "bool")
        if type(self.revision) is not int or self.revision < 0:
            raise SpecificationError("authority.revision", "nonnegative int")
        if type(self.valid_from) is not int or (self.valid_until is not None and (
                type(self.valid_until) is not int or self.valid_until < self.valid_from)):
            raise SpecificationError("authority.validity", "int epochs with valid_from <= valid_until")
        if self.root and self.calibrated_against:
            raise SpecificationError("authority.root", "a root of trust is calibrated against nothing")
        if self.calibrated_against == self.subject:
            raise SpecificationError("authority.calibrated_against", "a declaration is not its own reference")

    def valid_at(self, epoch: int) -> bool:
        return self.valid_from <= epoch and (self.valid_until is None or epoch <= self.valid_until)

    def fields(self) -> tuple:
        return tuple((name, getattr(self, name)) for name in (
            "subject", "calibrated_against", "root", "independent_of", "edges", "provenance_complete", "scope",
            "valid_from", "valid_until", "revision", "support", "depends_on", "justification"))


def _semantics(instrument: Instrument | None):
    if instrument is None:
        return None
    return (instrument.name, instrument.row, instrument.chain, instrument.variance, instrument.bias_bound)


@dataclass(frozen=True)
class Declaration:
    """An R10D instrument (or None: a reference outside the evidence) bound to its authority."""

    instrument: Instrument | None
    authority: Authority
    digest: str

    @property
    def subject(self) -> str:
        return self.authority.subject

    @property
    def is_reference(self) -> bool:
        """A reference: an external record (not the chain's own calibration record), or an instrument whose
        readings bear on theta or c alone."""
        if self.instrument is None:
            return self.subject != CHAIN
        return self.instrument.row in REFERENCE_ROWS

    @property
    def authority_bearing(self) -> bool:
        """Its correctness is what other declarations are checked against: a reference instrument that is
        not a root of trust. (The chain's calibration is authority-bearing as well.)"""
        return self.instrument is not None and self.instrument.row in REFERENCE_ROWS and not self.authority.root

    def verify(self) -> bool:
        return self.digest == _digest(self.instrument, self.authority)


def _digest(instrument, authority) -> str:
    payload = canonical(("R11B-declaration", _semantics(instrument), authority.fields()))
    return hashlib.sha256(payload.encode()).hexdigest()


def bind(instrument: Instrument | None, authority: Authority) -> Declaration:
    if instrument is not None and not isinstance(instrument, Instrument):
        raise SpecificationError("declaration.instrument", "Instrument or None")
    if not isinstance(authority, Authority):
        raise SpecificationError("declaration.authority", "Authority required")
    if instrument is not None and instrument.name != authority.subject:
        raise SpecificationError("declaration", "the authority names another subject")
    return Declaration(instrument, authority, _digest(instrument, authority))


# --------------------------------------------------------------------------- dependency graph

@dataclass(frozen=True)
class Edge:
    kind: str
    a: str
    b: str
    origin: str  # DECLARED, MODEL or EVIDENCE


def _aligned(readings) -> dict:
    """{source: {index: value}} from readings ((source, index, value), ...)."""
    out: dict = {}
    for src, idx, value in readings:
        out.setdefault(src, {})[idx] = value
    return out


class DependencyGraph:
    def __init__(self, declarations: dict, edges: tuple):
        self.decl = declarations
        self.edges = edges
        self._adj: dict = {}
        for e in edges:
            self._adj.setdefault(e.a, set()).add(e.b)
            self._adj.setdefault(e.b, set()).add(e.a)
        declared = {frozenset((e.a, e.b)) for e in edges if e.origin == "DECLARED"}
        self.contradicted: dict = {}  # subject: (other, ...) joined by an undeclared evidence edge
        for e in edges:
            if e.origin == "EVIDENCE" and frozenset((e.a, e.b)) not in declared:
                self.contradicted.setdefault(e.a, set()).add(e.b)
                self.contradicted.setdefault(e.b, set()).add(e.a)

    @classmethod
    def build(cls, declarations, readings, instruments) -> DependencyGraph:
        decl = {d.subject: d for d in declarations}
        edges = []
        for d in decl.values():
            for kind, other in d.authority.edges:
                edges.append(Edge(kind, d.subject, other, "DECLARED"))
            if d.authority.calibrated_against:
                edges.append(Edge("CALIBRATION_CHAIN", d.subject, d.authority.calibrated_against, "DECLARED"))
        fields = sorted(i.name for i in instruments if i.chain == SHARED_CHAIN and i.field)
        for k, a in enumerate(fields):
            for b in fields[k + 1:]:
                edges.append(Edge("COMMON_NUISANCE", a, b, "MODEL"))
        refs = {i.name for i in instruments if i.row in REFERENCE_ROWS}
        seen = _aligned(r for r in readings if r[0] in refs)
        names = sorted(seen)
        for k, a in enumerate(names):
            for b in names[k + 1:]:
                common = set(seen[a]) & set(seen[b])
                if len(common) >= MIRROR_MIN_READINGS and all(seen[a][i] == seen[b][i] for i in common):
                    edges.append(Edge("MIRRORED", a, b, "EVIDENCE"))
        return cls(decl, tuple(edges))

    def complete(self, s: str) -> bool:
        d = self.decl.get(s)
        return d is not None and d.authority.provenance_complete and s not in self.contradicted

    def trace(self, s: str) -> tuple:
        """(path, outcome): the calibration links from ``s``; outcome ROOT, CIRCULAR, UNTRACEABLE or UNDECLARED."""
        path, cur = [s], s
        while True:
            d = self.decl.get(cur)
            if d is None:
                return tuple(path), "UNDECLARED"
            if d.authority.root:
                return tuple(path), "ROOT"
            nxt = d.authority.calibrated_against
            if not nxt:
                return tuple(path), "UNTRACEABLE"
            if nxt in path:
                return tuple(path) + (nxt,), "CIRCULAR"
            path.append(nxt)
            cur = nxt

    def _intermediates(self, s: str) -> set:
        path, _ = self.trace(s)
        return {x for x in path[1:] if not (x in self.decl and self.decl[x].authority.root)}

    def relation(self, a: str, b: str) -> tuple:
        """(relation, basis, data): ``data`` is True when a data edge joins the two (a test between them
        carries no evidential weight)."""
        kinds = sorted({e.kind for e in self.edges if {e.a, e.b} == {a, b}})
        if kinds:
            return "KNOWN_DEPENDENT", "edge " + ",".join(kinds), bool(set(kinds) & DATA_EDGES)
        pa, oa = self.trace(a)
        pb, ob = self.trace(b)
        if b in pa[1:] or a in pb[1:]:
            return "KNOWN_DEPENDENT", "one is on the other's calibration trace", False
        shared = self._intermediates(a) & self._intermediates(b)
        if shared:
            return "KNOWN_DEPENDENT", "calibration traces share " + ",".join(sorted(shared)), False
        if self.complete(a) and self.complete(b) and oa == "ROOT" and ob == "ROOT":
            return "SUPPORTED_SEPARATION", "complete declared provenance, traced to roots, nothing shared", False
        da, db = self.decl.get(a), self.decl.get(b)
        if (da and b in da.authority.independent_of) or (db and a in db.authority.independent_of):
            return "DECLARED_INDEPENDENT", "independence declared, not supported", False
        return "UNKNOWN", "no known dependency; independence not established", False

    def units(self, subjects) -> tuple:
        """Authority units: the classes of KNOWN_DEPENDENT relations (transitively closed) among ``subjects``."""
        subjects = sorted(set(subjects))
        parent = {s: s for s in subjects}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, a in enumerate(subjects):
            for b in subjects[k + 1:]:
                if self.relation(a, b)[0] == "KNOWN_DEPENDENT":
                    parent[find(a)] = find(b)
        groups: dict = {}
        for s in subjects:
            groups.setdefault(find(s), []).append(s)
        return tuple(tuple(g) for g in sorted(groups.values()))


# --------------------------------------------------------------------------- context and ledger

@dataclass(frozen=True)
class AuthorityContext:
    """Everything the ledger is computed from besides the state: the declared instruments, the authority
    records, the readings the state holds, the family's levels, and the task's epoch and regime."""

    instruments: tuple
    declarations: tuple
    readings: tuple
    alpha: Fraction  # the ledger's level (R10D tests and the chain's offset test)
    delta: Fraction  # the family's elimination budget
    u_max: Fraction
    epoch: int
    regime: str
    fault_budget: int = 1
    kind: str = "F1_CM"

    def __post_init__(self):
        object.__setattr__(self, "instruments", tuple(self.instruments))
        object.__setattr__(self, "declarations", tuple(self.declarations))
        object.__setattr__(self, "readings", tuple(tuple(r) for r in self.readings))
        object.__setattr__(self, "alpha", q(self.alpha, "context.alpha"))
        object.__setattr__(self, "delta", q(self.delta, "context.delta"))
        object.__setattr__(self, "u_max", q(self.u_max, "context.u_max"))
        if not all(isinstance(i, Instrument) for i in self.instruments):
            raise SpecificationError("context.instruments", "Instrument entries")
        if not all(isinstance(d, Declaration) for d in self.declarations):
            raise SpecificationError("context.declarations", "Declaration entries (from bind)")
        subjects = [d.subject for d in self.declarations]
        if len(set(subjects)) != len(subjects):
            raise SpecificationError("context.declarations", "one declaration per subject")
        by = {i.name: i for i in self.instruments}
        for d in self.declarations:
            if not d.verify():
                raise SpecificationError("context.declarations", f"{d.subject}: the digest does not bind its fields")
            if d.instrument is not None and by.get(d.subject) != d.instrument:
                raise SpecificationError("context.declarations", f"{d.subject} is bound to another instrument")
            if d.instrument is None and d.subject in by:
                raise SpecificationError("context.declarations", f"{d.subject} is an instrument; bind it to it")
        if type(self.epoch) is not int or not isinstance(self.regime, str) or not self.regime:
            raise SpecificationError("context", "an int epoch and a regime label")
        if type(self.fault_budget) is not int or self.fault_budget < 0:
            raise SpecificationError("context.fault_budget", "nonnegative int")
        if self.kind not in FAMILY_KINDS:
            raise SpecificationError("context.kind", f"one of {tuple(FAMILY_KINDS)}")

    def digest(self) -> str:
        payload = canonical(("R11B-context", tuple(_semantics(i) for i in self.instruments),
                             tuple(d.digest for d in self.declarations), self.readings, self.alpha, self.delta,
                             self.u_max, self.epoch, self.regime, self.fault_budget, self.kind))
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class AuthorityStatus:
    subject: str
    status: str
    basis: str
    historical: str = ""  # the R10D status
    supporters: tuple = ()
    roots: tuple = ()
    units: int = 0
    declaration: str = ""  # the digest of the declaration assessed ("" when there is no record)


@dataclass(frozen=True)
class AuthorityLedger:
    rows: tuple
    state_digest: str
    context_digest: str
    epoch: int
    regime: str
    edges: tuple
    hypotheses: tuple  # ((name, model, eliminated), ...): the declared family's explanations
    family_scope: str
    scope: str = AUTHORITY_SCOPE

    def status(self, subject: str) -> str:
        for r in self.rows:
            if r.subject == subject:
                return r.status
        return "UNKNOWN"

    def row(self, subject: str) -> AuthorityStatus | None:
        return next((r for r in self.rows if r.subject == subject), None)


def _trace_problem(graph: DependencyGraph, s: str, epoch: int) -> tuple | None:
    """(status, basis) of the first problem on the declared calibration trace of ``s``, or None."""
    path, outcome = graph.trace(s)
    if outcome == "CIRCULAR":
        return "UNSUPPORTED", "CIRCULAR_CALIBRATION: " + " -> ".join(path)
    for x in path:
        d = graph.decl.get(x)
        if d is not None and not d.authority.valid_at(epoch):
            return "EXPIRED", f"EXPIRED: {x} valid {d.authority.valid_from}..{d.authority.valid_until}, epoch {epoch}"
    return None


def _without(state: BunnyNetState, sources) -> BunnyNetState:
    st = state
    for s in sorted(sources):
        if st.source_partition(s) is not None:
            st = StructuralGovernor().apply(st, RevokeSource(s), Meter(st.policy))[0]
    return st


class _Ledger:
    """One ledger computation (internal)."""

    def __init__(self, state: BunnyNetState, ctx: AuthorityContext):
        self.state, self.ctx = state, ctx
        built = design_state(ctx.readings, ctx.instruments).state
        if built.digest() != state.digest():
            raise SpecificationError("ledger.readings", "the readings do not reproduce the state's evidence")
        self.family = build_family(state, ctx.kind, ctx.instruments, ctx.delta)
        self.report = robust_assess(state, self.family, alpha=ctx.alpha, u_max=ctx.u_max)
        self.r10 = {r.subject: r for r in declaration_ledger(state, self.family, self.report, ctx.instruments,
                                                             alpha=ctx.alpha)}
        self.graph = DependencyGraph.build(ctx.declarations, ctx.readings, ctx.instruments)
        self.present = set(present_sources(state))
        self.by = {i.name: i for i in ctx.instruments}
        self.rows: dict = {}
        self.intrinsic: dict = {}

    # a subject that cannot lend support whatever the tests say
    def _intrinsic(self, s: str) -> tuple | None:
        g, d = self.graph, self.graph.decl.get(s)
        if d is None:
            return "UNKNOWN", "no authority record"
        if d.authority.root:
            return None
        if s in g.contradicted and d.is_reference:
            return "UNSUPPORTED", ("PROVENANCE_CONTRADICTED: identical readings with " + ",".join(
                sorted(g.contradicted[s])) + ", a dependency its complete provenance does not declare")
        hist = self.r10.get(s)
        if s != CHAIN and hist is not None and hist.status == "REFUTED":
            return "REFUTED", "R10D: " + hist.basis
        return _trace_problem(g, s, self.ctx.epoch)

    def supporter(self, p: str) -> tuple:
        """(ok, roots, why): a reference may lend authority when nothing intrinsic fails it and its calibration
        traces to a root, valid and in declared scope all along the trace."""
        g, d = self.graph, self.graph.decl.get(p)
        if d is None or not d.is_reference:
            return False, (), "not a declared reference"
        if self.intrinsic.get(p) is not None:
            return False, (), self.intrinsic[p][1]
        if p in self.rows and self.rows[p].status in FAILED:
            return False, (), f"{self.rows[p].status}"
        path, outcome = g.trace(p)
        if outcome != "ROOT":
            return False, (), f"calibration trace {outcome}"
        for x in path:
            a = g.decl[x].authority
            if not a.valid_at(self.ctx.epoch):
                return False, (), f"{x} expired"
            if not a.scope or self.ctx.regime not in a.scope:
                return False, (), f"{x} not declared for regime {self.ctx.regime}"
        return True, (path[-1],), ""

    def support_of(self, s: str, partners) -> tuple:
        ok, data, other, roots = [], [], [], set()
        for p in partners:
            rel, _, is_data = self.graph.relation(s, p)
            good, r, _ = self.supporter(p)
            if is_data:
                data.append(p)
            elif good and rel == "SUPPORTED_SEPARATION":
                ok.append(p)
                roots |= set(r)
            else:
                other.append(p)
        return ok, data, other, tuple(sorted(roots))

    def instrument_row(self, inst: Instrument) -> AuthorityStatus:
        s = inst.name
        hist = self.r10.get(s)
        h = hist.status if hist else ""
        d = self.graph.decl.get(s)
        if d is not None and d.authority.root:
            return AuthorityStatus(s, "CALLER_DECLARED", "ROOT_OF_TRUST: rests on the caller", h, roots=(s,))
        intrinsic = self.intrinsic.get(s)
        if intrinsic is not None and intrinsic[0] in ("UNKNOWN", "REFUTED") or (
                intrinsic is not None and intrinsic[1].startswith("PROVENANCE_CONTRADICTED")):
            return AuthorityStatus(s, intrinsic[0], intrinsic[1], h, tuple(hist.partners) if hist else ())
        if h in ("EXTERNALLY_CALIBRATED", "EVIDENCE_BACKED"):
            ok, data, other, roots = self.support_of(s, hist.partners)
            if ok:
                return AuthorityStatus(s, "REFERENCE_SUPPORTED", f"tested without contradiction against "
                                       f"{','.join(ok)} (separated, traced); conditional on {','.join(roots)}", h,
                                       tuple(ok), roots, len(self.graph.units(ok)))
            if intrinsic is not None:
                return AuthorityStatus(s, intrinsic[0], intrinsic[1], h, tuple(hist.partners))
            if data and not other:
                return AuthorityStatus(s, "UNSUPPORTED", "tested only against copies or derivatives of itself: "
                                       + ",".join(data), h, tuple(data))
            return AuthorityStatus(s, "EVIDENCE_CONSISTENT", f"tested without contradiction against "
                                   f"{','.join(other)}, none a separated, traced reference; consistency, not "
                                   "correctness" + (f" (no weight: {','.join(data)})" if data else ""), h, tuple(other))
        if intrinsic is not None:
            return AuthorityStatus(s, intrinsic[0], intrinsic[1], h)
        if h == "UNVERIFIED" and hist.basis.startswith("CONTESTED"):
            return AuthorityStatus(s, "CONFLICTING_AUTHORITY", "R10D: " + hist.basis, h)
        if h == "UNVERIFIED" and hist.basis.startswith("FAMILY_REFUTED"):
            return AuthorityStatus(s, "UNKNOWN", "R10D: " + hist.basis, h)
        return AuthorityStatus(s, "CALLER_DECLARED", "no test bears on it" + (f" (R10D: {hist.basis})" if hist else ""),
                               h)

    def chain_row(self, exclude=frozenset()) -> AuthorityStatus:
        ctx, g = self.ctx, self.graph
        hist = self.r10.get(CHAIN)
        h = hist.status if hist else ""
        if not any(i.chain == SHARED_CHAIN for i in ctx.instruments):
            return AuthorityStatus(CHAIN, "UNKNOWN", "no chain is declared", h)
        refs = sorted(i.name for i in ctx.instruments if i.name in self.present and i.row in REFERENCE_ROWS)
        cand = [p for p in refs if p not in exclude]
        ok, data, other, roots = self.support_of(CHAIN, cand)
        if CHAIN not in g.decl:
            problem = ("UNKNOWN", "no authority record")
        else:
            problem = _trace_problem(g, CHAIN, ctx.epoch)  # a lapsed or circular calibration
        if ok:
            drop = set(refs) - set(ok)
            filtered = _chain_status(_without(self.state, drop), ctx.instruments, self.present - drop, ctx.alpha)[0]
            if filtered.status == "EXTERNALLY_CALIBRATED":
                return AuthorityStatus(CHAIN, "REFERENCE_SUPPORTED", f"offset bounded against {','.join(ok)} "
                                       f"(separated, traced): {filtered.basis}; conditional on {','.join(roots)}", h,
                                       tuple(ok), roots, len(g.units(ok)))
            if filtered.status == "REFUTED":
                units = g.units(ok)
                contradicting = []
                for u in units:
                    drop_u = set(refs) - set(u)
                    alone = _chain_status(_without(self.state, drop_u), ctx.instruments, self.present - drop_u,
                                          ctx.alpha)[0]
                    if alone.status == "REFUTED":
                        contradicting.append(u)
                named = "; ".join(",".join(u) for u in contradicting) or "jointly"
                if len(contradicting) > ctx.fault_budget:
                    return AuthorityStatus(CHAIN, "REFUTED", f"{len(contradicting)} separated authority units each "
                                           f"contradict it ({named}); the fault budget is {ctx.fault_budget}", h,
                                           tuple(ok), roots, len(contradicting))
                if problem is not None:  # attributed: its own calibration has no current authority
                    return AuthorityStatus(CHAIN, problem[0], f"{problem[1]}; contradicted by {named} (separated, "
                                           "traced): the disagreement is attributed to this calibration, which has "
                                           "no current authority", h, tuple(ok), roots, len(units))
                return AuthorityStatus(CHAIN, "CONFLICTING_AUTHORITY", f"contradicted by {len(units)} authority "
                                       f"unit(s) ({named}), within the fault budget {ctx.fault_budget}: the fault "
                                       "cannot be attributed", h, tuple(ok), roots, len(units))
        if problem is not None:
            return AuthorityStatus(CHAIN, problem[0], problem[1] + (f" (R10D {h} against {','.join(refs)})"
                                                                    if refs else ""), h, tuple(refs))
        if h == "REFUTED":
            return AuthorityStatus(CHAIN, "CONFLICTING_AUTHORITY", f"contradicted by references without separated, "
                                   f"traced authority ({','.join(refs)}): the fault cannot be attributed", h, tuple(refs))
        if h == "EXTERNALLY_CALIBRATED":
            why = "; ".join(f"{p}: {g.relation(CHAIN, p)[1]}" for p in refs)
            if data and not other:
                return AuthorityStatus(CHAIN, "UNSUPPORTED", "consistent only with its own copies: " + why, h,
                                       tuple(data))
            return AuthorityStatus(CHAIN, "EVIDENCE_CONSISTENT", "consistent with references without separated, "
                                   "traced authority: " + why, h, tuple(refs))
        return AuthorityStatus(CHAIN, "CALLER_DECLARED", "the common offset is not tested by an authoritative "
                               "reference; the calibration rests on its declaration" +
                               (f" (R10D: {hist.basis})" if hist else ""), h)

    def external_row(self, s: str) -> AuthorityStatus:
        d = self.graph.decl[s]
        if d.authority.root:
            return AuthorityStatus(s, "CALLER_DECLARED", "ROOT_OF_TRUST: rests on the caller", roots=(s,))
        problem = _trace_problem(self.graph, s, self.ctx.epoch)
        if problem is not None:
            return AuthorityStatus(s, problem[0], problem[1])
        return AuthorityStatus(s, "CALLER_DECLARED", "an external reference: traced, not tested here")

    def compute(self) -> AuthorityLedger:
        ctx, g = self.ctx, self.graph
        for d in ctx.declarations:
            self.intrinsic[d.subject] = self._intrinsic(d.subject)
        for i in ctx.instruments:
            if i.name not in self.intrinsic:
                self.intrinsic[i.name] = ("UNKNOWN", "no authority record")
        for inst in ctx.instruments:
            self.rows[inst.name] = self.instrument_row(inst)
        for d in ctx.declarations:
            if d.instrument is None and d.subject != CHAIN:
                self.rows[d.subject] = self.external_row(d.subject)
        excluded: set = set()
        self.rows[CHAIN] = self.chain_row()
        changed = True
        while changed:  # statuses only get worse, so this terminates
            changed = False
            if self.rows[CHAIN].status == "CONFLICTING_AUTHORITY":
                for p in self.rows[CHAIN].supporters:
                    if p in self.rows and self.rows[p].status not in FAILED:
                        self.rows[p] = AuthorityStatus(p, "CONFLICTING_AUTHORITY", f"disagrees with {CHAIN}; the "
                                                       "fault cannot be attributed", self.rows[p].historical, (CHAIN,))
                        changed = True
            for s, row in list(self.rows.items()):
                d = g.decl.get(s)
                if d is not None and row.status not in FAILED:
                    bad = [x for x in d.authority.depends_on if x not in self.rows or self.rows[x].status in FAILED]
                    if bad:
                        self.rows[s] = AuthorityStatus(s, "UNSUPPORTED", "DEPENDS_ON: " + ",".join(
                            f"{x}={self.rows[x].status if x in self.rows else 'UNDECLARED'}" for x in bad),
                            row.historical)
                        changed = True
                        continue
                if row.status == "REFERENCE_SUPPORTED" and s != CHAIN:
                    failed = [p for p in row.supporters if self.rows.get(p) and self.rows[p].status in FAILED]
                    if failed:
                        keep = tuple(p for p in row.supporters if p not in failed)
                        self.rows[s] = (AuthorityStatus(s, "REFERENCE_SUPPORTED", row.basis + "; without the failed "
                                                        + ",".join(failed), row.historical, keep, row.roots,
                                                        len(g.units(keep))) if keep else
                                        AuthorityStatus(s, "EVIDENCE_CONSISTENT", "its reference supporters failed: "
                                                        + ",".join(failed), row.historical, row.supporters))
                        changed = True
            chain = self.rows[CHAIN]
            if chain.status == "REFERENCE_SUPPORTED":
                failed = {p for p in chain.supporters if self.rows.get(p) and self.rows[p].status in FAILED}
                if failed - excluded:
                    excluded |= failed
                    self.rows[CHAIN] = self.chain_row(frozenset(excluded))
                    changed = True
        order = [i.name for i in ctx.instruments] + [CHAIN] + sorted(set(self.rows) - set(self.by) - {CHAIN})
        hyps = tuple((h.name, h.model, any(r.name == h.name and r.eliminated for r in self.report.results))
                     for h in self.family.hypotheses)
        rows = tuple(replace(self.rows[s], declaration=g.decl[s].digest if s in g.decl else "")
                     for s in order if s in self.rows)
        return AuthorityLedger(rows, self.state.digest(), ctx.digest(), ctx.epoch, ctx.regime, g.edges, hyps,
                               self.family.scope)


class LedgerCache:
    """A memo of ledgers that ``authority_ledger`` computed: a performance aid, never an input. It has no
    public way to add an entry. Each entry is sealed (HMAC) under a key private to the cache, over the
    state and context digests and the ledger's full content, and an entry whose seal fails is ignored
    and recomputed. A ledger therefore cannot be supplied to the gate through its cache."""

    def __init__(self):
        self._key = os.urandom(32)
        self._entries: dict = {}

    def _seal(self, key: tuple, ledger: AuthorityLedger) -> bytes:
        return hmac.new(self._key, repr((key, ledger)).encode(), hashlib.sha256).digest()

    def _get(self, key: tuple) -> AuthorityLedger | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        ledger, seal = entry
        if not isinstance(ledger, AuthorityLedger) or not hmac.compare_digest(seal, self._seal(key, ledger)):
            del self._entries[key]
            return None
        return ledger

    def _put(self, key: tuple, ledger: AuthorityLedger) -> None:
        self._entries[key] = (ledger, self._seal(key, ledger))

    def __len__(self) -> int:
        return len(self._entries)


def authority_ledger(state: BunnyNetState, context: AuthorityContext, *,
                     cache: LedgerCache | None = None) -> AuthorityLedger:
    """One authority status per declared instrument, the chain and each external reference. Pure; ``cache``
    (keyed by the state and context digests) only avoids recomputation."""
    if not isinstance(state, BunnyNetState) or not isinstance(context, AuthorityContext):
        raise SpecificationError("ledger", "BunnyNetState and AuthorityContext required")
    if cache is not None and not isinstance(cache, LedgerCache):
        raise SpecificationError("ledger.cache", "LedgerCache or None")
    key = (state.digest(), context.digest())
    if cache is not None:
        hit = cache._get(key)
        if hit is not None:
            return hit
    ledger = _Ledger(state, context).compute()
    if cache is not None:
        cache._put(key, ledger)
    return ledger


# --------------------------------------------------------------------------- scope and admission

NOT_EVALUATED = "NOT_EVALUATED"
VALIDITY_DISPOSITIONS = frozenset({D.ADMITTED, D.NOT_ADMITTED, D.SEARCH_UNRESOLVED})


@dataclass(frozen=True)
class ScopeContract:
    model: str
    regime: str
    included: tuple  # surviving explanations of the declared family under the answer's model
    excluded: tuple  # eliminated explanations, and what lies outside the declared family
    unresolved: tuple  # surviving explanations under another model, which the answer does not cover
    assumptions: tuple
    supporting: tuple  # ((subject, status), ...)
    limitations: tuple
    mathematical: str  # Q1: PASS or BunnyNet's disposition
    operational: str  # Q2 (status and scope): PASS or the failures
    sufficiency: str  # Q3: PASS, INSUFFICIENT or UNRESOLVED


@dataclass(frozen=True)
class AdmissionDecision:
    decision: str  # COMMIT, ADMISSIBLE (commit=False) or ABSTAIN
    reason: str  # COMMITTED, ADMISSIBLE, or the first failure: Q1_<disposition>, Q2_AUTHORITY, Q2_SCOPE,
    #              Q3_INSUFFICIENT, Q3_UNRESOLVED, REJECTED_STALE_AUTHORITY, AUTHORITY_UNAVAILABLE, ANSWER_<disposition>
    q1: str  # validity: PASS or BunnyNet's disposition
    q2: str  # support, status part: PASS, the failing subjects, UNAVAILABLE or NOT_EVALUATED
    q2_scope: str  # support, scope part: PASS, the failing subjects or NOT_EVALUATED
    q3: str  # sufficiency: PASS, INSUFFICIENT, UNRESOLVED or NOT_EVALUATED
    relied_on: tuple = ()
    statuses: tuple = ()  # ((subject, status), ...)
    estimate: object = None
    radius: object = None
    state_digest: str = ""
    contract: ScopeContract | None = None


def validity(rep) -> str:
    """Q1: PASS when BunnyNet identifies the target and bounds the uncertainty under the stated assumptions,
    whether or not the bound meets the tolerance; otherwise BunnyNet's disposition."""
    if rep.disposition in VALIDITY_DISPOSITIONS and rep.identifiability is D.IDENTIFIABLE_CERTIFIED:
        return "PASS"
    return rep.disposition.value


def sufficiency(rep, certificate, query: AdmissionQuery) -> str:
    """Q3: PASS when BunnyNet ADMITTED the query and issued a certificate."""
    if certificate is not None and rep.disposition is D.ADMITTED:
        return "PASS"
    if rep.disposition is D.NOT_ADMITTED:
        return f"INSUFFICIENT: radius_upper {rep.radius_upper} > u_max {query.u_max}"
    return f"UNRESOLVED: {rep.obligation}"


def relied_on(report, query: AdmissionQuery, declarations) -> tuple:
    """Subjects an admitted estimator relies on: every partition with nonzero influence; the chain's
    calibration when the model assumes no common offset and a chain instrument is used; and the
    calibration traces and assumption dependencies of those, closed transitively."""
    used = {pid for pid, _, _, influence, _ in report.partition_terms if influence != 0}
    decl = {d.subject: d for d in declarations}
    if query.model == NC_MODEL and any(decl.get(s) is not None and decl[s].instrument is not None
                                       and decl[s].instrument.chain == SHARED_CHAIN for s in used):
        used.add(CHAIN)
    stack = list(used)
    while stack:
        s = stack.pop()
        d = decl.get(s)
        if d is None:
            continue
        for x in (d.authority.calibrated_against,) + d.authority.depends_on:
            if x and x not in used:
                used.add(x)
                stack.append(x)
    return tuple(sorted(used))


def gate(ledger: AuthorityLedger, subjects, declarations, *, level: str) -> tuple:
    """Q2's two parts, (status, scope): each PASS, or the failing subjects."""
    if level not in LEVELS:
        raise SpecificationError("gate.level", f"one of {LEVELS}")
    decl = {d.subject: d for d in declarations}
    status, scope_fail = [], []
    for s in subjects:
        st = ledger.status(s)
        d = decl.get(s)
        bearing = s == CHAIN or (d is not None and d.authority_bearing)
        if st in FAILED:
            status.append(f"{s}={st}")
        elif level == STRICT and bearing and st != "REFERENCE_SUPPORTED":
            status.append(f"{s}={st}")
        scope = d.authority.scope if d is not None else ()
        if scope and ledger.regime not in scope:
            scope_fail.append(f"{s} not declared for {ledger.regime}")
        elif not scope and level == STRICT:
            scope_fail.append(f"{s} scope undeclared")
    return ("PASS" if not status else "; ".join(status)), ("PASS" if not scope_fail else "; ".join(scope_fail))


def scope_contract(ledger: AuthorityLedger, query: AdmissionQuery, assumptions, subjects, q1: str, q2: str,
                   q2_scope: str, q3: str) -> ScopeContract:
    included = tuple(n for n, m, out in ledger.hypotheses if m == query.model and not out)
    excluded = tuple(f"ELIMINATED: {n}" for n, _, out in ledger.hypotheses if out) + (
        f"OUTSIDE_FAMILY: {ledger.family_scope} does not hold",)
    unresolved = tuple(n for n, m, out in ledger.hypotheses if m != query.model and not out)
    model = ("NO_COMMON_OFFSET: the chain's calibration holds (c = 0)",) if query.model == NC_MODEL else \
        ("COMMON_OFFSET_FREE: the chain's offset is estimated, not assumed",)
    supporting = tuple((s, ledger.status(s)) for s in subjects)
    lim = [ledger.scope]
    if CHAIN in subjects and ledger.status(CHAIN) == "CALLER_DECLARED":
        lim.append("COMMON_OFFSET_NOT_TESTED: the chain's calibration rests on its declaration")
    consistent = [s for s in subjects if ledger.status(s) == "EVIDENCE_CONSISTENT"]
    if consistent:
        lim.append("CONSISTENCY_NOT_CORRECTNESS: " + ",".join(consistent))
    if unresolved:
        lim.append("UNRESOLVED_ALTERNATIVES: explanations under another model survive and are not covered")
    operational = "PASS" if q2 == "PASS" and q2_scope == "PASS" else f"status: {q2}; scope: {q2_scope}"
    return ScopeContract(query.model, ledger.regime, included, excluded, unresolved, tuple(assumptions) + model,
                         supporting, tuple(lim), q1, operational, q3)


def authority_admit(bn: BunnyNet, query: AdmissionQuery, context: AuthorityContext, *, level: str,
                    commit: bool = True, cache: LedgerCache | None = None) -> AdmissionDecision:
    """Three-question admission (validity, support, sufficiency). The ledger is computed here on the live
    state, from the context's readings, which must reproduce that state: the authority the gate reads is
    bound to the evidence the certificate is bound to."""
    if level not in LEVELS:
        raise SpecificationError("authority_admit.level", f"one of {LEVELS}")
    rep, cert = bn.admit(query)
    state = bn.state
    q1 = validity(rep)
    if q1 != "PASS":
        return AdmissionDecision("ABSTAIN", f"Q1_{q1}", q1, NOT_EVALUATED, NOT_EVALUATED, NOT_EVALUATED,
                                 state_digest=state.digest())
    q3 = sufficiency(rep, cert, query)
    try:
        ledger = authority_ledger(state, context, cache=cache)
    except SpecificationError as e:
        reason = "REJECTED_STALE_AUTHORITY" if "readings" in str(e) else "AUTHORITY_UNAVAILABLE"
        return AdmissionDecision("ABSTAIN", reason, q1, f"UNAVAILABLE: {e}", NOT_EVALUATED, q3,
                                 state_digest=state.digest())
    subjects = relied_on(rep, query, context.declarations)
    q2, q2_scope = gate(ledger, subjects, context.declarations, level=level)
    statuses = tuple((s, ledger.status(s)) for s in subjects)
    contract = scope_contract(ledger, query, state.assumptions, subjects, q1, q2, q2_scope, q3)
    failures = [r for r, v in (("Q2_AUTHORITY", q2), ("Q2_SCOPE", q2_scope), ("Q3_" + q3.split(":")[0], q3))
                if v != "PASS"]
    if failures:
        return AdmissionDecision("ABSTAIN", failures[0], q1, q2, q2_scope, q3, subjects, statuses,
                                 state_digest=state.digest(), contract=contract)
    if not commit:
        return AdmissionDecision("ADMISSIBLE", "ADMISSIBLE", q1, q2, q2_scope, q3, subjects, statuses, rep.estimate,
                                 rep.radius_upper, state.digest(), contract)
    out = bn.commit_answer(query, cert)
    if out.disposition is not D.COMMITTED:
        return AdmissionDecision("ABSTAIN", f"ANSWER_{out.disposition.value}", q1, q2, q2_scope, q3, subjects,
                                 statuses, state_digest=state.digest(), contract=contract)
    return AdmissionDecision("COMMIT", "COMMITTED", q1, q2, q2_scope, q3, subjects, statuses, out.detail("estimate"),
                             out.detail("radius_upper"), state.digest(), contract)


__all__ = ["AUTHORITY_SCOPE", "AUTHORITY_STATUSES", "AdmissionDecision", "Authority", "AuthorityContext",
           "AuthorityLedger", "AuthorityStatus", "CHAIN", "DATA_EDGES", "Declaration", "DependencyGraph", "EDGE_KINDS",
           "Edge", "FAILED", "LEVELS", "LedgerCache", "MIRROR_MIN_READINGS", "NOT_EVALUATED", "PERMISSIVE", "RELATIONS", "STRICT",
           "ScopeContract", "VALIDITY_DISPOSITIONS", "authority_admit", "authority_ledger", "bind", "gate",
           "relied_on", "scope_contract", "sufficiency", "validity"]
