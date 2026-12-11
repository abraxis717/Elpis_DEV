"""R11B: epistemic authority, provenance dependency and three-question admission (``ralph.authority``).

Fixtures are hand-built readings over R10D instruments (a chain of three field instruments, four
reference slots) with declarations built here; the randomized property test uses the development seed
1000 only. The authority worlds and the qualification are in
``tests/integration/test_r11b_authority_bench.py`` and ``qualification/r11b_authority_matrix.py``.

Controls exercised here: R11-C03 (unsupported independence cannot become verified authority), C04 (a
false shared calibration stays detectable or unresolved), C05 (consistency does not imply
correctness), C06 (scope support is distinct from mathematical admission), C19 (stale authority and
forged certificates are rejected), C20 (rejected transitions preserve committed state), C23
(deterministic replay of the ledger) and C25 (a commitment's statuses are the ledger's).
"""
import inspect
import random
import unittest
from dataclasses import replace
from fractions import Fraction as F

from ralph.authority import (AUTHORITY_SCOPE, CHAIN, FAILED, MIRROR_MIN_READINGS, NOT_EVALUATED, PERMISSIVE, STRICT,
                             Authority, AuthorityContext, Declaration, DependencyGraph, LedgerCache, authority_admit,
                             authority_ledger, bind, gate, relied_on)
from ralph.bunnynet.contracts import Disposition as D
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.governor import AdmissionQuery, RevokeSource
from ralph.bunnynet.robust import robust_assess
from ralph.bunnynet.uncertainty import CoverageSpec
from ralph.discriminative import (CM_MODEL, CM_TARGET, INDEPENDENT_FIELD, NC_MODEL, NC_TARGET, SHARED_CHAIN,
                                  SHARED_FIELD, STANDARD, Instrument, build_family, declaration_ledger, design_state)

G = SHARED_CHAIN
INST = (
    Instrument("CA", SHARED_FIELD, G, 4, None, 1, 1),
    Instrument("CB", SHARED_FIELD, G, 4, None, 1, 1),
    Instrument("FS", SHARED_FIELD, G, 1, 2, 1, 1),
    Instrument("AN", INDEPENDENT_FIELD, "AN", 1, 1, 3, F(4, 5)),
    Instrument("AM", INDEPENDENT_FIELD, "AM", 1, 1, 3, F(4, 5)),
    Instrument("AX", INDEPENDENT_FIELD, "AX", 1, 1, 3, F(4, 5)),
    Instrument("ST", STANDARD, G, 1, 1, 2, 1),
)
BY = {i.name: i for i in INST}
REFS = ("AN", "AM", "AX", "ST")
BOTH = ("R1", "R2")
ALPHA, DELTA, ANSWER_ALPHA = F(1, 5), F(1, 20), F(1, 4)
DEV_SEED = 1000

CHAIN_OK = {"CA": (10, 11, 9), "CB": (10, 10), "FS": (11, 10)}  # theta = 10, no common offset
CHAIN_OFF = {"CA": (16, 17, 15), "CB": (16, 16), "FS": (17, 16)}  # the chain reads theta + 6
HONEST = dict(CHAIN_OK, AN=(10, 10), ST=(0, 1))


def records(over=None, extra=()):
    """{subject: Authority kwargs}: REF:NMI is the root, REF:LAB is traced to it, the chain to REF:LAB, every
    reference to REF:NMI (declaring independence of the chain); chain members declare no calibration."""
    base = {"REF:NMI": dict(root=True, provenance_complete=True, scope=BOTH),
            "REF:LAB": dict(calibrated_against="REF:NMI", provenance_complete=True, scope=BOTH),
            CHAIN: dict(calibrated_against="REF:LAB", provenance_complete=True, scope=BOTH)}
    for s in REFS:
        base[s] = dict(calibrated_against="REF:NMI", provenance_complete=True, scope=BOTH, independent_of=(CHAIN,))
    for s in ("CA", "CB", "FS"):
        base[s] = dict(provenance_complete=True, scope=BOTH)
    base.update(dict(extra))
    for s, kw in (over or {}).items():
        if kw is None:
            base.pop(s, None)
        else:
            base[s] = dict(base.get(s, {}), **kw)
    return base


def decls(over=None, extra=()):
    return tuple(bind(BY.get(s), Authority(s, **kw)) for s, kw in records(over, extra).items())


def readings(spec):
    return tuple((s, k, v) for s, vs in spec.items() for k, v in enumerate(vs))


def ctx(spec, d=None, *, epoch=10, regime="R1", u=3, fault_budget=1):
    return AuthorityContext(INST, decls() if d is None else d, readings(spec), ALPHA, DELTA, u, epoch, regime,
                            fault_budget=fault_budget)


def ledger(spec, d=None, **kw):
    c = ctx(spec, d, **kw)
    return authority_ledger(design_state(c.readings, INST).state, c)


def query(model, u=3):
    return AdmissionQuery(model, NC_TARGET if model == NC_MODEL else CM_TARGET, u, CoverageSpec("CHEBYSHEV", ANSWER_ALPHA))


def answers(bn) -> int:
    return sum(1 for _, kind, disp, _ in bn.audit_log() if kind == "ANSWER" and disp == "COMMITTED")


def admit(spec, model, d=None, *, level=PERMISSIVE, u=3, commit=True, **kw):
    c = ctx(spec, d, u=u, **kw)
    bn = design_state(c.readings, INST)
    return authority_admit(bn, query(model, u), c, level=level, commit=commit), bn


class Records(unittest.TestCase):
    def test_authority_validation(self):
        bad = [dict(subject=""), dict(subject="X", edges=(("SIBLING", "Y"),)), dict(subject="X", edges=(("DERIVED", "X"),)),
               dict(subject="X", edges=(("DERIVED",),)), dict(subject="X", root=1), dict(subject="X", revision=-1),
               dict(subject="X", valid_from=5, valid_until=4), dict(subject="X", root=True, calibrated_against="Y"),
               dict(subject="X", calibrated_against="X"), dict(subject="X", depends_on=("X",)),
               dict(subject="X", independent_of=("X",)), dict(subject="X", scope=("",)),
               dict(subject="X", provenance_complete="yes"), dict(subject="X", valid_until=F(5))]
        for kw in bad:
            with self.assertRaises(SpecificationError, msg=kw):
                Authority(**kw)
        a = Authority("X", edges=[["DERIVED", "Y"]], scope=["R1"])
        self.assertEqual(a.edges, (("DERIVED", "Y"),))
        self.assertEqual(a.scope, ("R1",))

    def test_validity_period(self):
        a = Authority("X", valid_from=2, valid_until=5)
        self.assertEqual([a.valid_at(e) for e in (1, 2, 5, 6)], [False, True, True, False])
        self.assertTrue(Authority("X").valid_at(10 ** 9))

    def test_digest_binds_every_field_and_the_observation_semantics(self):
        a = Authority("AN", calibrated_against="REF:NMI", provenance_complete=True, scope=BOTH)
        d = bind(BY["AN"], a)
        self.assertTrue(d.verify())
        changes = dict(calibrated_against="REF:LAB", root=False, independent_of=(CHAIN,), edges=(("DERIVED", "AX"),),
                       provenance_complete=False, scope=("R1",), valid_from=1, valid_until=9, revision=1,
                       support=("report-1",), depends_on=("ST",), justification="other")
        for name, value in changes.items():
            if getattr(a, name) == value:
                continue
            forged = Declaration(d.instrument, replace(a, **{name: value}), d.digest)
            self.assertFalse(forged.verify(), name)
        for inst in (replace(BY["AN"], variance=2), replace(BY["AN"], bias_bound=2), replace(BY["AN"], bias_bound=None)):
            self.assertFalse(Declaration(inst, a, d.digest).verify())
        self.assertTrue(Declaration(replace(BY["AN"], cost=5), a, d.digest).verify())  # cost is not semantics
        self.assertNotEqual(bind(None, Authority("AN")).digest, bind(BY["AN"], Authority("AN")).digest)
        with self.assertRaises(SpecificationError):
            bind(BY["AM"], a)  # the authority names another subject
        with self.assertRaises(SpecificationError):
            bind("AN", a)
        with self.assertRaises(SpecificationError):
            bind(BY["AN"], {"subject": "AN"})

    def test_declaration_roles(self):
        d = {x.subject: x for x in decls()}
        self.assertTrue(d["AN"].is_reference and d["AN"].authority_bearing)
        self.assertTrue(d["ST"].is_reference and d["ST"].authority_bearing)
        self.assertFalse(d["CA"].is_reference or d["CA"].authority_bearing)
        self.assertTrue(d["REF:LAB"].is_reference)
        self.assertFalse(d["REF:LAB"].authority_bearing)  # external: it delivers no evidence here
        self.assertFalse(d[CHAIN].is_reference)
        root_an = bind(BY["AN"], Authority("AN", root=True))
        self.assertFalse(root_an.authority_bearing)  # a root of trust rests on the caller

    def test_c19_context_rejects_tampered_or_rebound_declarations(self):
        good = decls()
        an = next(x for x in good if x.subject == "AN")
        tampered = Declaration(an.instrument, replace(an.authority, provenance_complete=False), an.digest)
        swapped = tuple(tampered if x.subject == "AN" else x for x in good)
        r = readings(HONEST)
        with self.assertRaises(SpecificationError):
            AuthorityContext(INST, swapped, r, ALPHA, DELTA, 3, 10, "R1")
        with self.assertRaises(SpecificationError):
            AuthorityContext(INST, good + (an,), r, ALPHA, DELTA, 3, 10, "R1")  # two records for AN
        rebound = bind(replace(BY["AN"], variance=2), an.authority)
        with self.assertRaises(SpecificationError):
            AuthorityContext(INST, tuple(rebound if x.subject == "AN" else x for x in good), r, ALPHA, DELTA, 3, 10, "R1")
        unbound = bind(None, an.authority)
        with self.assertRaises(SpecificationError):
            AuthorityContext(INST, tuple(unbound if x.subject == "AN" else x for x in good), r, ALPHA, DELTA, 3, 10, "R1")
        with self.assertRaises(SpecificationError):
            AuthorityContext(INST, good + ("AN",), r, ALPHA, DELTA, 3, 10, "R1")
        for kw in (dict(epoch=F(10)), dict(regime=""), dict(fault_budget=-1), dict(kind="F9")):
            args = dict(instruments=INST, declarations=good, readings=r, alpha=ALPHA, delta=DELTA, u_max=3, epoch=10,
                        regime="R1")
            args.update(kw)
            with self.assertRaises(SpecificationError, msg=kw):
                AuthorityContext(**args)

    def test_context_digest(self):
        a, b = ctx(HONEST), ctx(HONEST)
        self.assertEqual(a.digest(), b.digest())
        for other in (ctx(HONEST, epoch=11), ctx(HONEST, regime="R2"), ctx(HONEST, u=6), ctx(HONEST, fault_budget=0),
                      ctx(dict(HONEST, AN=(10, 11))), ctx(HONEST, decls({"AN": dict(revision=1)}))):
            self.assertNotEqual(a.digest(), other.digest())


class Graph(unittest.TestCase):
    def graph(self, d=None, spec=HONEST):
        return DependencyGraph.build(decls() if d is None else d, readings(spec), INST)

    def test_trace_outcomes(self):
        g = self.graph(decls({"AM": dict(calibrated_against="")}, extra=(("REF:Q", dict(calibrated_against="REF:R")),
                                                                         ("REF:R", dict(calibrated_against="REF:Q")))))
        self.assertEqual(g.trace(CHAIN), ((CHAIN, "REF:LAB", "REF:NMI"), "ROOT"))
        self.assertEqual(g.trace("AN"), (("AN", "REF:NMI"), "ROOT"))
        self.assertEqual(g.trace("AM"), (("AM",), "UNTRACEABLE"))
        self.assertEqual(g.trace("REF:Q")[1], "CIRCULAR")
        self.assertEqual(g.trace("NOBODY"), (("NOBODY",), "UNDECLARED"))
        g2 = self.graph(decls({"AN": dict(calibrated_against="REF:GONE")}))
        self.assertEqual(g2.trace("AN"), (("AN", "REF:GONE"), "UNDECLARED"))

    def test_relations(self):
        ts = ("REF:TS", dict(calibrated_against="REF:NMI", provenance_complete=True, scope=BOTH))
        g = self.graph(decls({"AX": dict(edges=(("DERIVED", "AN"),)), "AN": dict(calibrated_against="REF:TS"),
                              "AM": dict(calibrated_against="REF:TS"), "ST": dict(provenance_complete=False)},
                             extra=(ts,)))
        rel = lambda a, b: g.relation(a, b)[0]
        self.assertEqual(g.relation("AN", "AX"), ("KNOWN_DEPENDENT", "edge DERIVED", True))
        self.assertEqual(g.relation("CA", "CB")[0::2], ("KNOWN_DEPENDENT", False))  # common nuisance: not a data edge
        self.assertEqual(rel("AN", "AM"), "KNOWN_DEPENDENT")  # traces share REF:TS
        self.assertIn("REF:TS", g.relation("AN", "AM")[1])
        self.assertEqual(rel(CHAIN, "REF:LAB"), "KNOWN_DEPENDENT")  # on the chain's trace
        self.assertEqual(rel(CHAIN, "AN"), "SUPPORTED_SEPARATION")  # only the root is shared
        self.assertEqual(rel(CHAIN, "ST"), "DECLARED_INDEPENDENT")  # ST's provenance is not declared complete
        self.assertEqual(rel("CA", "AN"), "UNKNOWN")  # CA traces to no root
        # absence of a known dependency edge does not establish independence
        g2 = self.graph(decls({s: dict(provenance_complete=False, independent_of=()) for s in REFS}))
        for p in REFS:
            self.assertEqual(g2.relation(CHAIN, p)[0], "UNKNOWN")
        self.assertFalse(any(e.kind in ("MIRRORED",) for e in g2.edges))

    def test_mirror_detection(self):
        self.assertEqual(MIRROR_MIN_READINGS, 2)
        twice = dict(CHAIN_OK, AN=(16, 17), AX=(16, 17))
        g = self.graph(spec=twice)
        self.assertIn(("MIRRORED", "AN", "AX", "EVIDENCE"), {(e.kind, e.a, e.b, e.origin) for e in g.edges})
        self.assertEqual(g.contradicted, {"AN": {"AX"}, "AX": {"AN"}})
        self.assertFalse(g.complete("AN") or g.complete("AX"))
        self.assertTrue(g.relation("AN", "AX")[2])
        for spec in (dict(CHAIN_OK, AN=(16,), AX=(16,)),  # one reading: not detectable
                     dict(CHAIN_OK, AN=(16, 17), AX=(16, 18)),  # differs
                     dict(CHAIN_OK, AN=(16, 17), AX=(17, 16))):  # differs when aligned by index
            self.assertEqual(self.graph(spec=spec).contradicted, {})
        declared = self.graph(decls({"AX": dict(edges=(("MIRRORED", "AN"),))}), spec=twice)
        self.assertEqual(declared.contradicted, {})
        self.assertTrue(declared.complete("AN"))
        same_chain = self.graph(spec={"CA": (10, 11), "CB": (10, 11), "FS": (11, 10)})
        self.assertFalse(any(e.origin == "EVIDENCE" for e in same_chain.edges))  # field members never mirror

    def test_units_count_copies_once(self):
        g = self.graph(decls({"AX": dict(edges=(("MIRRORED", "AN"),))}))
        self.assertEqual(g.units(["AN", "AX", "AM", "ST"]), (("AM",), ("AN", "AX"), ("ST",)))
        self.assertEqual(len(self.graph().units(["AN", "AX", "AM"])), 3)


class Statuses(unittest.TestCase):
    """The ledger's statuses on the six authority controls of the brief (section 4.5) and the honest case."""

    def assertStatuses(self, led, expected):
        self.assertEqual({s: led.status(s) for s in expected}, expected)

    def test_honest_chain_is_reference_supported_conditional_on_the_root(self):
        led = ledger(HONEST)
        row = led.row(CHAIN)
        self.assertEqual(row.status, "REFERENCE_SUPPORTED")
        self.assertEqual((row.supporters, row.roots, row.units), (("AN", "ST"), ("REF:NMI",), 2))
        self.assertIn("conditional on REF:NMI", row.basis)
        self.assertStatuses(led, {"AN": "EVIDENCE_CONSISTENT", "ST": "CALLER_DECLARED", "CA": "EVIDENCE_CONSISTENT",
                                  "REF:NMI": "CALLER_DECLARED", "REF:LAB": "CALLER_DECLARED", "AM": "CALLER_DECLARED"})
        self.assertTrue(led.row("REF:NMI").basis.startswith("ROOT_OF_TRUST"))
        self.assertEqual(led.scope, AUTHORITY_SCOPE)

    def test_r10d_status_is_kept_as_history(self):
        for spec in (HONEST, CHAIN_OK, dict(CHAIN_OK, AN=(16, 17)), dict(CHAIN_OFF, ST=(0, 1))):
            c = ctx(spec)
            state = design_state(c.readings, INST).state
            fam = build_family(state, "F1_CM", INST, DELTA)
            rep = robust_assess(state, fam, alpha=ALPHA, u_max=3)
            hist = {r.subject: r.status for r in declaration_ledger(state, fam, rep, INST, alpha=ALPHA)}
            led = authority_ledger(state, c)
            for s, h in hist.items():
                self.assertEqual(led.row(s).historical, h, (spec, s))

    def test_c03_unsupported_independence_never_becomes_authority(self):
        for over in ({s: dict(provenance_complete=False) for s in REFS},
                     {s: dict(provenance_complete=False, independent_of=()) for s in REFS},
                     {s: dict(calibrated_against="") for s in REFS}):
            led = ledger(HONEST, decls(over))
            self.assertEqual(led.status(CHAIN), "EVIDENCE_CONSISTENT", over)
            self.assertEqual(led.row(CHAIN).historical, "EXTERNALLY_CALIBRATED")  # R10D's name, kept as history
            self.assertNotIn("REFERENCE_SUPPORTED", {r.status for r in led.rows})
        undeclared_chain = ledger(HONEST, decls({CHAIN: dict(provenance_complete=False)}))
        self.assertEqual(undeclared_chain.status(CHAIN), "EVIDENCE_CONSISTENT")

    def test_c04_declared_shared_calibration_is_one_unit_and_unresolved(self):
        ts = ("REF:TS", dict(calibrated_against="REF:NMI", provenance_complete=True, scope=BOTH))
        spec = dict(CHAIN_OK, AN=(16, 17), AM=(16, 15))  # both references carry the transfer standard's +6
        shared = decls({"AN": dict(calibrated_against="REF:TS"), "AM": dict(calibrated_against="REF:TS")}, extra=(ts,))
        led = ledger(spec, shared)
        self.assertEqual(led.row(CHAIN).historical, "REFUTED")  # R10D: two agreeing references refute the chain
        self.assertEqual((led.status(CHAIN), led.row(CHAIN).units), ("CONFLICTING_AUTHORITY", 1))
        self.assertStatuses(led, {"AN": "CONFLICTING_AUTHORITY", "AM": "CONFLICTING_AUTHORITY"})
        # outside the declared scope: an undeclared shared calibration that leaves no identical readings is
        # not detected, and the two references then count as two separated units
        led = ledger(spec)
        self.assertEqual((led.status(CHAIN), led.row(CHAIN).units), ("REFUTED", 2))
        self.assertIn("declared provenance being complete", AUTHORITY_SCOPE)

    def test_c05_consistency_is_not_correctness(self):
        led = ledger(CHAIN_OFF)  # members agree with each other, all shifted by 6
        self.assertStatuses(led, {"CA": "EVIDENCE_CONSISTENT", "CB": "EVIDENCE_CONSISTENT", "FS": "EVIDENCE_CONSISTENT",
                                  CHAIN: "CALLER_DECLARED"})
        self.assertIn("consistency, not correctness", led.row("CA").basis)
        circular = decls({CHAIN: dict(calibrated_against="ST"), "ST": dict(calibrated_against=CHAIN)})
        led = ledger(dict(CHAIN_OFF, ST=(0, 1)), circular)  # the standard absorbed the offset
        self.assertEqual(led.row(CHAIN).historical, "EXTERNALLY_CALIBRATED")
        self.assertStatuses(led, {CHAIN: "UNSUPPORTED", "ST": "UNSUPPORTED"})
        self.assertTrue(led.row(CHAIN).basis.startswith("CIRCULAR_CALIBRATION"))
        # an honest anchor contradicts the circular chain: the disagreement is attributed to the chain
        led = ledger(dict(CHAIN_OFF, ST=(0, 1), AN=(10, 10)), circular)
        self.assertEqual(led.status(CHAIN), "UNSUPPORTED")
        self.assertNotIn(led.status("AN"), FAILED)

    def test_expired_calibration(self):
        expired = decls({CHAIN: dict(valid_from=0, valid_until=5)})
        led = ledger(CHAIN_OK, expired)
        self.assertEqual(led.status(CHAIN), "EXPIRED")
        self.assertEqual(ledger(CHAIN_OK, expired, epoch=5).status(CHAIN), "CALLER_DECLARED")
        led = ledger(dict(CHAIN_OK, ST=(0, 1)), expired)  # a current reference test re-establishes it
        self.assertEqual((led.status(CHAIN), led.row(CHAIN).supporters), ("REFERENCE_SUPPORTED", ("ST",)))
        led = ledger(dict(CHAIN_OFF, ST=(6, 6)), expired)  # drifted; the standard sees the drift
        self.assertEqual(led.row(CHAIN).historical, "REFUTED")
        self.assertEqual(led.status(CHAIN), "EXPIRED")
        self.assertIn("attributed", led.row(CHAIN).basis)
        self.assertEqual(led.status("ST"), "CALLER_DECLARED")  # the current standard is not impugned
        # an expired reference lends nothing; an expired root or intermediate expires the whole trace
        led = ledger(dict(CHAIN_OK, AN=(10, 10)), decls({"AN": dict(valid_until=5)}))
        self.assertStatuses(led, {"AN": "EXPIRED", CHAIN: "EVIDENCE_CONSISTENT"})
        led = ledger(HONEST, decls({"REF:NMI": dict(valid_until=5)}))
        self.assertStatuses(led, {"REF:LAB": "EXPIRED", CHAIN: "EXPIRED", "AN": "EXPIRED"})

    def test_anchor_chain_disagreement_is_unresolved(self):
        spec = dict(CHAIN_OK, AN=(16, 17))
        led = ledger(spec)
        self.assertEqual(led.row(CHAIN).historical, "REFUTED")
        self.assertStatuses(led, {CHAIN: "CONFLICTING_AUTHORITY", "AN": "CONFLICTING_AUTHORITY"})
        self.assertIn("cannot be attributed", led.row(CHAIN).basis)
        led = ledger(spec, fault_budget=0)  # a declared fault budget of zero attributes it to the chain
        self.assertEqual(led.status(CHAIN), "REFUTED")
        self.assertNotIn(led.status("AN"), FAILED)

    def test_copies_are_one_authority(self):
        """Majority agreement is not authority: copies and derivatives of one reference count once."""
        twice = dict(CHAIN_OK, AN=(16, 17), AX=(16, 17))
        led = ledger(twice)  # undeclared mirror, detected
        self.assertStatuses(led, {"AN": "UNSUPPORTED", "AX": "UNSUPPORTED"})
        self.assertTrue(led.row("AN").basis.startswith("PROVENANCE_CONTRADICTED"))
        self.assertNotIn(led.status(CHAIN), ("REFUTED", "REFERENCE_SUPPORTED"))
        for over in ({"AX": dict(edges=(("MIRRORED", "AN"),))}, {"AX": dict(edges=(("DERIVED", "AN"),))}):
            spec = twice if "MIRRORED" in str(over) else dict(CHAIN_OK, AN=(16, 17), AX=(17, 16))
            led = ledger(spec, decls(over))
            self.assertEqual((led.status(CHAIN), led.row(CHAIN).units), ("CONFLICTING_AUTHORITY", 1), over)
        # outside the detectable scope: one copied reading leaves no evidence of the copy
        led = ledger(dict(CHAIN_OK, AN=(16,), AX=(16,)))
        self.assertEqual((led.status(CHAIN), led.row(CHAIN).units), ("REFUTED", 2))
        self.assertIn(f"at least {MIRROR_MIN_READINGS} identical", AUTHORITY_SCOPE)

    def test_out_of_regime_reference_lends_no_support(self):
        d = decls({"AN": dict(scope=("R1",))})
        led = ledger(HONEST, d, regime="R2")
        self.assertEqual((led.status(CHAIN), led.row(CHAIN).supporters), ("REFERENCE_SUPPORTED", ("ST",)))
        led = ledger(dict(CHAIN_OK, AN=(10, 10)), d, regime="R2")
        self.assertEqual(led.status(CHAIN), "EVIDENCE_CONSISTENT")
        self.assertEqual(ledger(dict(CHAIN_OK, AN=(10, 10)), d, regime="R1").status(CHAIN), "REFERENCE_SUPPORTED")

    def test_dependencies_and_missing_records(self):
        led = ledger(dict(CHAIN_OK, AN=(16, 17)), decls({"FS": dict(depends_on=("AN",))}))
        self.assertEqual(led.status("FS"), "UNSUPPORTED")
        self.assertTrue(led.row("FS").basis.startswith("DEPENDS_ON: AN=CONFLICTING_AUTHORITY"))
        led = ledger(HONEST, decls({"FS": dict(depends_on=("REF:NONE",))}))
        self.assertEqual(led.status("FS"), "UNSUPPORTED")
        led = ledger(HONEST, decls({"FS": None}))
        self.assertEqual(led.status("FS"), "UNKNOWN")
        self.assertEqual(led.row("FS").declaration, "")
        self.assertEqual(led.status("NOBODY"), "UNKNOWN")
        self.assertIsNone(led.row("NOBODY"))
        led = ledger(HONEST, decls({CHAIN: None}))
        self.assertEqual(led.status(CHAIN), "UNKNOWN")

    def test_rows_bind_declarations_and_the_ledger_binds_state_and_context(self):
        d = decls()
        c = ctx(HONEST, d)
        state = design_state(c.readings, INST).state
        led = authority_ledger(state, c)
        digests = {x.subject: x.digest for x in d}
        for row in led.rows:
            self.assertEqual(row.declaration, digests[row.subject])
        self.assertEqual((led.state_digest, led.context_digest), (state.digest(), c.digest()))
        self.assertEqual((led.epoch, led.regime), (10, "R1"))
        names = {h[0] for h in led.hypotheses}
        self.assertTrue(names and all(len(h) == 3 for h in led.hypotheses), names)

    def test_c23_ledger_is_pure_and_deterministic(self):
        c = ctx(dict(CHAIN_OK, AN=(16, 17), AX=(16, 17), ST=(0, 1)))
        state = design_state(c.readings, INST).state
        before = state.digest()
        a, b = authority_ledger(state, c), authority_ledger(state, c)
        self.assertEqual(a, b)
        self.assertEqual(state.digest(), before)
        shuffled = AuthorityContext(INST, tuple(reversed(c.declarations)), tuple(reversed(c.readings)), ALPHA, DELTA, 3,
                                    10, "R1")
        self.assertEqual({r.subject: r.status for r in authority_ledger(state, shuffled).rows},
                         {r.subject: r.status for r in a.rows})


class Cache(unittest.TestCase):
    def test_cache_returns_what_the_ledger_computed(self):
        c = ctx(HONEST)
        state = design_state(c.readings, INST).state
        cache = LedgerCache()
        first = authority_ledger(state, c, cache=cache)
        self.assertIs(authority_ledger(state, c, cache=cache), first)
        self.assertEqual(len(cache), 1)
        with self.assertRaises(SpecificationError):
            authority_ledger(state, c, cache={})

    def test_c19_a_ledger_cannot_be_supplied_through_the_cache(self):
        c = ctx(dict(CHAIN_OK, AN=(16, 17)))
        bn = design_state(c.readings, INST)
        real = authority_ledger(bn.state, c)
        self.assertEqual(real.status(CHAIN), "CONFLICTING_AUTHORITY")
        forged = replace(real, rows=tuple(replace(r, status="REFERENCE_SUPPORTED") for r in real.rows))
        key = (bn.state.digest(), c.digest())
        cache, other = LedgerCache(), LedgerCache()
        cache._entries[key] = (forged, b"\x00" * 32)
        other._put(key, forged)
        cache2 = LedgerCache()
        cache2._entries[key] = other._entries[key]  # sealed under another cache's key
        for cc in (cache, cache2):
            got = authority_ledger(bn.state, c, cache=cc)
            self.assertEqual(got, real)
            self.assertNotEqual(got, forged)
        cache3 = LedgerCache()
        cache3._entries[key] = (forged, cache3._seal(key, real))  # a seal of the real ledger on another ledger
        self.assertEqual(authority_ledger(bn.state, c, cache=cache3), real)
        d = authority_admit(bn, query(NC_MODEL), c, level=PERMISSIVE, cache=cache)
        self.assertEqual(d.decision, "ABSTAIN")
        self.assertEqual(answers(bn), 0)

    def test_c19_stale_readings_are_rejected(self):
        c = ctx(dict(HONEST, AN=(10,)))
        with self.assertRaises(SpecificationError):
            authority_ledger(design_state(readings(HONEST), INST).state, c)


class Admission(unittest.TestCase):
    def test_three_questions_are_separate(self):
        d, bn = admit(CHAIN_OK, CM_MODEL)  # no reference: the offset-free model cannot identify theta
        self.assertEqual((d.decision, d.reason), ("ABSTAIN", "Q1_NONIDENTIFIABLE_CERTIFIED"))
        self.assertEqual((d.q1, d.q2, d.q2_scope, d.q3), ("NONIDENTIFIABLE_CERTIFIED",) + (NOT_EVALUATED,) * 3)
        circular = decls({CHAIN: dict(calibrated_against="ST"), "ST": dict(calibrated_against=CHAIN)})
        d, bn = admit(dict(CHAIN_OFF, ST=(0, 1)), NC_MODEL, circular)  # valid and sufficient, not supported
        self.assertEqual((d.q1, d.q2_scope, d.q3, d.reason), ("PASS", "PASS", "PASS", "Q2_AUTHORITY"))
        self.assertIn(f"{CHAIN}=UNSUPPORTED", d.q2)
        d, bn = admit(HONEST, NC_MODEL, u=1)  # valid and supported, not sufficient
        self.assertEqual((d.q1, d.q2, d.q2_scope, d.reason), ("PASS", "PASS", "PASS", "Q3_INSUFFICIENT"))
        self.assertTrue(d.q3.startswith("INSUFFICIENT"))
        self.assertEqual(d.contract.sufficiency, d.q3)
        d, bn = admit(HONEST, NC_MODEL)
        self.assertEqual((d.decision, d.q1, d.q2, d.q2_scope, d.q3), ("COMMIT", "PASS", "PASS", "PASS", "PASS"))
        self.assertEqual(answers(bn), 1)

    def test_c06_scope_support_is_not_mathematical_admission(self):
        d = decls({"AN": dict(scope=("R1",))})
        spec = dict(CHAIN_OK, AN=(10, 10))
        out, bn = admit(spec, CM_MODEL, d, regime="R2")
        self.assertEqual((out.q1, out.q2, out.q3, out.reason), ("PASS", "PASS", "PASS", "Q2_SCOPE"))
        self.assertIn("AN not declared for R2", out.q2_scope)
        self.assertEqual(out.contract.mathematical, "PASS")
        self.assertIn("scope: AN not declared for R2", out.contract.operational)
        self.assertEqual(answers(bn), 0)
        out, bn = admit(spec, CM_MODEL, d, regime="R1")
        self.assertEqual(out.decision, "COMMIT")
        undeclared = decls({"AN": dict(scope=())})
        out, _ = admit(spec, CM_MODEL, undeclared, level=PERMISSIVE)
        self.assertEqual(out.q2_scope, "PASS")
        out, _ = admit(spec, CM_MODEL, undeclared, level=STRICT)
        self.assertIn("AN scope undeclared", out.q2_scope)

    def test_c05_strict_refuses_an_untested_or_merely_consistent_chain(self):
        for spec, chain_status in ((CHAIN_OK, "CALLER_DECLARED"), (dict(CHAIN_OK, AN=(10, 10)), "EVIDENCE_CONSISTENT")):
            d = decls({s: dict(provenance_complete=False) for s in REFS})
            out, _ = admit(spec, NC_MODEL, d, level=PERMISSIVE)
            self.assertEqual(out.decision, "COMMIT")
            self.assertEqual(dict(out.statuses)[CHAIN], chain_status)
            self.assertIn("COMMON_OFFSET_NOT_TESTED" if chain_status == "CALLER_DECLARED" else
                          "CONSISTENCY_NOT_CORRECTNESS", " ".join(out.contract.limitations))
            out, bn = admit(spec, NC_MODEL, d, level=STRICT)
            self.assertEqual((out.decision, out.reason), ("ABSTAIN", "Q2_AUTHORITY"))
            self.assertIn(f"{CHAIN}={chain_status}", out.q2)
            self.assertEqual(answers(bn), 0)

    def test_c25_commitment_statuses_are_the_ledgers(self):
        two_anchors = dict(CHAIN_OK, AN=(10, 10), AM=(10, 11), ST=(0, 1))
        for level in (PERMISSIVE, STRICT):
            c = ctx(two_anchors)
            bn = design_state(c.readings, INST)
            led = authority_ledger(bn.state, c)
            out = authority_admit(bn, query(NC_MODEL), c, level=level)
            self.assertEqual(out.decision, "COMMIT", (level, out.q2))
            self.assertEqual(out.statuses, tuple((s, led.status(s)) for s in out.relied_on))
            for s, st in out.statuses:
                self.assertNotIn(st, FAILED)
                bearing = s == CHAIN or s in ("AN", "AM", "ST")
                if level == STRICT and bearing:
                    self.assertEqual(st, "REFERENCE_SUPPORTED", s)
            self.assertEqual(out.state_digest, bn.state.digest())
            rep, _ = design_state(c.readings, INST).admit(query(NC_MODEL))
            self.assertEqual((out.estimate, out.radius), (rep.estimate, rep.radius_upper))

    def test_c19_stale_authority_is_rejected(self):
        for stale in (dict(HONEST, AN=(10,)), dict(HONEST, AN=(10, 11)), dict(HONEST, AM=(10,))):
            c = ctx(stale)
            bn = design_state(readings(HONEST), INST)
            before = bn.state.digest()
            out = authority_admit(bn, query(NC_MODEL), c, level=PERMISSIVE)
            self.assertEqual((out.decision, out.reason, out.q1), ("ABSTAIN", "REJECTED_STALE_AUTHORITY", "PASS"))
            self.assertTrue(out.q2.startswith("UNAVAILABLE"))
            self.assertEqual((bn.state.digest(), answers(bn)), (before, 0))

    def test_c19_forged_and_stale_certificates_are_rejected(self):
        self.assertNotIn("certificate", inspect.signature(authority_admit).parameters)
        bn, other = design_state(readings(HONEST), INST), design_state(readings(HONEST), INST)
        _, foreign = other.admit(query(NC_MODEL))
        self.assertEqual(bn.commit_answer(query(NC_MODEL), foreign).disposition, D.REJECTED_CERTIFICATE)
        _, cert = bn.admit(query(NC_MODEL))
        bn.apply(RevokeSource("FS"))
        self.assertEqual(bn.commit_answer(query(NC_MODEL), cert).disposition, D.REJECTED_STALE)
        self.assertEqual(answers(bn), 0)

    def test_c20_abstention_preserves_state(self):
        circular = decls({CHAIN: dict(calibrated_against="ST"), "ST": dict(calibrated_against=CHAIN)})
        cases = ((dict(CHAIN_OFF, ST=(0, 1)), NC_MODEL, circular, dict()),
                 (dict(CHAIN_OK, AN=(10, 10)), CM_MODEL, decls({"AN": dict(scope=("R1",))}), dict(regime="R2")),
                 (HONEST, NC_MODEL, None, dict(u=1)),
                 (CHAIN_OK, CM_MODEL, None, dict()))
        for spec, model, d, kw in cases:
            c = ctx(spec, d, **kw)
            bn = design_state(c.readings, INST)
            before, log = bn.state.digest(), len(bn.audit_log())
            out = authority_admit(bn, query(model, kw.get("u", 3)), c, level=PERMISSIVE)
            self.assertEqual(out.decision, "ABSTAIN")
            self.assertEqual(bn.state.digest(), before)
            self.assertEqual(answers(bn), 0)
            self.assertFalse([e for e in bn.audit_log()[log:] if e[1] == "ANSWER"])
        out, bn = admit(HONEST, NC_MODEL, commit=False)
        self.assertEqual((out.decision, answers(bn)), ("ADMISSIBLE", 0))

    def test_relied_on_closure(self):
        c = ctx(HONEST, decls({"FS": dict(depends_on=("REF:LAB",))}))
        bn = design_state(c.readings, INST)
        rep, _ = bn.admit(query(NC_MODEL))
        # under NC the standard observes only the offset, which the model fixes at zero: no influence on theta
        self.assertEqual(relied_on(rep, query(NC_MODEL), c.declarations),
                         ("AN", "CA", "CB", CHAIN, "FS", "REF:LAB", "REF:NMI"))
        rep, _ = bn.admit(query(CM_MODEL))
        used = relied_on(rep, query(CM_MODEL), c.declarations)
        self.assertNotIn(CHAIN, used)  # the offset is estimated, not assumed
        self.assertIn("AN", used)

    def test_scope_contract(self):
        out, _ = admit(HONEST, NC_MODEL)
        k = out.contract
        self.assertEqual((k.model, k.regime, k.mathematical, k.operational, k.sufficiency),
                         (NC_MODEL, "R1", "PASS", "PASS", "PASS"))
        self.assertTrue(k.included)
        self.assertTrue(any(x.startswith("OUTSIDE_FAMILY") for x in k.excluded))
        self.assertIn("NO_COMMON_OFFSET: the chain's calibration holds (c = 0)", k.assumptions)
        self.assertEqual(dict(k.supporting), dict(out.statuses))
        self.assertIn(AUTHORITY_SCOPE, k.limitations)
        out, _ = admit(dict(CHAIN_OK, AN=(10, 10)), CM_MODEL)
        self.assertIn("COMMON_OFFSET_FREE: the chain's offset is estimated, not assumed", out.contract.assumptions)

    def test_levels_and_inputs(self):
        c = ctx(HONEST)
        bn = design_state(c.readings, INST)
        with self.assertRaises(SpecificationError):
            authority_admit(bn, query(NC_MODEL), c, level="LAX")
        with self.assertRaises(SpecificationError):
            gate(authority_ledger(bn.state, c), (CHAIN,), c.declarations, level="LAX")
        with self.assertRaises(SpecificationError):
            authority_ledger(bn, c)

    def test_property_a_commitment_answers_every_question(self):
        """Random readings and declaration variants (development seed): every commitment passed Q1, Q2 and Q3,
        is BunnyNet's own admitted answer, and is one COMMITTED answer; every abstention is none."""
        rng = random.Random(DEV_SEED)
        variants = (None, {s: dict(provenance_complete=False) for s in REFS}, {"AN": dict(scope=("R1",))},
                    {CHAIN: dict(valid_until=5)}, {"AX": dict(edges=(("DERIVED", "AN"),))})
        seen = set()
        for _ in range(60):
            theta, c = rng.randint(-20, 20), rng.choice((0, 0, 4, -5))
            spec = {s: tuple(theta + c + rng.randint(-1, 1) for _ in range(rng.randint(1, 3)))
                    for s in ("CA", "CB", "FS") if rng.random() < 0.9}
            for s in ("AN", "AM", "AX"):
                if rng.random() < 0.4:
                    spec[s] = tuple(theta + rng.choice((0, 0, 6)) + rng.randint(-1, 1) for _ in range(rng.randint(1, 2)))
            if rng.random() < 0.5:
                spec["ST"] = tuple(c + rng.randint(-1, 1) for _ in range(rng.randint(1, 2)))
            if len(spec) < 2:
                continue
            d = decls(rng.choice(variants))
            for model in (NC_MODEL, CM_MODEL):
                for level in (PERMISSIVE, STRICT):
                    u = rng.choice((2, 3, 6))
                    out, bn = admit(spec, model, d, level=level, u=u, regime=rng.choice(("R1", "R2")))
                    seen.add(out.reason.split(":")[0])
                    if out.decision == "COMMIT":
                        self.assertEqual((out.q1, out.q2, out.q2_scope, out.q3), ("PASS",) * 4)
                        self.assertEqual(answers(bn), 1)
                        rep, cert = design_state(readings(spec), INST).admit(query(model, u))
                        self.assertIsNotNone(cert)
                        self.assertEqual((out.estimate, out.radius), (rep.estimate, rep.radius_upper))
                    else:
                        self.assertEqual(answers(bn), 0)
        self.assertTrue({"COMMITTED", "Q2_AUTHORITY", "Q2_SCOPE"} <= seen, seen)


if __name__ == "__main__":
    unittest.main()
