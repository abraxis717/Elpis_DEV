"""R11A: the dispatcher's certificates, the stopping-rule theorem and the planner-free direct path.

Fixtures are hosted problems (``ralph.hosted.RetrievalProblem`` over BunnyNet design views) built
here; the random instances use the development seed 1000 only. The R11A controls and the Tower runs
are in ``tests/integration/test_r11a_direct.py`` and ``qualification/r11a_dispatch_matrix.py``.
"""
import random
import unittest
from dataclasses import replace
from fractions import Fraction as F
from unittest import mock

from ralph.bunnynet import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE, LINEAR_MODEL,
                            NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, AddEvidence, AddPartition, AdmissionQuery,
                            BunnyNet, CoverageSpec, Disposition as D)
from ralph.bunnynet.contracts import BiasModel
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.provenance import BlockProvenance
from ralph.contracts import Act, TerminalRewards
from ralph.controller import ExactPolicy, PlanningOracle
from ralph.decision import PlanningExhausted, _Recursion, evaluate_policy, plan
from ralph.dispatch import (CERTIFICATES, FAILS, HOLDS, UNKNOWN, DirectPolicy, Mode, ProbeBounds, TaskStructure,
                            dispatch, probe)
from ralph.hosted import (DesignBank, Delivery, EvidenceClass, EvidenceItem, Finalization, Offer, RetrievalBelief,
                          RetrievalProblem, YieldModel, YieldOutcome, run_direct_episode, run_hosted_episode)

ASSUMPTIONS = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
               BOUNDED_SYSTEMATIC_PERTURBATION)
CLEAN = BlockProvenance(clean=True)
REWARDS = TerminalRewards(1, 0)
EPS = F(1, 2)
DEV_SEED = 1000


def drift(bound) -> BlockProvenance:
    return BlockProvenance(bias=BiasModel(((1,),), bound, "declared drift bound (test)"))


def query(u=2):
    # alpha 1/4, k = 2: n clean readings of variance 4 give U = 4/sqrt(n); admitted iff n >= 4 at u = 2
    return AdmissionQuery("identity", (1,), u, CoverageSpec("CHEBYSHEV", F(1, 4)))


C4 = EvidenceClass("c4", "CA", (1,), 4, CLEAN)


def hosted(kinds, offers, *, classes=(C4,), budget=None, u=2, counts=()):
    """(problem, root). ``kinds``: {kind: (cost, ((p, units, reveals), ...))}; ``offers``: ((kind, n), ...)."""
    budget = sum(n for _, n in offers) if budget is None else budget
    bank = DesignBank(classes, query(u), assumptions=ASSUMPTIONS)
    model = YieldModel({k: (c, tuple(YieldOutcome(p, us, r) for p, us, r in outs)) for k, (c, outs) in kinds.items()},
                       provenance="R11A test declaration")
    root = RetrievalBelief(tuple(counts), tuple(sorted((k, n) for k, n in offers if n)), 0, False)
    return RetrievalProblem(bank, model, REWARDS, budget), root


def one_kind(cost=F(1, 20), n=4, units=2, p=F(1, 2), **kw):
    """One kind: with probability p ``units`` units of c4, else nothing (D1 holds by construction)."""
    outs = ((p, (("c4", units),), ()), (1 - p, (), ())) if p < 1 else ((F(1), (("c4", units),), ()),)
    return hosted({"read": (cost, outs)}, (("read", n),), **kw)


def structure(budget=4, cost=F(1, 20), eps=EPS, **kw):
    return TaskStructure(REWARDS, budget, cost, eps, **kw)


class Wrap:
    """A problem with some methods replaced (``over``: name -> plain function)."""

    def __init__(self, problem, **over):
        self.problem = problem
        self.__dict__.update(over)

    def __getattr__(self, name):
        return getattr(self.problem, name)


class Structure(unittest.TestCase):
    def test_declarations_are_validated(self):
        with self.assertRaises(SpecificationError):
            TaskStructure((1, 0), 1, 0, 0)
        for bad in (-1, 1.0, True):
            with self.assertRaises(SpecificationError):
                TaskStructure(REWARDS, bad, 0, 0)
        with self.assertRaises(SpecificationError):
            TaskStructure(REWARDS, 1, F(-1, 20), 0)
        with self.assertRaises(SpecificationError):
            TaskStructure(REWARDS, 1, 0, -1)
        with self.assertRaises(SpecificationError):
            TaskStructure(REWARDS, 1, 0, 0, irreversible=1)
        with self.assertRaises(SpecificationError):
            TaskStructure(REWARDS, 1, 0, 0, stopping_protocol=None)
        for bad in (0, -1, 2.0):
            with self.assertRaises(SpecificationError):
                ProbeBounds(max_nodes=bad)
        self.assertEqual(structure(cost="1/20").max_cost, F(1, 20))

    def test_the_certificate_vocabulary_is_closed(self):
        self.assertEqual(len(CERTIFICATES), len(set(CERTIFICATES)))
        self.assertEqual({m.value for m in Mode}, {"DIRECT", "VERIFY", "DELIBERATE", "UNRESOLVED"})


class Declared(unittest.TestCase):
    """O(1) dispatch from declared structure (the retrieval hot path)."""

    def test_no_declared_protocol_never_gives_direct(self):
        d = dispatch(structure())
        self.assertIs(d.mode, Mode.DELIBERATE)
        self.assertTrue(d.uses_planner)
        self.assertIn("STRUCTURE_UNDECLARED", d.reasons)
        self.assertEqual([c.status for c in d.conditions], [UNKNOWN])

    def test_stopping_rule_at_and_beyond_the_tolerance(self):
        at = dispatch(structure(budget=10, cost=F(1, 20), stopping_protocol="one kind on offer"))
        self.assertEqual((at.mode, at.certificate, at.regret_bound), (Mode.DIRECT, "STOPPING_RULE", F(1, 2)))
        self.assertFalse(at.uses_planner)
        self.assertEqual([c.status for c in at.conditions], [HOLDS, HOLDS, HOLDS])
        over = dispatch(structure(budget=11, cost=F(1, 20), stopping_protocol="one kind on offer"))
        self.assertIs(over.mode, Mode.DELIBERATE)
        self.assertEqual(over.conditions[-1].status, FAILS)
        self.assertTrue(over.reasons[0].startswith("STOPPING_VALUE"))
        zero = dispatch(structure(budget=1000, cost=0, eps=0, stopping_protocol="one kind on offer"))
        self.assertEqual((zero.mode, zero.regret_bound), (Mode.DIRECT, 0))

    def test_verification_and_irreversibility_obligations(self):
        proto = "one kind on offer"
        v = dispatch(structure(stopping_protocol=proto, verification="CHECK"))
        self.assertEqual((v.mode, v.verification), (Mode.VERIFY, "CHECK"))
        self.assertTrue(any(r.startswith("VERIFY_BEFORE_COMMIT (authority") for r in v.reasons))
        supported = dispatch(structure(stopping_protocol=proto, verification="CHECK", authority_supported=True))
        self.assertEqual((supported.mode, supported.verification), (Mode.DIRECT, ""))
        irr = dispatch(structure(stopping_protocol=proto, irreversible=True))
        self.assertEqual((irr.mode, irr.certificate, irr.regret_bound),
                         (Mode.UNRESOLVED, "IRREVERSIBLE_WITHOUT_VERIFICATION", None))
        irr_v = dispatch(structure(stopping_protocol=proto, irreversible=True, verification="CHECK",
                                   authority_supported=True))
        self.assertEqual((irr_v.mode, irr_v.verification), (Mode.VERIFY, "CHECK"))
        deliberate = dispatch(structure(budget=40, stopping_protocol=proto, irreversible=True, verification="CHECK"))
        self.assertEqual((deliberate.mode, deliberate.verification), (Mode.DELIBERATE, "CHECK"))
        self.assertIs(dispatch(structure(budget=40, irreversible=True)).mode, Mode.UNRESOLVED)

    def test_summary_is_plain_data(self):
        s = dispatch(structure(stopping_protocol="p")).summary()
        self.assertEqual((s["mode"], s["certificate"], s["regret_bound"]), ("DIRECT", "STOPPING_RULE", "1/5"))


class Probed(unittest.TestCase):
    """Each exact certificate on a fixture that has it, and every refusal of DIRECT."""

    def go(self, built, st=None, **kw):
        problem, root = built
        return dispatch(st or structure(), problem, root, **kw)

    def test_admitted_now(self):
        d = self.go(one_kind(counts=(("c4", 4),)))
        self.assertEqual((d.mode, d.certificate, d.regret_bound), (Mode.DIRECT, "ADMITTED_NOW", 0))
        self.assertEqual(d.probe_nodes, 1)

    def test_no_action(self):
        d = self.go(one_kind(n=0, budget=0))
        self.assertEqual((d.mode, d.certificate), (Mode.UNRESOLVED, "NO_ACTION"))

    def test_unprofitable(self):
        d = self.go(one_kind(cost=1), structure(cost=1))
        self.assertEqual((d.mode, d.certificate), (Mode.UNRESOLVED, "UNPROFITABLE"))
        self.assertEqual(d.probe_nodes, 1)

    def test_one_step_sufficient_names_its_action(self):
        built = hosted({"a": (F(1, 20), ((F(1), (("c4", 4),), ()),)),
                        "b": (F(1, 20), ((F(1), (("c4", 1),), ()),))}, (("a", 1), ("b", 3)))
        d = self.go(built)
        self.assertEqual((d.mode, d.certificate, d.direct_action), (Mode.DIRECT, "ONE_STEP_SUFFICIENT", "a"))
        problem, root = hosted({"a": (F(1, 20), ((F(1), (("c4", 4),), ()),)),
                                "b": (F(1, 20), ((F(1), (("c4", 1),), ()),))}, (("a", 1), ("b", 3)))
        v, _ = evaluate_policy(problem, root, DirectPolicy(d.direct_action))
        self.assertEqual(v, plan(problem, root).value)

    def test_stopping_rule_uses_the_probed_depth(self):
        d = self.go(one_kind(n=4), structure(budget=4))
        self.assertEqual((d.mode, d.certificate), (Mode.DIRECT, "STOPPING_RULE"))
        f = d.features
        self.assertEqual((f.stopping_only, f.reachable_admission, f.direct_depth), (HOLDS, "YES", 4))
        self.assertEqual(d.regret_bound, F(1, 20) * 4)
        problem, root = one_kind(n=4)
        self.assertEqual(f.direct_value, evaluate_policy(problem, root, DirectPolicy())[0])

    def test_no_route(self):
        bad = EvidenceClass("dr", "FS", (1,), F(1, 4), drift(2))
        d = self.go(hosted({"read": (F(1, 20), ((F(1), (("dr", 1),), ()),))}, (("read", 3),), classes=(bad,), u=1),
                    structure(budget=3))
        self.assertEqual((d.mode, d.certificate), (Mode.UNRESOLVED, "NO_ROUTE"))

    def test_refuted_declarations_send_the_task_to_the_planner(self):
        short = self.go(one_kind(n=4), structure(budget=2))
        self.assertIs(short.mode, Mode.DELIBERATE)
        self.assertTrue(short.reasons[0].startswith("DECLARATION_REFUTED: declared budget 2 < probed depth 4"))
        cheap = self.go(one_kind(n=4, cost=F(1, 10)), structure(budget=4, cost=F(1, 20)))
        self.assertIs(cheap.mode, Mode.DELIBERATE)
        self.assertIn("declared max cost 1/20 < probed cost 1/10", cheap.reasons[0])

    def test_a_refuted_stopping_protocol_is_named(self):
        built = hosted({"a": (F(1, 20), ((F(1, 2), (("c4", 2),), ()), (F(1, 2), (), ()))),
                        "b": (F(1, 10), ((F(1), (("c4", 2),), ()),))}, (("a", 2), ("b", 2)))
        d = self.go(built, structure(stopping_protocol="claims one kind"))
        self.assertIs(d.mode, Mode.DELIBERATE)
        self.assertTrue(d.reasons[0].startswith("DECLARED_PROTOCOL_REFUTED"))
        self.assertEqual(d.conditions[0].status, FAILS)

    def test_d2_violations_and_negative_costs_raise(self):
        problem, root = one_kind(counts=(("c4", 4),))
        half = Wrap(problem, terminal=lambda b: (F(1, 2), "COMMIT") if problem.terminal(b)[1] == "COMMIT"
                    else problem.terminal(b))
        with self.assertRaises(SpecificationError):
            dispatch(structure(), half, root)
        unlabelled = Wrap(problem, terminal=lambda b: (problem.terminal(b)[0], "ANSWER"))
        with self.assertRaises(SpecificationError):
            dispatch(structure(), unlabelled, root)
        problem, root = one_kind()
        with self.assertRaises(SpecificationError):
            dispatch(structure(), Wrap(problem, cost=lambda b, a: F(-1, 20)), root)

    def test_probe_bounds_never_yield_direct(self):
        """C17: a probe cut by its bound makes the condition UNKNOWN, and UNKNOWN is never DIRECT."""
        for n in range(1, 12):
            d = self.go(one_kind(n=4), bounds=ProbeBounds(max_nodes=n))
            with self.subTest(max_nodes=n):
                if d.mode is Mode.DIRECT:
                    self.assertEqual(d.features.stopping_only, HOLDS)
                    self.assertFalse(d.features.exhausted)
                else:
                    self.assertIs(d.mode, Mode.DELIBERATE)
                    self.assertIn("stopping_only", d.features.exhausted)
                    self.assertTrue(any(r.startswith("PROBE_BOUND_REACHED") for r in d.reasons))

    def test_planner_exhaustion_inside_the_problem_is_unknown(self):
        problem, root = one_kind(n=4)
        for limit in (0, 1, 3):
            calls = [0]

            def terminal(b, calls=calls, limit=limit):
                calls[0] += 1
                if calls[0] > limit:
                    raise PlanningExhausted(limit, calls[0])
                return problem.terminal(b)

            d = dispatch(structure(), Wrap(problem, terminal=terminal), root)
            with self.subTest(limit=limit):
                self.assertIs(d.mode, Mode.DELIBERATE)
                self.assertTrue(d.features.exhausted)

    def test_explain_adds_diagnostics_but_not_a_different_decision(self):
        def built():  # a's success delivers two units and reveals b; failure reveals nothing
            return hosted({"a": (F(1, 20), ((F(1, 2), (("c4", 2),), (("b", 1),)), (F(1, 2), (), ()))),
                           "b": (F(1, 10), ((F(1), (("c4", 2),), ()),))}, (("a", 2),), budget=3)
        plain, rich = self.go(built()), self.go(built(), explain=True)
        self.assertEqual((plain.mode, plain.certificate), (rich.mode, rich.certificate))
        self.assertGreaterEqual(rich.probe_nodes, plain.probe_nodes)
        self.assertIn("STOCHASTIC_OUTCOMES: ACQUIRE(a)", rich.reasons)
        self.assertIn("OUTCOME_CHANGES_NEXT_STEP: ACQUIRE(a)", rich.reasons)
        self.assertTrue(any(r.startswith("OUTCOME_CHANGES_ACTION_SET") for r in rich.reasons))


def random_classes(rng):
    out = [EvidenceClass("p", "CA", (1,), rng.choice((F(1, 4), F(1, 2), F(1))), CLEAN)]
    if rng.random() < 0.5:
        out.append(EvidenceClass("n", "CB", (1,), rng.choice((F(2), F(4))), CLEAN))
    if rng.random() < 0.4:
        out.append(EvidenceClass("d", "FS", (1,), F(1, 4), drift(rng.choice((F(1, 4), F(1, 2), F(1))))))
    return tuple(out)


def random_outcomes(rng, names):
    probs = rng.choice(((F(1),), (F(1, 2), F(1, 2)), (F(1, 4), F(3, 4)), (F(1, 4), F(1, 4), F(1, 2))))
    return tuple((p, tuple((n, rng.randint(1, 2)) for n in names if rng.random() < 0.5), ()) for p in probs)


COSTS = (F(0), F(1, 20), F(1, 10), F(1, 5), F(2, 5), F(3, 5))


def random_single_kind(rng):
    classes = random_classes(rng)
    budget = rng.randint(1, 4)
    built = hosted({"read": (rng.choice(COSTS), random_outcomes(rng, [c.name for c in classes]))},
                   (("read", budget),), classes=classes, u=rng.choice((F(1), F(3, 2), F(2), F(3))))
    return built


def random_two_kinds(rng):
    classes = random_classes(rng)
    names = [c.name for c in classes]
    budget = rng.randint(1, 4)
    kinds = {k: (rng.choice(COSTS), random_outcomes(rng, names)) for k in ("a", "b")}
    return hosted(kinds, (("a", budget), ("b", rng.randint(1, budget))), classes=classes, budget=budget,
                  u=rng.choice((F(1), F(3, 2), F(2), F(3))))


class StoppingRuleTheorem(unittest.TestCase):
    """Under D1 and D2: the planner's path is a prefix of the direct path on every outcome sequence; a
    planner commitment is a direct commitment on the same belief; the realized regret is at most
    c_max x extra actions; in expectation 0 <= V* - V_direct <= c_max x H."""

    def walk(self, problem, b, spent, planner, cmax):
        a_d = DirectPolicy().choose(problem, b)
        if planner is None:
            a_p = plan(problem, b).choice
            if a_p is None:
                v, label = problem.terminal(b)
                planner = (v - spent, label == "COMMIT", problem.key(b), 0)
            else:
                self.assertIsNotNone(a_d, "the planner acted where the direct policy stopped")
                self.assertEqual(a_p, a_d)  # one kind: interchangeable means equal
        if a_d is None:
            v, _ = problem.terminal(b)
            self.assertIsNotNone(planner, "the direct policy stopped before the planner")
            u_p, committed, key, extra = planner
            if committed:
                self.assertEqual((key, extra), (problem.key(b), 0))
            self.assertGreaterEqual(v, REWARDS.abstain)
            self.assertLessEqual(u_p - (v - spent), cmax * extra)
            return 1
        c = problem.cost(b, a_d)
        nxt = None if planner is None else planner[:3] + (planner[3] + 1,)
        return sum(self.walk(problem, nb, spent + c, nxt, cmax) for _, nb in problem.outcomes(b, a_d))

    def test_random_single_kind_problems(self):
        rng = random.Random(DEV_SEED)
        paths = direct = 0
        for i in range(60):
            problem, root = random_single_kind(rng)
            cmax = problem.cost(root, "read")
            with self.subTest(instance=i):
                paths += self.walk(problem, root, F(0), None, cmax)
                f = probe(problem, root, REWARDS)
                v_star = plan(problem, root).value
                v_direct, _ = evaluate_policy(problem, root, DirectPolicy())
                self.assertLessEqual(F(0), v_star - v_direct)
                if f.stopping_only == HOLDS:
                    self.assertEqual(f.direct_value, v_direct)
                    self.assertLessEqual(v_star - v_direct, f.direct_max_cost * f.direct_expected_actions)
                    self.assertLessEqual(f.direct_max_cost * f.direct_expected_actions, f.direct_max_cost * f.direct_depth)
                d = dispatch(structure(budget=4, cost=F(3, 5)), problem, root)
                if d.mode in (Mode.DIRECT, Mode.VERIFY):
                    direct += 1
                    v, _ = evaluate_policy(problem, root, DirectPolicy(d.direct_action))
                    self.assertLessEqual(v_star - v, d.regret_bound)
                elif d.mode is Mode.UNRESOLVED:
                    self.assertEqual(v_star, REWARDS.abstain)
        self.assertGreater(paths, 60)
        self.assertGreater(direct, 5)

    def test_random_two_kind_problems_never_get_an_unsound_certificate(self):
        rng = random.Random(DEV_SEED + 1)
        modes = {}
        for i in range(80):
            problem, root = random_two_kinds(rng)
            d = dispatch(structure(budget=4, cost=F(3, 5)), problem, root, explain=bool(i % 2))
            modes[d.certificate] = modes.get(d.certificate, 0) + 1
            v_star = plan(problem, root).value
            with self.subTest(instance=i, certificate=d.certificate):
                if d.mode in (Mode.DIRECT, Mode.VERIFY):
                    v, _ = evaluate_policy(problem, root, DirectPolicy(d.direct_action))
                    self.assertLessEqual(F(0), v_star - v)
                    self.assertLessEqual(v_star - v, d.regret_bound)
                elif d.mode is Mode.UNRESOLVED:
                    self.assertEqual(v_star, REWARDS.abstain)
                else:
                    self.assertEqual(d.certificate, "PLANNER_REFERENCE")
        self.assertIn("PLANNER_REFERENCE", modes)


# --------------------------------------------------------------------------- the direct path on a host

def item(i, value=500, source="CA", cls="c4"):
    return EvidenceItem(f"{source}{i}", cls, source, source, (1,), F(4), CLEAN, F(value))


class QueueHost:
    """Batches offered in a fixed order; ``kinds`` names each batch's kind."""

    def __init__(self, batches):
        self.batches, self.done, self.executed = dict(batches), set(), []

    def offers(self):
        return tuple(Offer(oid, b[0]) for oid, b in self.batches.items() if oid not in self.done)

    def execute(self, oid):
        kind, items, blocked = self.batches[oid]
        self.done.add(oid)
        self.executed.append(oid)
        return Delivery(tuple(items), "DELIVERED", blocked, (("batch", oid),))


def live():
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    for pid in ("CA", "CB", "FS"):
        assert bn.apply(AddPartition(pid)).disposition is D.COMMITTED
    return bn


def pairs_host(n=3, blocked_at=None, kind="alias"):
    return QueueHost({f"s{j}": (kind, [item(2 * j + 1, 500 + j), item(2 * j + 2, 500 - j)],
                                "CONFLICT" if j == blocked_at else "") for j in range(n)})


def direct(host, budget=4, cost=F(1, 20), finalize=None, u=2):
    bn = live()
    ep = run_direct_episode(bn, host, query(u), REWARDS, budget=budget, cost=cost, finalize=finalize)
    return ep, bn


class DirectEpisodes(unittest.TestCase):
    def test_commits_once_through_bunnynet(self):
        host = pairs_host()
        ep, bn = direct(host)
        self.assertIs(ep.final, Act.COMMIT)
        self.assertEqual(host.executed, ["s0", "s1"])  # 4 readings admit at u = 2
        self.assertEqual(ep.total_cost, F(1, 10))
        self.assertEqual(ep.planning_nodes, 0)
        self.assertIn("DIRECT:", ep.coverage_claim)
        answers = [e for e in bn.audit_log() if e[1] == "ANSWER"]
        self.assertEqual([e[2] for e in answers], ["COMMITTED"])
        self.assertEqual(ep.estimate, F(500))

    def test_no_planner_is_constructed_or_searched(self):
        """C01: the direct path runs with every planning entry point poisoned."""
        def boom(*a, **k):
            raise AssertionError("planner touched on the direct path")

        with mock.patch.object(_Recursion, "__init__", boom), mock.patch.object(DesignBank, "__init__", boom), \
                mock.patch.object(DesignBank, "view", boom), mock.patch.object(RetrievalProblem, "__init__", boom), \
                mock.patch.object(PlanningOracle, "__init__", boom):
            ep, _ = direct(pairs_host())
        self.assertIs(ep.final, Act.COMMIT)

    def test_two_kinds_on_offer_violate_the_precondition(self):
        host = QueueHost({"e": ("entity", [item(1)], ""), "a": ("alias", [item(2)], "")})
        ep, bn = direct(host)
        self.assertIs(ep.final, Act.ABSTAIN)
        self.assertTrue(ep.reason.startswith("DIRECT_PRECONDITION_VIOLATED: 2 evidence kinds"))
        self.assertEqual(host.executed, [])
        self.assertFalse(bn.state.block_ids())

    def test_budget_and_exhausted_offers_abstain_on_the_live_disposition(self):
        host = pairs_host()
        ep, _ = direct(host, budget=1)
        self.assertEqual(host.executed, ["s0"])
        self.assertTrue(ep.reason.startswith("NOT_ADMITTED"))
        none, _ = direct(pairs_host(), budget=0)
        self.assertTrue(none.reason.startswith(live().assess(query()).disposition.value))  # nothing acquired
        self.assertEqual(none.total_cost, 0)
        short = pairs_host(n=1)
        out, _ = direct(short)
        self.assertEqual((short.executed, out.final), (["s0"], Act.ABSTAIN))

    def test_a_blocking_host_prevents_commitment(self):
        host = pairs_host(blocked_at=1)
        ep, bn = direct(host)
        self.assertEqual(ep.reason, "HOST_BLOCKED: CONFLICT")
        self.assertEqual([e for e in bn.audit_log() if e[1] == "ANSWER"], [])

    def test_a_refused_unit_fails_closed_and_preserves_committed_state(self):
        """C20: a rejected transition leaves the committed state as it was."""
        host = QueueHost({"s0": ("alias", [item(1), item(2)], ""), "s1": ("alias", [item(1), item(3)], "")})
        ep, bn = direct(host)
        self.assertEqual(ep.reason, "EVIDENCE_REFUSED: CA1: REJECTED_STRUCTURAL")
        ref = live()
        for it in (item(1), item(2)):
            ref.apply(AddEvidence(it.partition, it.block(), it.provenance))
        self.assertEqual(bn.state.digest(), ref.state.digest())
        self.assertEqual(sorted(bn.state.block_ids()), ["CA1", "CA2"])

    def test_finalization_revisions_and_abstention(self):
        q = query()
        ep, _ = direct(pairs_host(), finalize=lambda bn: Finalization(q, abstain="CONTRADICTION_DETECTED: test"))
        self.assertEqual((ep.final, ep.reason), (Act.ABSTAIN, "CONTRADICTION_DETECTED: test"))
        bad = Finalization(q, revisions=(AddPartition("CA"),))  # re-adding a partition is refused
        ep2, _ = direct(pairs_host(), finalize=lambda bn: bad)
        self.assertTrue(ep2.reason.startswith("REVISION_REJECTED"))

    def test_forged_tampered_and_stale_certificates_are_rejected(self):
        """C19 on the direct path's live state: only an authentic, live admission commits."""
        ep, bn = direct(pairs_host())
        self.assertIs(ep.final, Act.COMMIT)
        q = query()
        before = bn.state.digest()
        rep, cert = bn.admit(q)
        other = live()
        for it in (item(1, 500), item(2, 500), item(3, 501), item(4, 499)):
            other.apply(AddEvidence(it.partition, it.block(), it.provenance))
        _, foreign = other.admit(q)
        self.assertIs(bn.commit_answer(q, foreign).disposition, D.REJECTED_CERTIFICATE)
        tampered = replace(cert, prior_digest="0" * 64)
        self.assertIs(bn.commit_answer(q, tampered).disposition, D.REJECTED_CERTIFICATE)
        self.assertEqual(bn.state.digest(), before)
        it = item(9, 500)
        self.assertIs(bn.apply(AddEvidence(it.partition, it.block(), it.provenance)).disposition, D.COMMITTED)
        self.assertIs(bn.commit_answer(q, cert).disposition, D.REJECTED_STALE)

    def test_equal_to_the_controller_when_the_planner_continues(self):
        """Under D1 with a cheap select the planner never stops early: identical episodes."""
        bank = DesignBank((C4,), query(), assumptions=ASSUMPTIONS)
        model = YieldModel({"alias": (F(1, 20), (YieldOutcome(1, (("c4", 2),)),))}, provenance="test")
        bn_c, host_c = live(), pairs_host()
        ctrl = run_hosted_episode(bn_c, host_c, query(), REWARDS, ExactPolicy(), bank=bank, model=model, budget=4)
        host_d = pairs_host()
        dct, bn_d = direct(host_d)
        self.assertEqual(host_c.executed, host_d.executed)
        self.assertEqual((ctrl.final, ctrl.estimate, ctrl.radius_upper), (dct.final, dct.estimate, dct.radius_upper))
        self.assertEqual(bn_c.state.digest(), bn_d.state.digest())
        self.assertGreater(ctrl.planning_nodes, 0)
        self.assertEqual(dct.planning_nodes, 0)

    def test_specification_errors(self):
        with self.assertRaises(SpecificationError):
            run_direct_episode(live(), pairs_host(), query(), (1, 0), budget=1, cost=0)
        with self.assertRaises(SpecificationError):
            run_direct_episode(live(), pairs_host(), query(), REWARDS, budget=-1, cost=0)
        with self.assertRaises(SpecificationError):
            run_direct_episode(live(), pairs_host(), query(), REWARDS, budget=1, cost=-1)


class DirectPolicyProtocol(unittest.TestCase):
    def test_first_available_action_and_certified_action(self):
        problem, root = hosted({"a": (F(1, 20), ((F(1), (("c4", 1),), ()),)),
                                "b": (F(1, 20), ((F(1), (("c4", 4),), ()),))}, (("a", 1), ("b", 1)))
        self.assertEqual(DirectPolicy().choose(problem, root), "a")
        self.assertEqual(DirectPolicy("b").choose(problem, root), "b")
        gone = RetrievalBelief((), (("a", 1),), 1, False)
        self.assertIsNone(DirectPolicy("b").choose(problem, gone))
        admitted = RetrievalBelief((("c4", 4),), (("a", 1),), 1, False)
        policy = DirectPolicy()
        self.assertIsNone(policy.choose(problem, admitted))
        self.assertEqual(policy.nodes, 1)


if __name__ == "__main__":
    unittest.main()
