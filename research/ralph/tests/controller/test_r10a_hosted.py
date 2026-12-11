"""R10A: the unchanged R9D controller driving a host whose action yields are unknown in advance."""
import unittest
from fractions import Fraction

from ralph.bunnynet import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE, LINEAR_MODEL,
                            NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, AddPartition, AdmissionQuery, BunnyNet,
                            CoverageSpec, Disposition as D, RevokeSource)
from ralph.bunnynet.contracts import BiasModel
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.provenance import BlockProvenance
from ralph.contracts import Act, TerminalRewards
from ralph.controller import ExactPolicy, LookaheadPolicy, NoAcquisitionPolicy
from ralph.decision import evaluate_policy, plan
from ralph.hosted import (DesignBank, Delivery, EvidenceClass, EvidenceItem, Finalization, MemoPolicy, Offer,
                          PlanningModelMismatch, RetrievalBelief, RetrievalProblem, YieldModel, YieldOutcome,
                          run_hosted_episode)

ASSUMPTIONS = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
               BOUNDED_SYSTEMATIC_PERTURBATION)
CLEAN = BlockProvenance(clean=True)
BIASED = BlockProvenance(bias=BiasModel(((1,),), 2, "declared offset within 2"))
CLASSES = (EvidenceClass("c4", "CA", (1,), 4, CLEAN), EvidenceClass("b1", "FS", (1,), 1, BIASED))
REWARDS = TerminalRewards(1, 0)


def query(u=2, alpha=Fraction(1, 4)):
    # k = 2: two clean readings of variance 4 give U = 2 sqrt 2 > 2, four give U = 2 (admitted)
    return AdmissionQuery("identity", (1,), u, CoverageSpec("CHEBYSHEV", alpha))


def model(cost=Fraction(1, 20), alias=None):
    alias = alias or (YieldOutcome(Fraction(1, 2), (("c4", 4),)), YieldOutcome(Fraction(1, 2), ()))
    return YieldModel({"entity": (cost, (YieldOutcome(1, (("c4", 2),), (("alias", 1),)),)),
                       "alias": (cost, alias)}, provenance="test declaration")


def live():
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    for pid in ("CA", "CB", "FS"):
        assert bn.apply(AddPartition(pid)).disposition is D.COMMITTED
    return bn


def item(i, source="CA", value=500, variance=4, prov=CLEAN, cls="c4"):
    return EvidenceItem(f"{source}{i}", cls, source, source, (1,), Fraction(variance), prov, Fraction(value))


class ListHost:
    """Batches of items behind named offers; a batch may reveal further offers."""

    def __init__(self, batches, start):
        self.batches, self.known, self.done, self.executed = batches, list(start), set(), []

    def offers(self):
        return tuple(Offer(n, self.batches[n][0]) for n in self.known if n not in self.done)

    def execute(self, oid):
        kind, items, reveals, blocked = self.batches[oid]
        self.done.add(oid)
        self.executed.append(oid)
        self.known += [r for r in reveals if r not in self.known]
        return Delivery(tuple(items), "DELIVERED", blocked, (("batch", oid),))


def world(values=(500, 501, 499, 502, 498, 500), blocked=""):
    v = values
    return ListHost({"E": ("entity", [item(1, value=v[0]), item(2, value=v[1])], ["A"], ""),
                     "A": ("alias", [item(3, value=v[2]), item(4, value=v[3]), item(5, value=v[4]),
                                     item(6, value=v[5])], [], blocked)}, ["E"])


def episode(host, policy=None, q=None, m=None, budget=4, **kw):
    q = q or query()
    bank = DesignBank(CLASSES, q, assumptions=ASSUMPTIONS)
    bn = live()
    ep = run_hosted_episode(bn, host, q, REWARDS, policy or ExactPolicy(), bank=bank, model=m or model(),
                            budget=budget, **kw)
    return ep, bn


class TestDeclarations(unittest.TestCase):
    def test_yield_model_needs_provenance_and_normalized_outcomes(self):
        with self.assertRaises(SpecificationError):
            YieldModel({"k": (0, (YieldOutcome(1, ()),))}, provenance=" ")
        with self.assertRaises(SpecificationError):
            YieldModel({"k": (0, (YieldOutcome(Fraction(1, 2), ()),))}, provenance="x")
        with self.assertRaises(SpecificationError):
            YieldOutcome(0, ())
        with self.assertRaises(SpecificationError):
            YieldModel({"k": (-1, (YieldOutcome(1, ()),))}, provenance="x")

    def test_unknown_class_in_the_model_is_refused(self):
        bank = DesignBank(CLASSES, query(), assumptions=ASSUMPTIONS)
        bad = YieldModel({"k": (0, (YieldOutcome(1, (("zz", 1),)),))}, provenance="x")
        with self.assertRaises(SpecificationError):
            RetrievalProblem(bank, bad, REWARDS, 3)

    def test_outcomes_are_merged_and_sum_to_one(self):
        bank = DesignBank(CLASSES, query(), assumptions=ASSUMPTIONS)
        m = YieldModel({"k": (0, (YieldOutcome(Fraction(1, 3), (("c4", 1),)), YieldOutcome(Fraction(1, 3), (("c4", 1),)),
                                  YieldOutcome(Fraction(1, 3), ())))}, provenance="x")
        p = RetrievalProblem(bank, m, REWARDS, 3)
        outs = p.outcomes(RetrievalBelief((), (("k", 1),), 0), "k")
        self.assertEqual([o[0] for o in outs], [Fraction(2, 3), Fraction(1, 3)])
        self.assertEqual(sum(o[0] for o in outs), 1)

    def test_bank_view_has_no_estimate(self):
        bank = DesignBank(CLASSES, query(), assumptions=ASSUMPTIONS)
        view = bank.view((("c4", 4),))
        self.assertFalse(hasattr(view, "estimate"))
        self.assertIs(view.disposition, D.ADMITTED)  # 4 clean readings of variance 4: V = 1, U = 2 <= 2
        self.assertIs(bank.view((("c4", 3),)).disposition, D.NOT_ADMITTED)


class TestEpisodes(unittest.TestCase):
    def test_commit_only_through_bunnynet_answer(self):
        ep, bn = episode(world())
        self.assertIs(ep.final, Act.COMMIT)
        answers = [e for e in bn.audit_log() if e[1] == "ANSWER"]
        self.assertEqual(answers, [answers[0]])
        self.assertEqual(answers[0][2], D.COMMITTED.value)
        self.assertEqual(ep.data_looks, 1)
        self.assertIn("HOSTED_DESIGN_DETERMINED", ep.coverage_claim)

    def test_abstain_leaves_no_answer(self):
        host = ListHost({"E": ("entity", [item(1)], [], "")}, ["E"])
        ep, bn = episode(host)
        self.assertIs(ep.final, Act.ABSTAIN)
        self.assertFalse([e for e in bn.audit_log() if e[1] == "ANSWER"])

    def test_steps_attribute_controller_and_adapter(self):
        ep, _ = episode(world())
        acquires = [s for s in ep.steps if s.act is Act.ACQUIRE]
        self.assertEqual([dict(s.detail)["controller_choice"] for s in acquires], ["entity", "alias"])
        self.assertEqual([dict(s.detail)["adapter_offer"] for s in acquires], ["E", "A"])

    def test_values_never_reach_planning(self):
        a, b = world(), world(values=(900, 100, 0, 999, 3, 777))
        ea, _ = episode(a)
        eb, _ = episode(b)
        self.assertEqual(a.executed, b.executed)
        self.assertEqual([s.candidate for s in ea.steps if s.act is Act.ACQUIRE],
                         [s.candidate for s in eb.steps if s.act is Act.ACQUIRE])

    def test_planned_equals_live_or_the_episode_fails_closed(self):
        # a delivered unit whose variance differs from its declared class: planning no longer describes the state
        host = ListHost({"E": ("entity", [item(1, variance=1)], [], "")}, ["E"])
        with self.assertRaises(PlanningModelMismatch):
            episode(host)

    def test_blocked_host_abstains_and_stops(self):
        host = ListHost({"E": ("entity", [item(1), item(2)], ["A"], "IDENTITY_CONFLICT"),
                         "A": ("alias", [item(3), item(4)], [], "")}, ["E"])
        ep, bn = episode(host)
        self.assertIs(ep.final, Act.ABSTAIN)
        self.assertTrue(ep.reason.startswith("HOST_BLOCKED"))
        self.assertEqual(host.executed, ["E"])  # a blocked belief has no action worth taking
        self.assertFalse([e for e in bn.audit_log() if e[1] == "ANSWER"])

    def test_budget_is_respected_and_foreseen(self):
        # with one select the model says admission is out of reach (2 readings): the plan does not spend it
        ep, _ = episode(world(), budget=1)
        self.assertEqual(sum(s.act is Act.ACQUIRE for s in ep.steps), 0)
        self.assertIs(ep.final, Act.ABSTAIN)
        ep2, _ = episode(world(), budget=2)
        self.assertEqual(sum(s.act is Act.ACQUIRE for s in ep2.steps), 2)
        self.assertIs(ep2.final, Act.COMMIT)

    def test_planning_exhaustion_is_reported_not_hidden(self):
        ep, _ = episode(world(), policy=ExactPolicy(max_nodes=1))
        self.assertIs(ep.final, Act.ABSTAIN)
        self.assertTrue(ep.reason.startswith("RESOURCE_EXHAUSTED"))
        self.assertTrue(ep.resource_limited)

    def test_bank_query_must_be_the_episode_query(self):
        bank = DesignBank(CLASSES, query(alpha=Fraction(1, 2)), assumptions=ASSUMPTIONS)
        with self.assertRaises(SpecificationError):
            run_hosted_episode(live(), world(), query(), REWARDS, ExactPolicy(), bank=bank, model=model(), budget=4)

    def test_finalization_revises_through_bunnynet_and_can_abstain(self):
        def revoke(bn):
            return Finalization(query(), (RevokeSource("CB"),), "", (("why", "test"),))
        host = ListHost({"E": ("entity", [item(1), item(2), item(1, source="CB"), item(2, source="CB")], [], "")},
                        ["E"])
        ep, bn = episode(host, finalize=revoke)
        revise = [s for s in ep.steps if s.act is Act.REVISE]
        self.assertEqual([s.disposition for s in revise], [D.COMMITTED.value])
        self.assertIsNone(bn.state.source_partition("CB"))

        def refuse(bn):
            return Finalization(query(), (), "CONTRADICTION_DETECTED: test")
        ep2, bn2 = episode(world(), finalize=refuse)
        self.assertIs(ep2.final, Act.ABSTAIN)
        self.assertEqual(ep2.data_looks, 1)
        self.assertFalse([e for e in bn2.audit_log() if e[1] == "ANSWER"])


class TestDecisionValues(unittest.TestCase):
    """Exact values under the declared model: the plan against the stop-when-admitted rule."""

    def threshold(self, problem, b):
        if problem.terminal(b)[1] == "COMMIT":
            return None
        acts = problem.actions(b)
        return acts[0] if acts else None

    def values(self, cost, alias):
        bank = DesignBank(CLASSES, query(), assumptions=ASSUMPTIONS)
        p = RetrievalProblem(bank, model(cost, alias), REWARDS, 4)
        b = RetrievalBelief((("c4", 2),), (("alias", 1),), 1)
        return plan(p, b).value, evaluate_policy(p, b, self.threshold)[0], plan(p, b).choice

    def test_cheap_select_threshold_is_optimal(self):
        opt, thr, choice = self.values(Fraction(1, 20), None)
        self.assertEqual(opt, thr)
        self.assertEqual(opt, Fraction(1, 2) - Fraction(1, 20))
        self.assertEqual(choice, "alias")

    def test_costly_select_the_plan_stops_and_beats_the_threshold(self):
        opt, thr, choice = self.values(Fraction(3, 5), None)
        self.assertIsNone(choice)
        self.assertEqual(opt, 0)
        self.assertEqual(thr, Fraction(1, 2) - Fraction(3, 5))
        self.assertGreater(opt, thr)

    def test_the_plan_sees_two_step_complementarity(self):
        # each alias select alone never admits; two of them (revealed one after the other) do
        alias = (YieldOutcome(1, (("c4", 1),), (("alias", 1),)),)
        bank = DesignBank(CLASSES, query(), assumptions=ASSUMPTIONS)
        p = RetrievalProblem(bank, model(Fraction(1, 10), alias), REWARDS, 4)
        b = RetrievalBelief((("c4", 2),), (("alias", 1),), 1)
        self.assertEqual(plan(p, b, depth=1).choice, None)  # myopic: one more reading does not admit
        full = plan(p, b)
        self.assertEqual(full.choice, "alias")
        self.assertEqual(full.value, 1 - 2 * Fraction(1, 10))

    def test_memo_policy_reproduces_fresh_choices(self):
        bank = DesignBank(CLASSES, query(), assumptions=ASSUMPTIONS)
        p = RetrievalProblem(bank, model(), REWARDS, 4)
        memo, fresh = MemoPolicy(ExactPolicy()), ExactPolicy()
        beliefs = [RetrievalBelief((), (("entity", 1),), 0), RetrievalBelief((("c4", 2),), (("alias", 1),), 1),
                   RetrievalBelief((("c4", 6),), (), 2), RetrievalBelief((("b1", 1), ("c4", 1)), (("alias", 2),), 1)]
        for b in beliefs + beliefs:
            self.assertEqual(memo.choose(p, b), fresh.choose(p, b))
        self.assertEqual((memo.misses, memo.hits), (4, 4))
        self.assertLess(memo.nodes, fresh.nodes)
        # a different declared cost is a different problem: no stale reuse
        p2 = RetrievalProblem(bank, model(Fraction(3, 5)), REWARDS, 4)
        self.assertNotEqual(p.signature(), p2.signature())
        self.assertIsNone(memo.choose(p2, beliefs[1]))
        self.assertEqual(memo.misses, 5)

    def test_r9d_policies_run_unchanged(self):
        for policy in (ExactPolicy(), LookaheadPolicy(1), LookaheadPolicy(2), NoAcquisitionPolicy()):
            ep, bn = episode(world(), policy=policy)
            self.assertIn(ep.final, (Act.COMMIT, Act.ABSTAIN))
            commits = [e for e in bn.audit_log() if e[1] == "ANSWER" and e[2] == D.COMMITTED.value]
            self.assertEqual(len(commits), 1 if ep.final is Act.COMMIT else 0)


if __name__ == "__main__":
    unittest.main()
