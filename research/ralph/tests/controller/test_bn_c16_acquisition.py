"""BN-C16: decision-theoretic acquisition over BunnyNet (R9D), with the BN-C15 interplay.

Each scenario's numbers are derived by hand in ralph/scenarios.py; these tests check them
exactly. Values are exact under the declared rewards, costs and outcome model.
"""
import unittest
from fractions import Fraction as F

from ralph.bunnynet import (BunnyNet, CoverageSpec, Disposition as D, EvidenceBlock, INDEPENDENT_BLOCKS,
                            KNOWN_COVARIANCE, LINEAR_MODEL, NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE,
                            GAUSSIAN_NOISE, AddEvidence, AddPartition, AdmissionQuery, RevokeSource)
from ralph.bunnynet.governor import EpistemicGovernor
from ralph.bunnynet.provenance import worst_case_perturbation
from ralph.bunnynet.resources import Meter
from ralph.contracts import Act
from ralph.controller import (AcquisitionProblem, Belief, DesignView, ExactPolicy, IdentifiabilityFirstPolicy,
                              InformationPolicy, LookaheadPolicy, PlanningOracle, baseline_policies, run_episode,
                              run_sequential_sign)
from ralph.decision import evaluate_policy, one_step_values, plan
from ralph.evidence import Candidate, SyntheticLinearWorld
from ralph.scenarios import (CLEAN, all_scenarios, s1_informative_vs_relevant, s2_calibration_vs_correlated,
                             s3_complementarity, s4_abstention, s5_stochastic_outcomes)


def problem(sc):
    bn = sc.fresh()
    return bn, AcquisitionProblem(PlanningOracle(bn.state, sc.candidates, sc.query()), sc.rewards, sc.max_acquisitions)


def episode(sc, policy, world=None):
    bn = sc.fresh()
    ep = run_episode(bn, world or sc.world, sc.candidates, sc.query(), sc.rewards, policy,
                     max_acquisitions=sc.max_acquisitions)
    return bn, ep


class Lessons(unittest.TestCase):
    def test_s1_most_informative_is_not_most_relevant(self):
        sc = s1_informative_vs_relevant()
        bn, pr = problem(sc)
        info = InformationPolicy(sc.prior_precision(), 1)
        self.assertEqual(info.gain_ratio(pr, frozenset(), "y_precise"), 81)
        self.assertEqual(info.gain_ratio(pr, frozenset(), "x1"), F(9, 5))
        _, ep = episode(sc, InformationPolicy(sc.prior_precision(), 1))
        self.assertEqual((ep.acquired(), ep.final), (("y_precise",), Act.ABSTAIN))
        self.assertEqual(ep.net, -F(1, 10))
        for pol in (LookaheadPolicy(1), ExactPolicy()):
            _, ep = episode(sc, pol)
            self.assertEqual((ep.acquired(), ep.final, ep.net), (("x1",), Act.COMMIT, F(9, 10)))

    def test_s2_calibration_beats_a_correlated_read(self):
        sc = s2_calibration_vs_correlated()
        bn, pr = problem(sc)
        info = InformationPolicy(sc.prior_precision(), 1)
        self.assertEqual(info.gain_ratio(pr, frozenset(), "corr"), F(203, 3))
        self.assertEqual(info.gain_ratio(pr, frozenset(), "cal"), F(5, 3))
        self.assertIs(pr.oracle.view(frozenset({"corr"})).disposition, D.NONIDENTIFIABLE_CERTIFIED)
        self.assertEqual(pr.oracle.view(frozenset({"cal"})).variance, 2)
        _, ep = episode(sc, InformationPolicy(sc.prior_precision(), 1))
        self.assertTrue(ep.final is Act.ABSTAIN and ep.reason.startswith("NONIDENTIFIABLE_CERTIFIED"))
        _, ep = episode(sc, ExactPolicy())
        self.assertEqual((ep.acquired(), ep.final), (("cal",), Act.COMMIT))
        self.assertLessEqual(abs(ep.estimate - sc.world.truth(sc.target)), ep.radius_upper)

    def test_s2_misspecified_independence_gives_a_false_admitted_claim(self):
        # The same physical readings, modelled as unbiased reads of mu alone (bias b omitted). BunnyNet
        # admits under the declared (wrong) assumptions; the claim is false in the world (b = 1).
        bn = BunnyNet(1, assumptions=(LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS,
                                      NO_SYSTEMATIC_PERTURBATION))
        bn.apply(AddPartition("field"))
        bn.apply(AddEvidence("field", EvidenceBlock("f0", "field-sensor", ((1,),), ((1,),), (1,)), CLEAN))
        bn.apply(AddEvidence("field", EvidenceBlock("f1", "field-sensor", ((1,),), ((F(1, 100),),), (1,)), CLEAN))
        rep = bn.assess(AdmissionQuery("identity", (1,), 3, CoverageSpec("CHEBYSHEV", F(1, 4))))
        self.assertIs(rep.disposition, D.ADMITTED)
        self.assertGreater(abs(rep.estimate - 0), rep.radius_upper)  # true mu = 0: misspecification is outside the guarantee

    def test_s3_complementarity_defeats_the_myopic_rule(self):
        sc = s3_complementarity()
        bn, pr = problem(sc)
        self.assertTrue(all(j < 0 for _, j in one_step_values(pr, Belief())))
        self.assertEqual(plan(pr, Belief(), depth=1).value, 0)
        self.assertEqual(plan(pr, Belief()).value, F(17, 20))
        self.assertEqual(plan(pr, Belief(), depth=2).value, F(17, 20))
        _, greedy = episode(sc, LookaheadPolicy(1))
        _, dp = episode(sc, ExactPolicy())
        self.assertEqual((greedy.final, greedy.net), (Act.ABSTAIN, 0))
        self.assertEqual((dp.final, dp.net, set(dp.acquired())), (Act.COMMIT, F(17, 20), {"dup", "cal"}))

    def test_s4_abstention_beats_an_unsupported_commitment(self):
        sc = s4_abstention()
        _, dp = episode(sc, ExactPolicy())
        self.assertEqual((dp.final, dp.acquired(), dp.net), (Act.ABSTAIN, (), 0))
        # Read everything anyway: BunnyNet still refuses, because B_prov = 2 > u_max = 1 for any n.
        bn, ep = episode(sc, IdentifiabilityFirstPolicy(3))
        self.assertEqual((ep.final, ep.net), (Act.ABSTAIN, -F(3, 10)))
        rep = bn.assess(sc.query())
        self.assertIs(rep.disposition, D.NOT_ADMITTED)
        self.assertEqual(rep.bias_rational, 2)
        self.assertEqual(rep.obligation, "D >= 0")
        # The variance-only radius would admit, and it is false in a world inside the declared bound.
        k_sq = 4
        self.assertLessEqual(k_sq * rep.variance, sc.u_max ** 2)
        self.assertGreater(abs(rep.estimate - sc.world.truth(sc.target)), 1)
        self.assertEqual(rep.estimate - sc.world.truth(sc.target), 2)
        bias = sc.candidates[0].provenance.bias
        eta = worst_case_perturbation((F(1, 3),), bias)  # per read; the world applies it to every read
        self.assertEqual(eta, (2,))

    def test_s5_explicit_outcome_model_changes_the_plan(self):
        sc = s5_stochastic_outcomes()
        bn, pr = problem(sc)
        best = plan(pr, Belief())
        self.assertEqual((best.value, best.action), (F(17, 20), "ACQUIRE(risky)"))
        self.assertEqual(dict(one_step_values(pr, Belief())), {"risky": F(9, 20), "safe": F(4, 5)})
        greedy_value, _ = evaluate_policy(pr, Belief(), LookaheadPolicy(1))
        self.assertEqual(greedy_value, F(4, 5))
        realized = {label: episode(sc, ExactPolicy(), w)[1] for label, w in sc.worlds}
        self.assertEqual(realized["risky_succeeds"].acquired(), ("risky",))
        self.assertEqual(realized["risky_fails"].acquired(), ("safe",))  # adapts after the failure
        self.assertEqual(realized["risky_fails"].steps[0].disposition, "ACQUISITION_FAILED")
        self.assertEqual(realized["risky_fails"].net, F(3, 4))  # below greedy's 4/5 in this realization
        self.assertEqual(realized["risky_succeeds"].net, F(19, 20))


class Optimality(unittest.TestCase):
    def test_exact_dp_bounds_every_baseline_in_expectation(self):
        for sc in all_scenarios():
            bn, pr = problem(sc)
            best = plan(pr, Belief()).value
            for pol in baseline_policies(sc.prior_precision(), sc.max_acquisitions):
                v, _ = evaluate_policy(pr, Belief(), pol)
                self.assertLessEqual(v, best, (sc.name, pol.name))
                if pol.name == "exact_dp":
                    self.assertEqual(v, best)

    def test_realized_value_equals_plan_when_outcomes_are_deterministic(self):
        for sc in (s1_informative_vs_relevant(), s2_calibration_vs_correlated(), s3_complementarity(),
                   s4_abstention()):
            bn, pr = problem(sc)
            _, ep = episode(sc, ExactPolicy())
            self.assertEqual(ep.net, plan(pr, Belief()).value, sc.name)


class Constraints(unittest.TestCase):
    def test_commit_only_through_bunnynet_answer_commitment(self):
        for sc in all_scenarios():
            for pol in baseline_policies(sc.prior_precision(), sc.max_acquisitions):
                for _, world in (sc.worlds or (("w", sc.world),)):
                    bn, ep = episode(sc, pol, world)
                    answers = [e for e in bn.audit_log() if e[1] == "ANSWER"]
                    if ep.final is Act.COMMIT:
                        self.assertEqual([e[2] for e in answers], ["COMMITTED"])
                        self.assertEqual(ep.data_looks, 1)
                        self.assertLessEqual(abs(ep.estimate - world.truth(sc.target)), ep.radius_upper)
                        self.assertIn("DESIGN_DETERMINED", ep.coverage_claim)
                    else:
                        self.assertEqual(answers, [])
                        self.assertIsNone(ep.estimate)

    def test_planning_view_cannot_read_data(self):
        self.assertFalse(hasattr(DesignView, "estimate"))
        self.assertNotIn("estimate", DesignView.__dataclass_fields__)

    def test_planned_views_equal_live_views(self):
        # Design-determinedness, checked: after each real acquisition the live state's design
        # quantities equal the planner's placeholder prediction exactly.
        fields = ("disposition", "identifiability", "variance", "bias_rational", "bias_sqrt_terms",
                  "radius_lower", "radius_upper", "k_squared")
        for sc in all_scenarios():
            bn = sc.fresh()
            oracle = PlanningOracle(bn.state, sc.candidates, sc.query())
            acquired = frozenset()
            for c in sc.candidates[: sc.max_acquisitions]:
                bn.apply(AddEvidence(c.partition, c.block(sc.world.acquire(c)), c.provenance))
                acquired |= {c.cid}
                live = EpistemicGovernor().assess(bn.state, sc.query(), Meter(bn.state.policy))
                planned = oracle.view(acquired)
                for f in fields:
                    self.assertEqual(getattr(live, f), getattr(planned, f), (sc.name, c.cid, f))

    def test_revision_forces_replanning(self):
        sc = s2_calibration_vs_correlated()
        bn = sc.fresh()
        ep = run_episode(bn, sc.world, sc.candidates, sc.query(), sc.rewards, ExactPolicy(), max_acquisitions=2,
                         revisions=((1, RevokeSource("reference-standard")),))
        self.assertEqual(ep.steps[0].candidate, "cal")
        self.assertEqual((ep.steps[1].act, ep.steps[1].disposition), (Act.REVISE, "COMMITTED"))
        self.assertIs(ep.final, Act.ABSTAIN)  # the calibration evidence is gone and cannot be re-read
        self.assertTrue(ep.reason.startswith("NONIDENTIFIABLE_CERTIFIED"))

    def test_stale_admission_after_revision_is_rejected(self):
        sc = s2_calibration_vs_correlated()
        bn = sc.fresh()
        cal = sc.candidates[1]
        bn.apply(AddEvidence(cal.partition, cal.block(sc.world.acquire(cal)), cal.provenance))
        rep, cert = bn.admit(sc.query())
        self.assertIsNotNone(cert)
        bn.apply(RevokeSource("reference-standard"))
        self.assertIs(bn.commit_answer(sc.query(), cert).disposition, D.REJECTED_STALE)

    def test_planning_budget_is_reported_as_resource_exhaustion(self):
        sc = s3_complementarity()
        _, ep = episode(sc, ExactPolicy(max_nodes=2))
        self.assertIs(ep.final, Act.ABSTAIN)
        self.assertTrue(ep.reason.startswith("RESOURCE_EXHAUSTED"))
        self.assertTrue(ep.resource_limited)


class SequentialInterplay(unittest.TestCase):
    """BN-C15 x BN-C16: data-dependent stopping needs the union schedule."""

    def setup(self, gaussian=False):
        tokens = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION)
        bn = BunnyNet(1, assumptions=tokens + ((GAUSSIAN_NOISE,) if gaussian else ()))
        bn.apply(AddPartition("lab"))
        cands = tuple(Candidate(f"m{i}", "lab-instrument", "lab", ((1,),), ((1,),), F(1, 100), CLEAN)
                      for i in range(1, 9))
        return bn, cands, SyntheticLinearWorld((F(6, 5),))

    def test_fixed_time_refused_for_adaptive_looks(self):
        bn, cands, world = self.setup()
        ep = run_sequential_sign(bn, world, cands, model="identity", target=(1,), u_max=100, alpha=F(1, 4),
                                 monitoring="FIXED_TIME")
        self.assertIs(ep.final, Act.ABSTAIN)
        self.assertTrue(ep.reason.startswith("UNSUPPORTED_ASSUMPTION"))
        self.assertEqual(ep.looks, 1)

    def test_chebyshev_union_radius_grows_negative_result(self):
        bn, cands, world = self.setup()
        ep = run_sequential_sign(bn, world, cands, model="identity", target=(1,), u_max=100, alpha=F(1, 4))
        self.assertIs(ep.final, Act.ABSTAIN)
        radii = [r for r in ep.radii if r is not None]
        self.assertEqual(len(radii), 8)
        self.assertTrue(all(a < b for a, b in zip(radii, radii[1:])))  # k_t^2 V_t grows like t
        self.assertTrue(all(c.startswith("CHEBYSHEV_EXACT_RATIONAL:UNION_BOUND") for c in ep.claims))

    def test_gaussian_union_schedule_commits_with_labelled_claim(self):
        bn, cands, world = self.setup(gaussian=True)
        ep = run_sequential_sign(bn, world, cands, model="identity", target=(1,), u_max=100, alpha=F(1, 4),
                                 kind="GAUSSIAN")
        self.assertIs(ep.final, Act.COMMIT)
        self.assertEqual(ep.sign, 1)
        self.assertGreater(ep.looks, 1)  # several looks were needed: the stopping time was data-dependent
        self.assertTrue(all(c.startswith("GAUSSIAN_QUANTILE_FLOAT_VERIFIED_WITH_MARGIN:UNION_BOUND") for c in ep.claims))
        self.assertLess(ep.radii[-1], F(6, 5))
        self.assertLess(ep.radii[-1], ep.radii[0])


if __name__ == "__main__":
    unittest.main()
