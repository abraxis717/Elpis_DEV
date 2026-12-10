import dataclasses
import unittest
from math import isclose

from src.voi_reference import PublicScene, PublicSource, expected_terminal
from src.trace_bridge import EvidenceTrace
from src.decision_attribution import (
    audit_public_decision, exact_value_of_chosen_exit,
    confidence_direction, clustered_summary)
from src.diagnostic_fixtures import OneStepUnderreader, CostBlindOverreader


def s(p=1.0,cost=0.045,roles=('A','B')):
    return PublicScene(tuple(PublicSource(role,p,cost) for role in roles))


class DecisionAttributionTests(unittest.TestCase):
    def test_exact_unknown(self):
        self.assertEqual(exact_value_of_chosen_exit(s(),EvidenceTrace(),'EXIT(UNKNOWN)'),0.3)

    def test_support_required_for_signed_exit(self):
        with self.assertRaises(ValueError):
            exact_value_of_chosen_exit(s(),EvidenceTrace(),'EXIT(+1)')

    def test_invalid_exit(self):
        with self.assertRaises(ValueError):
            exact_value_of_chosen_exit(s(),EvidenceTrace(),'EXIT(CERTAIN)')

    def test_signed_exact_positive_and_negative(self):
        scene=s(0.8)
        tr=EvidenceTrace(((1,-1),(0,1)))
        q=exact_value_of_chosen_exit(scene,tr,'EXIT(+1)')
        self.assertAlmostEqual(q,-0.36,places=12)
        self.assertAlmostEqual(exact_value_of_chosen_exit(scene,tr,'EXIT(-1)'),+0.36,places=12)

    def test_chronological_order_does_not_change_exact_exit(self):
        scene=s(0.8)
        x=EvidenceTrace(((0,1),(1,-1)))
        y=EvidenceTrace(((1,-1),(0,1)))
        self.assertEqual(exact_value_of_chosen_exit(scene,x,'EXIT(-1)'),
                         exact_value_of_chosen_exit(scene,y,'EXIT(-1)'))

    def test_confidence_negative(self):
        self.assertEqual(confidence_direction(-0.1,0.01),'UNPROFITABLE')

    def test_confidence_positive(self):
        self.assertEqual(confidence_direction(+0.1,0.01),'PROFITABLE')

    def test_confidence_overlap(self):
        self.assertEqual(confidence_direction(0.01,0.1),'UNCERTAIN')

    def test_confidence_single_sample(self):
        self.assertEqual(confidence_direction(-1,None),'UNCERTAIN')

    def test_confidence_nonfinite(self):
        with self.assertRaises(ValueError): confidence_direction(float('nan'),0.1)
        with self.assertRaises(ValueError): confidence_direction(1,float('inf'))
        with self.assertRaises(ValueError): confidence_direction(1,-0.1)

    def test_underreading_detected_by_conditional_continuation(self):
        result=audit_public_decision(s(),EvidenceTrace(),OneStepUnderreader(),
            family='perfect',episode_id=0,worlds=8)
        self.assertEqual(result.action,'EXIT(UNKNOWN)')
        self.assertEqual(result.candidate_coverage,'FULL')
        self.assertEqual(len(result.rows),2)
        self.assertTrue(all(r.opportunity=='MISSED_PROFITABLE_READ' for r in result.rows))
        self.assertAlmostEqual(result.rows[0].conditional_advantage,0.61,places=9)
        self.assertAlmostEqual(result.rows[0].predicted_advantage,-0.045,places=9)
        self.assertAlmostEqual(result.bayes_optimal_value,0.91,places=9)
        self.assertAlmostEqual(result.expected_policy_gap,0.61,places=9)

    def test_overreading_detected_by_conditional_continuation(self):
        result=audit_public_decision(s(0.55,0.16),EvidenceTrace(),CostBlindOverreader(),
            family='weak',episode_id=1,worlds=8)
        self.assertEqual(result.action,'READ(0)')
        self.assertTrue(result.rows[0].selected)
        self.assertEqual(result.rows[0].opportunity,'OVERREAD')
        self.assertAlmostEqual(result.rows[0].conditional_advantage,-0.32,places=9)
        self.assertAlmostEqual(result.bayes_optimal_value,0.3,places=9)

    def test_all_a_guard_replaces_infeasible_read(self):
        result=audit_public_decision(s(0.75,0.05,('A','A','A')),
            EvidenceTrace(),CostBlindOverreader(),
            family='all_a',episode_id=2,worlds=8,compute_exact=True)
        self.assertEqual(result.action,'EXIT(UNKNOWN)')
        self.assertTrue(all(r.opportunity=='STRUCTURALLY_INFEASIBLE' for r in result.rows))
        self.assertAlmostEqual(result.policy_conditioned_value,0.3,places=9)
        self.assertAlmostEqual(result.bayes_optimal_value,0.3,places=9)

    def test_partial_candidate_coverage_disclosed(self):
        result=audit_public_decision(s(0.95,0.01,('A','A','B','B')),
            EvidenceTrace(),CostBlindOverreader(),family='topk',episode_id=3,
            worlds=8,max_candidates=2,compute_exact=False)
        self.assertEqual(result.candidate_coverage,'PARTIAL')
        self.assertEqual(len(result.rows),2)
        self.assertIsNone(result.bayes_optimal_value)

    def test_last_read_allows_exit_and_no_counterfactual(self):
        scene=s(0.8,0.04,('A','B','A','B'))
        tr=EvidenceTrace(((0,1),(1,-1),(2,1),(3,-1)))
        result=audit_public_decision(scene,tr,OneStepUnderreader(),
            family='terminal',episode_id=4,worlds=8)
        self.assertTrue(result.action.startswith('EXIT('))
        self.assertEqual(result.evaluated_worlds,0)
        self.assertEqual(result.candidate_coverage,'NONE')

    def test_invalid_draw_budgets(self):
        with self.assertRaises(ValueError):
            audit_public_decision(s(),EvidenceTrace(),OneStepUnderreader(),
                family='bad',episode_id=0,worlds=1)
        with self.assertRaises(ValueError):
            audit_public_decision(s(),EvidenceTrace(),OneStepUnderreader(),
                family='bad',episode_id=0,max_candidates=17)

    def test_repeatability_independent_of_python_hash(self):
        kw=dict(family='stable',episode_id=21,worlds=16,compute_exact=False)
        a=audit_public_decision(s(0.8),EvidenceTrace(),OneStepUnderreader(),**kw)
        b=audit_public_decision(s(0.8),EvidenceTrace(),OneStepUnderreader(),**kw)
        self.assertEqual(a,b)

    def test_no_cross_episode_state_mutation(self):
        tr=EvidenceTrace(((0,1),))
        dec=audit_public_decision(s(0.75),tr,OneStepUnderreader(),
            family='state',episode_id=20,worlds=8)
        self.assertEqual(tr,EvidenceTrace(((0,1),)))
        self.assertEqual(dec.depth,1)
        self.assertEqual(dec.rows[0].source_index,1)

    def test_clustering_by_episode_not_candidates(self):
        a=audit_public_decision(s(),EvidenceTrace(),OneStepUnderreader(),
            family='perfect',episode_id=10,worlds=8)
        b=dataclasses.replace(a,episode_id=10)
        c=dataclasses.replace(a,episode_id=11)
        grouped=clustered_summary((a,b,c))
        self.assertEqual(grouped[0]['candidate_rows'],6)
        self.assertEqual(grouped[0]['independent_episode_clusters'],2)
        self.assertEqual(grouped[0]['decisions'],3)
        self.assertEqual(grouped[0]['missed_profitable_read'],6)

    def test_empty_summary_rejected(self):
        with self.assertRaises(ValueError):clustered_summary(())

    def test_mixed_family_depth_grouping(self):
        a=audit_public_decision(s(),EvidenceTrace(),OneStepUnderreader(),
            family='a',episode_id=0,worlds=8)
        b=dataclasses.replace(a,family='b',depth=2,episode_id=1)
        self.assertEqual(len(clustered_summary((a,b))),2)

    def test_public_policy_not_called_with_hidden_world(self):
        class GuardPolicy(OneStepUnderreader):
            def score(self,scene,trace):
                self_outer.assertIsInstance(scene,PublicScene)
                self_outer.assertIsInstance(trace,EvidenceTrace)
                self_outer.assertFalse(hasattr(scene,'true_a'))
                self_outer.assertFalse(hasattr(scene,'_sources'))
                return super().score(scene,trace)
        self_outer=self
        audit_public_decision(s(),EvidenceTrace(),GuardPolicy(),
            family='private',episode_id=12,worlds=8)


if __name__=='__main__':unittest.main()
