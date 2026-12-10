"""R20M0G independent controls: regret identity, depth flow, isolation."""
from __future__ import annotations
import unittest
from src.voi_reference import PublicScene, PublicSource, ExactVOI
from src.trace_bridge import EvidenceTrace
from src.diagnostic_fixtures import OneStepUnderreader,CostBlindOverreader
from src.regret_flow import decompose_regret
from src.exact_policy_value import evaluate_frozen_policy
from src.rollout_audit import Scores


class FrozenExit:
    def score(self,scene,trace):
        return Scores((),.3,'EXIT(UNKNOWN)')

class TamperRoot:
    def __init__(self):self.counter=0
    def score(self,scene,trace):
        self.counter+=1
        return Scores((),.3+self.counter*.001,'EXIT(UNKNOWN)')

class IllegalBudget:
    def score(self,scene,trace):
        return Scores(((0,1),),.3,'EXIT(UNKNOWN)')

class TestRegretFlow(unittest.TestCase):
    def assert_identity(self,sc,pol,mode='post_guard',trace=EvidenceTrace()):
        result=decompose_regret(sc,trace,pol,mode=mode)
        ref=evaluate_frozen_policy(sc,trace,pol,mode=mode)
        opt=ExactVOI(sc).solve(trace.bayesian_state(sc))
        self.assertAlmostEqual(result.policy_value,ref.policy_value,places=9)
        self.assertAlmostEqual(result.optimal_value,opt.value,places=9)
        self.assertAlmostEqual(result.total_regret,sum(x.signed_contribution for x in result.depth),places=9)
        self.assertAlmostEqual(result.total_regret, result.optimal_value-result.policy_value,places=9)
        self.assertLess(abs(result.identity_error),2e-9)
        self.assertGreaterEqual(result.total_regret,-1e-9)
        self.assertTrue(all(-1e-12<=x.reported_q_coverage<=x.probability_mass+1e-12 for x in result.depth))
        self.assertTrue(all(x.histories>=1 for x in result.depth))
        return result

    def test_perfect_complementarity_root_underread(self):
        sc=PublicScene((PublicSource('A',1.,.045),PublicSource('B',1.,.045)))
        r=self.assert_identity(sc,OneStepUnderreader())
        self.assertAlmostEqual(r.policy_value,.3)
        self.assertAlmostEqual(r.optimal_value,.91)
        self.assertAlmostEqual(r.root_one_step_gain,.61)
        self.assertGreater(r.depth[0].signed_contribution,.60)

    def test_weak_expensive_overread(self):
        sc=PublicScene((PublicSource('A',.55,.16),PublicSource('B',.55,.16)))
        r=self.assert_identity(sc,CostBlindOverreader(),'joint_mask')
        self.assertAlmostEqual(r.total_regret,.32)
        self.assertEqual(r.root_optimal_action,'EXIT(UNKNOWN)')
        self.assertGreater(r.depth[0].signed_contribution,.31)

    def test_root_zero_gain_but_deeper_regret(self):
        sc=PublicScene((PublicSource('A',.9,.015),PublicSource('B',.7,.16),PublicSource('B',.9,.045)))
        r=self.assert_identity(sc,CostBlindOverreader(),'joint_mask')
        self.assertAlmostEqual(r.policy_value,.42,places=9)
        self.assertAlmostEqual(r.optimal_value,.58,places=9)
        self.assertAlmostEqual(r.root_one_step_gain,0.,places=9)
        self.assertAlmostEqual(r.depth[0].signed_contribution,0.,places=9)
        self.assertTrue(any(abs(x.signed_contribution)>1e-5 for x in r.depth[1:]))
        self.assertAlmostEqual(r.total_regret,.16,places=9)

    def test_all_a_guard(self):
        sc=PublicScene(tuple(PublicSource('A',.8,.045) for _ in range(4)))
        r=self.assert_identity(sc,CostBlindOverreader())
        self.assertAlmostEqual(r.total_regret,0.)
        self.assertEqual(r.root_optimal_action,'EXIT(UNKNOWN)')
        self.assertEqual(len(r.depth),1)

    def test_no_budget(self):
        sc=PublicScene((PublicSource('A',.9,.02),),max_reads=0)
        r=self.assert_identity(sc,FrozenExit())
        self.assertEqual(r.root_policy_action,'EXIT(UNKNOWN)')
        self.assertAlmostEqual(r.total_regret,0.)

    def test_weak_exit_matches_optimal(self):
        sc=PublicScene((PublicSource('A',.51,.16),PublicSource('B',.51,.16)))
        r=self.assert_identity(sc,FrozenExit())
        self.assertAlmostEqual(r.total_regret,0.)

    def test_midtrajectory_read_cost_is_not_sunk(self):
        sc=PublicScene((PublicSource('A',1.,.09),PublicSource('B',1.,.07)))
        r=self.assert_identity(sc,FrozenExit(),trace=EvidenceTrace(((0,1),)))
        self.assertAlmostEqual(r.policy_value,.3)
        self.assertAlmostEqual(r.optimal_value,.93)
        self.assertAlmostEqual(r.total_regret,.63)

    def test_signed_order_sensitive_midtrajectory(self):
        sc=PublicScene((PublicSource('A',.75,.015),PublicSource('B',.85,.045),PublicSource('A',.55,.10)))
        tr=EvidenceTrace(((1,-1),(0,1)))
        for policy in (OneStepUnderreader(),CostBlindOverreader()):
            for mode in ('post_guard','joint_mask'):
                with self.subTest(mode=mode,policy=type(policy).__name__):
                    self.assert_identity(sc,policy,mode,trace=tr)

    def test_zero_cost_perfect(self):
        sc=PublicScene((PublicSource('A',1.,0.),PublicSource('B',1.,0.)))
        self.assert_identity(sc,FrozenExit())

    def test_neutral_candidates(self):
        sc=PublicScene((PublicSource('N',.5,.01),PublicSource('A',.9,.03),PublicSource('B',.9,.04)))
        self.assert_identity(sc,CostBlindOverreader(),'joint_mask')

    def test_family_range_and_chronologies(self):
        cases=((.71,.81,.015,.045),(.87,.65,.05,.11),(.92,.91,.03,.07))
        for a,b,c1,c2 in cases:
            sc=PublicScene((PublicSource('A',a,c1),PublicSource('B',b,c2),PublicSource('N',.5,.08)))
            for policy in (OneStepUnderreader(),CostBlindOverreader(),FrozenExit()):
                for mode in ('post_guard','joint_mask'):
                    self.assert_identity(sc,policy,mode)

    def test_source_bound(self):
        sc=PublicScene(tuple(PublicSource('A',.8,.01) for _ in range(7)))
        with self.assertRaisesRegex(ValueError,'six sources'):
            decompose_regret(sc,EvidenceTrace(),FrozenExit())

    def test_state_budget(self):
        sc=PublicScene((PublicSource('A',.85,.01),PublicSource('B',.91,.01)))
        with self.assertRaisesRegex(RuntimeError,'budget'):
            decompose_regret(sc,EvidenceTrace(),OneStepUnderreader(),max_nodes=1)

    def test_invalid_budget(self):
        sc=PublicScene((PublicSource('A',.85,.01),PublicSource('B',.91,.01)))
        for n in (0,20001,1.5,True):
            with self.assertRaises(ValueError):decompose_regret(sc,EvidenceTrace(),FrozenExit(),max_nodes=n)

    def test_nonfinite_or_invalid_input(self):
        sc=PublicScene((PublicSource('A',.8,.03),PublicSource('B',.8,.03)))
        with self.assertRaises(ValueError):decompose_regret(sc,EvidenceTrace(((0,1),(0,-1))),FrozenExit())
        with self.assertRaises(ValueError):decompose_regret(sc,EvidenceTrace(),FrozenExit(),mode='broken')

    def test_score_mutation_detected(self):
        sc=PublicScene((PublicSource('A',.8,.03),PublicSource('B',.8,.03)))
        with self.assertRaisesRegex(ValueError,'score changed'):
            decompose_regret(sc,EvidenceTrace(),TamperRoot())

    def test_illegal_read_ceiling(self):
        sc=PublicScene((PublicSource('A',.8,.03),PublicSource('B',.8,.03)),max_reads=0)
        with self.assertRaises(ValueError):decompose_regret(sc,EvidenceTrace(),IllegalBudget())

if __name__=='__main__':unittest.main()
