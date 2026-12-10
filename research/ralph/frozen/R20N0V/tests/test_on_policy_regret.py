"""Independent adversarial gates for the complementary exact performance identity."""
from __future__ import annotations
import unittest
from src.on_policy_regret import decompose_on_policy
from src.regret_flow import decompose_regret
from src.exact_policy_value import evaluate_frozen_policy
from src.voi_reference import PublicScene,PublicSource,ExactVOI
from src.trace_bridge import EvidenceTrace
from src.diagnostic_fixtures import OneStepUnderreader,CostBlindOverreader
from src.rollout_audit import Scores

class Unknown:
    def score(self,scene,trace):return Scores((),.3,'EXIT(UNKNOWN)')

class ChronologySensitive:
    def score(self,scene,trace):
        reads=tuple(i for i,_ in trace.events)
        unused=tuple(i for i in range(len(scene.sources)) if i not in reads)
        if reads and reads[0]!=0:
            return Scores((),.3,'EXIT(UNKNOWN)')
        return Scores(tuple((i,.8-i*.1) for i in unused) if len(reads)<scene.max_reads else (),.3,'EXIT(UNKNOWN)')

class BadBudget:
    def score(self,scene,trace):return Scores(((0,1.0),),.3,'EXIT(UNKNOWN)')

class MutatingScores:
    def __init__(self):self.n=0
    def score(self,scene,trace):
        self.n+=1
        return Scores((),.30+self.n/1000.,'EXIT(UNKNOWN)')

class Tests(unittest.TestCase):
    def check(self,scene,policy,mode='post_guard',trace=EvidenceTrace()):
        x=decompose_on_policy(scene,trace,policy,mode=mode)
        y=decompose_regret(scene,trace,policy,mode=mode)
        z=ExactVOI(scene).solve(trace.bayesian_state(scene))
        v=evaluate_frozen_policy(scene,trace,policy,mode=mode)
        self.assertAlmostEqual(x.policy_value,v.policy_value,places=9)
        self.assertAlmostEqual(x.optimal_value,z.value,places=9)
        self.assertAlmostEqual(x.total_regret,y.total_regret,places=9)
        self.assertAlmostEqual(sum(d.regret for d in x.depths),x.total_regret,places=9)
        self.assertAlmostEqual(x.tail_reach_mass,1,places=9)
        self.assertLess(abs(x.identity_error),2e-9)
        self.assertTrue(all(d.regret>=-1e-10 for d in x.depths))
        self.assertTrue(all(d.wrong_action_mass<=d.reach_mass+1e-10 for d in x.depths))
        self.assertTrue(all(d.premature_exit_mass+d.overread_mass<=d.wrong_action_mass+1e-10 for d in x.depths))
        return x,y
    def test_perfect_complementary_underread(self):
        x,_=self.check(PublicScene((PublicSource('A',1,.045),PublicSource('B',1,.045))),OneStepUnderreader())
        self.assertAlmostEqual(x.total_regret,.61)
        self.assertAlmostEqual(x.depths[0].premature_exit_mass,1.)
    def test_costly_overread_at_each_read(self):
        x,y=self.check(PublicScene((PublicSource('A',.55,.16),PublicSource('B',.55,.16))),CostBlindOverreader(),'joint_mask')
        self.assertAlmostEqual(x.total_regret,.32)
        self.assertAlmostEqual(x.depths[0].regret,.16)
        self.assertAlmostEqual(x.depths[1].regret,.16)
        self.assertAlmostEqual(y.depth[0].signed_contribution,.32)
    def test_exact_attribution_depth_differs(self):
        sc=PublicScene((PublicSource('A',.9,.015),PublicSource('B',.7,.16),PublicSource('B',.9,.045)))
        x,y=self.check(sc,CostBlindOverreader(),'joint_mask')
        self.assertAlmostEqual(x.total_regret,.16)
        self.assertAlmostEqual(sum(d.regret for d in x.depths if d.depth==1),.16)
        self.assertAlmostEqual(sum(d.signed_contribution for d in y.depth if d.depth==2),.16)
        self.assertAlmostEqual(x.depths[0].regret,0.)
    def test_already_abstained_all_a(self):
        x,_=self.check(PublicScene(tuple(PublicSource('A',.8,.045) for _ in range(4))),CostBlindOverreader())
        self.assertEqual(len(x.depths),1);self.assertEqual(x.total_regret,0)
    def test_zero_budget(self):
        x,_=self.check(PublicScene((PublicSource('A',.8,.03),),max_reads=0),Unknown())
        self.assertEqual(x.total_regret,0)
    def test_true_optimal_weak_exit(self):
        x,_=self.check(PublicScene((PublicSource('A',.51,.16),PublicSource('B',.51,.16))),Unknown())
        self.assertAlmostEqual(x.total_regret,0)
    def test_varied_costs_reliabilities(self):
        for a,b,c in ((.6,.7,.04),(.93,.88,.07),(.72,.85,.015),(.99,.51,.09)):
            with self.subTest(a=a,b=b,c=c):
                scene=PublicScene((PublicSource('A',a,c),PublicSource('B',b,c),PublicSource('N',.5,.03)))
                for pol in (Unknown(),CostBlindOverreader(),OneStepUnderreader()):
                    for mode in ('post_guard','joint_mask'):self.check(scene,pol,mode)
    def test_read_order_sensitive(self):
        sc=PublicScene((PublicSource('A',.92,.03),PublicSource('B',.85,.04),PublicSource('A',.75,.06)))
        for tr in (EvidenceTrace(((1,-1),(0,1))),EvidenceTrace(((0,1),(1,-1)))):
            self.check(sc,ChronologySensitive(),trace=tr)
    def test_intermediate_sunk_cost_accounting(self):
        sc=PublicScene((PublicSource('A',1,.08),PublicSource('B',1,.07)))
        r,_=self.check(sc,Unknown(),trace=EvidenceTrace(((0,1),)))
        self.assertAlmostEqual(r.total_regret,.63)
    def test_neutral_evidence(self):
        sc=PublicScene((PublicSource('N',.5,.02),PublicSource('A',.9,.04),PublicSource('B',.9,.03)))
        self.check(sc,CostBlindOverreader(),'joint_mask')
    def test_zero_cost_perfect(self):
        sc=PublicScene((PublicSource('A',1,0),PublicSource('B',1,0)))
        self.check(sc,OneStepUnderreader())
    def test_six_source_bound(self):
        sc=PublicScene(tuple(PublicSource('A',.8,.02) for _ in range(7)))
        with self.assertRaisesRegex(ValueError,'six sources'):
            decompose_on_policy(sc,EvidenceTrace(),Unknown())
    def test_invalid_budget(self):
        sc=PublicScene((PublicSource('A',.8,.02),PublicSource('B',.8,.02)))
        for x in (0,20001,True,1.1):
            with self.assertRaises(ValueError):decompose_on_policy(sc,EvidenceTrace(),Unknown(),max_nodes=x)
    def test_budget_fail_closed(self):
        sc=PublicScene((PublicSource('A',1,.02),PublicSource('B',1,.02)))
        with self.assertRaisesRegex(RuntimeError,'budget'):
            decompose_on_policy(sc,EvidenceTrace(),CostBlindOverreader(),mode='joint_mask',max_nodes=1)
    def test_invalid_mode(self):
        sc=PublicScene((PublicSource('A',1,.02),PublicSource('B',1,.02)))
        with self.assertRaises(ValueError):decompose_on_policy(sc,EvidenceTrace(),Unknown(),mode='oracle')
    def test_duplicate_read_rejected(self):
        sc=PublicScene((PublicSource('A',1,.02),PublicSource('B',1,.02)))
        with self.assertRaises(ValueError):decompose_on_policy(sc,EvidenceTrace(((0,1),(0,-1))),Unknown())
    def test_noncompliant_final_read_rejected(self):
        sc=PublicScene((PublicSource('A',1,.02),PublicSource('B',1,.02)),max_reads=0)
        with self.assertRaises(ValueError):decompose_on_policy(sc,EvidenceTrace(),BadBudget())
    def test_mutating_scorer_rejected(self):
        sc=PublicScene((PublicSource('A',.8,.02),PublicSource('B',.8,.02)))
        with self.assertRaisesRegex(ValueError,'score changed'):
            decompose_on_policy(sc,EvidenceTrace(),MutatingScores())

if __name__=='__main__':unittest.main()
