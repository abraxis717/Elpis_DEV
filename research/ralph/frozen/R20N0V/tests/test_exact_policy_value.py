"""Independent finite-world enumerator and adversarial tests for exact V^pi."""
from __future__ import annotations
import itertools
import math
import unittest
from src.voi_reference import PublicSource, PublicScene, PublicState, ExactVOI, posterior
from src.trace_bridge import EvidenceTrace, execute_ordered
from src.rollout_audit import HiddenWorld, Scores
from src.diagnostic_fixtures import OneStepUnderreader,CostBlindOverreader
from src.exact_policy_value import evaluate_frozen_policy, value_of_exit


def brute_conditional(scene,trace,policy,mode,force=None):
    """Independent enumerator: sum complete world likelihood, not posterior recursion."""
    weights=0.
    reward=0.
    for a,b in itertools.product((-1,1),repeat=2):
        for signs in itertools.product((-1,1),repeat=len(scene.sources)):
            prob=.25
            for i,(s,x) in enumerate(zip(scene.sources,signs)):
                if s.role=='N':
                    prob*=.5
                else:
                    truth=a if s.role=='A' else b
                    prob*=s.reliability if truth==x else 1-s.reliability
            if not prob:continue
            if any(signs[i]!=sign for i,sign in trace.events):continue
            world=HiddenWorld(a,b,signs)
            realized,_=execute_ordered(scene,world,trace,policy,forced_first=force,selection_mode=mode)
            weights+=prob
            reward+=prob*realized
    if weights==0:raise AssertionError('impossible conditioning evidence')
    return reward/weights


class OrderSensitiveTerminal:
    def score(self, scene, trace):
        roles={scene.sources[i].role for i,_ in trace.events}
        if {'A','B'}.issubset(roles):
            action = 'EXIT(+1)' if trace.events[0][0]==0 else 'EXIT(UNKNOWN)'
        else:action='EXIT(UNKNOWN)'
        return Scores((),.30,action)


class RootDriftingScore:
    def __init__(self):self.count=0
    def score(self,scene,trace):
        self.count+=1
        return Scores(tuple((i,1.+self.count*.001) for i in range(len(scene.sources)) if i not in dict(trace.events)),.30,'EXIT(UNKNOWN)')


class BadBudgetScore:
    def score(self,scene,trace):return Scores(((0,1.0),),.30,'EXIT(UNKNOWN)')


class TestFrozenPolicyExact(unittest.TestCase):
    def test_manual_strong_complementarity_missed(self):
        scene=PublicScene((PublicSource('A',1.,.045),PublicSource('B',1.,.045)))
        e=evaluate_frozen_policy(scene,EvidenceTrace(),OneStepUnderreader())
        self.assertEqual(e.policy_action,'EXIT(UNKNOWN)')
        self.assertAlmostEqual(e.policy_value,.30,places=12)
        self.assertAlmostEqual(dict(e.read_q)[0],.91,places=12)
        self.assertAlmostEqual(e.one_step_deviation_gain,.61,places=12)
        self.assertEqual(e.best_one_step_action,'READ(0)')
        self.assertAlmostEqual(ExactVOI(scene).solve().value,.91,places=12)

    def test_manual_weak_overread(self):
        scene=PublicScene((PublicSource('A',.55,.16),PublicSource('B',.55,.16)))
        e=evaluate_frozen_policy(scene,EvidenceTrace(),CostBlindOverreader(),mode='joint_mask')
        self.assertTrue(e.policy_action.startswith('READ('))
        self.assertGreater(e.one_step_deviation_gain,0)
        self.assertAlmostEqual(e.best_one_step_value,.30,places=10)

    def test_one_step_policy_improvement_cannot_repair_all_continuations(self):
        # An explicit example where local one-step improvement is a fixed point
        # of the policy-improvement operator, but Bayes V* remains higher.
        scene=PublicScene((PublicSource('A',.9,.015),
                           PublicSource('B',.7,.16),
                           PublicSource('B',.9,.045)))
        ex=evaluate_frozen_policy(scene,EvidenceTrace(),CostBlindOverreader(),mode='joint_mask')
        star=ExactVOI(scene).solve()
        self.assertAlmostEqual(ex.policy_value,.42,places=10)
        self.assertAlmostEqual(ex.best_one_step_value,.42,places=10)
        self.assertAlmostEqual(ex.one_step_deviation_gain,0.,places=10)
        self.assertAlmostEqual(star.value,.58,places=10)
        self.assertAlmostEqual(star.value-ex.best_one_step_value,.16,places=10)

    def test_zero_read_budget(self):
        scene=PublicScene((PublicSource('A',.8,.05),),max_reads=0)
        e=evaluate_frozen_policy(scene,EvidenceTrace(),OneStepUnderreader())
        self.assertEqual(e.read_q,())
        self.assertEqual(e.policy_action,'EXIT(UNKNOWN)')
        self.assertAlmostEqual(e.policy_value,.30)

    def test_all_a_guard_and_forced_read_is_unprofitable(self):
        scene=PublicScene(tuple(PublicSource('A',.8,.045) for _ in range(3)))
        e=evaluate_frozen_policy(scene,EvidenceTrace(),CostBlindOverreader(),mode='post_guard')
        self.assertEqual(e.policy_action,'EXIT(UNKNOWN)')
        self.assertAlmostEqual(e.policy_value,.30)
        self.assertEqual(len(e.read_q),3)
        self.assertTrue(all(q<.30 for _,q in e.read_q))

    def test_world_enumeration_vs_posterior_recursion(self):
        cases=(
          (PublicScene((PublicSource('A',.80,.015),PublicSource('B',.95,.045))),OneStepUnderreader()),
          (PublicScene((PublicSource('A',.75,.03),PublicSource('B',.85,.08))),CostBlindOverreader()),
          (PublicScene((PublicSource('A',.83,.05),PublicSource('B',.77,.11),PublicSource('N',.5,.07))),CostBlindOverreader()),
          (PublicScene((PublicSource('A',.72,.015),PublicSource('B',.86,.10),PublicSource('B',.56,.04))),OneStepUnderreader()),
        )
        for scene,policy in cases:
            for mode in ('post_guard','joint_mask'):
                with self.subTest(n=len(scene.sources),policy=type(policy).__name__,mode=mode):
                    trace=EvidenceTrace()
                    ex=evaluate_frozen_policy(scene,trace,policy,mode=mode)
                    self.assertAlmostEqual(ex.policy_value,brute_conditional(scene,trace,policy,mode),places=10)
                    for i,q in ex.read_q:
                        self.assertAlmostEqual(q,brute_conditional(scene,trace,policy,mode,force=f'READ({i})'),places=10)

    def test_conditional_observed_replay(self):
        scene=PublicScene((PublicSource('A',.72,.015),PublicSource('B',.86,.10),PublicSource('B',.56,.04)))
        trace=EvidenceTrace(((1,-1),(0,+1)))
        for p in (OneStepUnderreader(),CostBlindOverreader()):
            for mode in ('post_guard','joint_mask'):
                e=evaluate_frozen_policy(scene,trace,p,mode=mode)
                self.assertAlmostEqual(e.policy_value,brute_conditional(scene,trace,p,mode),places=10)
                for i,q in e.read_q:
                    self.assertAlmostEqual(q,brute_conditional(scene,trace,p,mode,force=f'READ({i})'),places=10)

    def test_order_not_sorted(self):
        scene=PublicScene((PublicSource('A',.90,.04),PublicSource('B',.90,.04)))
        first=EvidenceTrace(((0,+1),(1,+1)))
        swapped=EvidenceTrace(((1,+1),(0,+1)))
        self.assertEqual(first.bayesian_state(scene),swapped.bayesian_state(scene))
        a=evaluate_frozen_policy(scene,first,OrderSensitiveTerminal())
        b=evaluate_frozen_policy(scene,swapped,OrderSensitiveTerminal())
        self.assertAlmostEqual(a.policy_value,.64,places=10)
        self.assertAlmostEqual(b.policy_value,.3,places=10)
        self.assertGreater(a.policy_value,b.policy_value)

    def test_read_cost_not_double_counted(self):
        scene=PublicScene((PublicSource('A',1.,.09),PublicSource('B',1.,.07)))
        trace=EvidenceTrace(((0,+1),))
        e=evaluate_frozen_policy(scene,trace,OneStepUnderreader())
        self.assertAlmostEqual(dict(e.read_q)[1],.93,places=10)
        self.assertAlmostEqual(e.policy_value,.93,places=10)

    def test_unqualified_exact_on_impossible_sign(self):
        scene=PublicScene((PublicSource('A',1.,.05),PublicSource('A',1.,.05),PublicSource('B',1.,.05)))
        trace=EvidenceTrace(((0,+1),(1,-1)))
        with self.assertRaises(ValueError):evaluate_frozen_policy(scene,trace,OneStepUnderreader())

    def test_budget_and_bad_inputs(self):
        scene=PublicScene((PublicSource('A',.8,.05),PublicSource('B',.8,.05)))
        for budget in (0,-1,100001,1.3,True):
            with self.subTest(budget=budget),self.assertRaises(ValueError):
                evaluate_frozen_policy(scene,EvidenceTrace(),OneStepUnderreader(),max_nodes=budget)
        with self.assertRaises(ValueError):evaluate_frozen_policy(scene,EvidenceTrace(),OneStepUnderreader(),mode='bad')
        with self.assertRaises(RuntimeError):evaluate_frozen_policy(scene,EvidenceTrace(),OneStepUnderreader(),max_nodes=1)
        with self.assertRaises(ValueError):evaluate_frozen_policy(scene,EvidenceTrace(),RootDriftingScore())

    def test_score_budget_exhaustion_rejected(self):
        scene=PublicScene((PublicSource('A',.75,.05),),max_reads=0)
        with self.assertRaises(ValueError):evaluate_frozen_policy(scene,EvidenceTrace(),BadBudgetScore())

    def test_terminal_validation(self):
        scene=PublicScene((PublicSource('A',.9,.05),PublicSource('B',.9,.05)))
        with self.assertRaises(ValueError):value_of_exit(scene,EvidenceTrace(),'EXIT(+1)')
        with self.assertRaises(ValueError):value_of_exit(scene,EvidenceTrace(),'EXIT(OOPS)')


if __name__=='__main__':unittest.main()
