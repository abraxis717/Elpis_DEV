import random
import unittest
from src.voi_reference import PublicScene,PublicSource,PublicState,ExactVOI
from src.rollout_audit import (HiddenWorld,Scores,sample_world,choose,execute,
    terminal_reward,audit_one_episode)


def scene(*xs, budget=4):
    return PublicScene(tuple(PublicSource(*x) for x in xs), budget)


class UnknownPolicy:
    def score(self, scene, state):
        read=tuple((i,-.01) for i in range(len(scene.sources)) if i not in {j for j,_ in state.observations})
        return Scores(read,.3,'EXIT(UNKNOWN)')


class AggressivePolicy:
    def score(self, scene,state):
        read=tuple((i,2.0) for i in range(len(scene.sources)) if i not in {j for j,_ in state.observations})
        return Scores(read,.3,'EXIT(UNKNOWN)')


class OraclePolicy:
    # OFFLINE reference only, NEVER used as the RALPH production policy.
    def score(self,scene,state):
        d=ExactVOI(scene).solve(state)
        return Scores(d.read_q,d.exit_value,d.exit_choice)


class MaliciousTerminal:
    def score(self,scene,state):
        return Scores((),1,'EXIT(+1)')


class RolloutTests(unittest.TestCase):
    def test_sample_world_shape(self):
        sc=scene(('A',.8,.01),('B',.6,.01),('N',.9,.01))
        w=sample_world(sc,random.Random(4))
        w.validate(sc)
        self.assertEqual(len(w.signs),3)
    def test_unknown_reward(self):
        sc=scene(('A',.8,.01),('B',.8,.01))
        w=HiddenWorld(1,-1,(1,-1))
        reward,trace=execute(sc,w,PublicState(),UnknownPolicy())
        self.assertEqual(reward,.3)
        self.assertEqual(trace,('EXIT(UNKNOWN)',))
    def test_terminal_support_enforced(self):
        sc=scene(('A',.8,.01),('B',.8,.01))
        w=HiddenWorld(1,-1,(1,-1))
        with self.assertRaises(ValueError):
            execute(sc,w,PublicState(),MaliciousTerminal())
    def test_terminal_ground_truth(self):
        sc=scene(('A',.8,.01),('B',.8,.01))
        w=HiddenWorld(1,-1,(1,-1))
        st=PublicState(((0,1),(1,-1)))
        self.assertEqual(terminal_reward(sc,w,st,'EXIT(-1)'),1)
        self.assertEqual(terminal_reward(sc,w,st,'EXIT(+1)'),-1)
    def test_post_guard_no_rerank(self):
        sc=scene(('A',.8,.01),('B',.8,.01),('N',.8,.01),budget=2)
        scores=Scores(((0,.5),(1,.8),(2,1.0)),.3,'EXIT(UNKNOWN)')
        self.assertEqual(choose(sc,PublicState(),scores,mode='post_guard'),'EXIT(UNKNOWN)')
        self.assertEqual(choose(sc,PublicState(),scores,mode='joint_mask'),'READ(1)')
    def test_cost_is_future_only(self):
        sc=scene(('A',.95,.2),('B',.95,.01))
        w=HiddenWorld(1,1,(1,1))
        state=PublicState(((0,1),))
        realized,trace=execute(sc,w,state,OraclePolicy())
        self.assertAlmostEqual(realized,.99)
        self.assertEqual(trace[0],'READ(1)')
    def test_weak_guard_abstains(self):
        sc=scene(('A',.9,.01),('A',.9,.01))
        w=HiddenWorld(1,1,(1,1))
        r,_=execute(sc,w,PublicState(),AggressivePolicy())
        self.assertAlmostEqual(r,.3)
    def test_candidate_paired_rows_are_clustered(self):
        sc=scene(('A',.9,.01),('B',.9,.01),('N',.7,.01))
        w=HiddenWorld(1,1,(1,1,1))
        rows=audit_one_episode(sc,w,UnknownPolicy(),family='fixture',train_seed=11,episode_id=5,arm='fake')
        self.assertEqual(len(rows),3)
        self.assertEqual({r.episode_id for r in rows},{5})
        self.assertEqual({r.depth for r in rows},{0})
    def test_overread_negative_return(self):
        sc=scene(('A',.6,.3),('B',.6,.3))
        w=HiddenWorld(1,1,(1,1))
        r,_=execute(sc,w,PublicState(),AggressivePolicy())
        self.assertLess(r,.3)
    def test_private_world_not_given_to_policy(self):
        sc=scene(('A',.9,.01),('B',.9,.01))
        self.assertFalse(hasattr(sc,'true_a'))
        self.assertFalse(hasattr(PublicState(),'signs'))
    def test_forced_action_cost(self):
        sc=scene(('A',.9,.12),('B',.9,.11))
        w=HiddenWorld(1,1,(1,1))
        r,trace=execute(sc,w,PublicState(),UnknownPolicy(),forced_first='READ(0)')
        self.assertEqual(trace,('READ(0)','EXIT(UNKNOWN)'))
        self.assertAlmostEqual(r,.18)
    def test_forced_illegal_read_rejected(self):
        sc=scene(('A',.9,.12),('B',.9,.11))
        w=HiddenWorld(1,1,(1,1))
        st=PublicState(((0,1),))
        with self.assertRaises(ValueError):
            execute(sc,w,st,UnknownPolicy(),forced_first='READ(0)')
    def test_max_candidate_evals_enforced(self):
        sc=scene(('A',.9,.01),('B',.9,.01),('A',.9,.01))
        w=HiddenWorld(1,1,(1,1,1))
        with self.assertRaises(RuntimeError):
            audit_one_episode(sc,w,UnknownPolicy(),family='f',train_seed=1,episode_id=0,arm='x',max_candidate_evaluations=2)
    def test_true_expected_rollout_toy(self):
        sc=scene(('A',.95,.045),('B',.95,.045))
        rng=random.Random(7544)
        values=[]
        oracle=OraclePolicy()
        for _ in range(1000):
            w=sample_world(sc,rng)
            realized,_=execute(sc,w,PublicState(),oracle)
            values.append(realized)
        self.assertAlmostEqual(sum(values)/len(values),ExactVOI(sc).solve().value,delta=.08)

if __name__=='__main__':unittest.main()
