"""Independent chronological-state adversarial tests (not frozen R20L parity)."""
import unittest
from dataclasses import FrozenInstanceError
from src.voi_reference import PublicScene, PublicSource, posterior
from src.rollout_audit import HiddenWorld, Scores
from src.trace_bridge import EvidenceTrace, execute_ordered, audit_ordered_episode


def sc(cost=.01,budget=4):
    return PublicScene((PublicSource('A',.9,cost),
                        PublicSource('B',.9,cost),
                        PublicSource('A',.9,cost)),budget)

class OrderSensitive:
    def score(self,scene,trace):
        used={i for i,_ in trace.events}
        q=.4 if not trace.events or trace.events[-1][0]==0 else .1
        return Scores(tuple((i,q) for i in range(len(scene.sources)) if i not in used),.3,'EXIT(UNKNOWN)')

class OneRead:
    def score(self,scene,trace):
        used={i for i,_ in trace.events}
        return Scores(tuple((i,.4 if not trace.events and i==0 else .1)
                            for i in range(len(scene.sources)) if i not in used),.3,'EXIT(UNKNOWN)')

class IllegalExit:
    def score(self,scene,trace):
        return Scores((),1.,'EXIT(-1)')

class Tests(unittest.TestCase):
    def test_bayesian_equivalence_not_recurrent_equivalence(self):
        s=sc()
        a=EvidenceTrace(((0,1),(1,-1)))
        b=EvidenceTrace(((1,-1),(0,1)))
        self.assertNotEqual(a.events,b.events)
        self.assertEqual(a.bayesian_state(s),b.bayesian_state(s))
        self.assertEqual(posterior(s,a.bayesian_state(s)),posterior(s,b.bayesian_state(s)))
    def test_policy_can_use_chronology(self):
        s=sc()
        w=HiddenWorld(1,-1,(1,-1,1))
        r1,t1=execute_ordered(s,w,EvidenceTrace(((1,-1),(0,1))),OrderSensitive())
        r2,t2=execute_ordered(s,w,EvidenceTrace(((0,1),(1,-1))),OrderSensitive())
        self.assertEqual(t1[0],'READ(2)')
        self.assertEqual(t2[0],'EXIT(UNKNOWN)')
        self.assertAlmostEqual(r1,.29)
        self.assertAlmostEqual(r2,.30)
    def test_repeated_index_rejected(self):
        with self.assertRaises(ValueError): EvidenceTrace(((0,1),(0,-1))).validate(sc())
    def test_invalid_observations_rejected(self):
        for index,sign in ((-1,1),(3,1),(True,1),(0,0),(0,True)):
            with self.subTest(index=index,sign=sign),self.assertRaises(ValueError):
                EvidenceTrace(((index,sign),)).validate(sc())
    def test_frozen_observation_trace(self):
        with self.assertRaises(FrozenInstanceError): EvidenceTrace().events=((0,1),)
    def test_no_unread_data_in_public_events(self):
        s=sc()
        t=EvidenceTrace(((0,-1),))
        self.assertEqual(t.public_events(s),((0,'A',.9,.01,-1),))
        self.assertFalse(hasattr(t,'hidden_world'))
        self.assertFalse(hasattr(t,'true_a'))
    def test_current_state_sunk_cost_does_not_repeat(self):
        s=sc(cost=.11)
        w=HiddenWorld(1,-1,(1,-1,1))
        r,t=execute_ordered(s,w,EvidenceTrace(((1,-1),)),OneRead(),forced_first='READ(0)')
        self.assertEqual(t,('READ(0)','EXIT(UNKNOWN)'))
        self.assertAlmostEqual(r,.19)
    def test_illegal_signed_exit(self):
        with self.assertRaises(ValueError):execute_ordered(sc(),HiddenWorld(1,1,(1,1,1)),EvidenceTrace(),IllegalExit())
    def test_hard_read_depth(self):
        s=sc(budget=1)
        with self.assertRaises(ValueError):
            execute_ordered(s,HiddenWorld(1,1,(1,1,1)),EvidenceTrace(((0,1),)),OneRead(),forced_first='READ(1)')
    def test_actual_prefix_depth_audit(self):
        s=sc()
        w=HiddenWorld(1,-1,(1,-1,1))
        rows=audit_ordered_episode(s,w,OneRead(),family='test',train_seed=11,episode_id=4,arm='fixture')
        self.assertEqual({x.depth for x in rows},{0,1})
        self.assertEqual({x.episode_id for x in rows},{4})
        self.assertTrue(all(x.oracle_read_value is None for x in rows))
    def test_candidate_limit_fails_closed(self):
        with self.assertRaises(RuntimeError):
            audit_ordered_episode(sc(),HiddenWorld(1,-1,(1,-1,1)),OneRead(),family='test',train_seed=11,episode_id=4,arm='fixture',max_candidate_evaluations=1)
    def test_episode_reset(self):
        s=sc()
        w=HiddenWorld(1,-1,(1,-1,1))
        p=OneRead()
        a=audit_ordered_episode(s,w,p,family='test',train_seed=11,episode_id=4,arm='fixture')
        b=audit_ordered_episode(s,w,p,family='test',train_seed=11,episode_id=5,arm='fixture')
        self.assertEqual([(x.depth,x.predicted_read_value) for x in a],[(x.depth,x.predicted_read_value) for x in b])

if __name__=='__main__':unittest.main()
