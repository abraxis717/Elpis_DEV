"""R20N0AF nonprospective tests, never invoke registered scene_for() banks."""
from __future__ import annotations
import itertools
import math
import unittest
from functools import lru_cache
from unittest.mock import patch
import n0ae_correlated_reference as c2
import n0af_c2a_misspecification_audit as af
from src.voi_reference import PublicState,ExactVOI,expected_terminal


def fixture(p=(.25,),acc=.95,cost=.03,groups=None,roles=None):
    roles=roles or ('A','B','A','B','A','B','A','B')
    groups=groups or ((0,)*8)
    return c2.Scene(tuple(c2.Source(role,acc,cost,group) for role,group in zip(roles,groups)),p,4)


class C2APairedValueTests(unittest.TestCase):
    def test_finite_normalized_pair_branch_weights(self):
        for scene in (fixture(),fixture((0.,)),fixture((.45,.25),groups=(0,1,0,1,0,1,0,1))):
            branches=list(af.initial_pair_distribution(scene))
            self.assertAlmostEqual(sum(w for _,w in branches),1.,delta=1e-12)
            self.assertEqual(len({s.observations for s,_ in branches}),len(branches))
            self.assertTrue(all(w>0 for _,w in branches))

    def test_independent_manual_pair_joint_distribution(self):
        scene=fixture((.2,),acc=1.,cost=0.)
        observed={state.observations:weight for state,weight in af.initial_pair_distribution(scene)}
        for a_sign,b_sign in itertools.product((-1,1),repeat=2):
            # Independent model enumeration of the generative process.
            prob=0.
            for truth_a,truth_b,flip in itertools.product((-1,1),repeat=3):
                flip_weight=.2 if flip==-1 else .8
                if a_sign==truth_a*flip and b_sign==truth_b*flip:
                    prob+=.25*flip_weight
            self.assertAlmostEqual(observed[((0,a_sign),(1,b_sign))],prob,delta=1e-12)

    def test_crossrole_perfect_shared_flip_gives_undistorted_y(self):
        sc=fixture((.3,),acc=1.,cost=.07)
        st=c2.State(((0,1),(1,1)))
        self.assertAlmostEqual(c2.mean_y(sc,st),1.)
        old=af.blind_scene(sc)
        self.assertLess(expected_terminal(old,PublicState(st.observations))[0],.31)
        self.assertEqual(c2.terminal(sc,st)[1],'EXIT(+1)')
        self.assertEqual(af.c2_exit_value(sc,st,'EXIT(+1)'),1.)
        self.assertEqual(af.c2_exit_value(sc,st,'EXIT(-1)'),-1.)

    def test_zero_flip_posterior_and_policy_value_parity(self):
        for sc in (fixture((0.,),acc=.85),
                   fixture((0.,0.),acc=.75,groups=(0,1,0,1,0,1,0,1))):
            rs=af.audit_scene(sc)
            self.assertAlmostEqual(rs['values']['grouped_exact'],rs['values']['marginal_naive'],delta=1e-9)
            self.assertAlmostEqual(rs['values']['marginal_true_exit'],rs['values']['marginal_naive'],delta=1e-9)
            self.assertAlmostEqual(rs['terminal_calibration_regret'],0.,delta=1e-9)

    def test_true_c2_oracle_dominates_every_policy(self):
        for sc in (fixture(),fixture((.35,),acc=1.,cost=.04),
                   fixture((.2,.35),acc=.8,groups=(0,1,0,1,0,1,0,1))):
            rs=af.audit_scene(sc)
            oracle=rs['values']['grouped_exact']
            self.assertTrue(all(oracle+af.EPS>=v for v in rs['values'].values()))
            self.assertGreaterEqual(rs['terminal_calibration_regret'],-af.EPS)
            self.assertGreaterEqual(rs['acquisition_regret'],-af.EPS)

    def test_decisions_repeat_deterministically(self):
        sc=fixture((.2,.4),groups=(0,0,1,1,0,0,1,1))
        a=af.audit_scene(sc)
        b=af.audit_scene(sc)
        self.assertEqual(a,b)

    def test_policy_horizon_and_action_feasibility(self):
        sc=fixture()
        st=c2.State(((0,1),(1,-1)))
        for arm in af.ARMS:
            v,act,count=af.evaluate_policy(sc,st,arm)
            self.assertTrue(math.isfinite(v) and count<=500)
            self.assertTrue(act.startswith('EXIT(') or act.startswith('READ('))
            if act.startswith('READ('):self.assertTrue(c2.feasible(sc,st,int(act[5:-1])))

    def test_marginal_metadata_does_not_expose_correlation(self):
        sc=fixture((.3,.1),groups=(0,0,1,1,0,0,1,1))
        old=af.blind_scene(sc)
        self.assertFalse(hasattr(old.sources[0],'group'))
        self.assertFalse(hasattr(old,'flip_probabilities'))
        self.assertAlmostEqual(old.sources[0].reliability,(.7*.95+.3*.05))

    def test_negative_mutation_independent_baseline_must_be_distinct(self):
        sc=fixture((.3,),acc=1.,cost=.10)
        orig=af.blind_scene(sc)
        with patch.object(af,'blind_scene',return_value=af.blind_scene(fixture((0.,),acc=1.,cost=.10))):
            wrong=af.blind_scene(sc)
        self.assertGreater(abs(orig.sources[0].reliability-wrong.sources[0].reliability),.2)
        # This test detects a mutant that passes conditional accuracy, not true marginal accuracy.

    def test_invalid_input_and_bank_key_rejected(self):
        for args in ((123,'crossrole_shared',0),(af.STREAMS[0],'unknown',0),
                     (af.STREAMS[0],af.TARGETS[0],-1),(af.STREAMS[0],af.TARGETS[0],af.PER_FAMILY)):
            with self.assertRaises(ValueError):af.seed_for(*args)
        sc=fixture()
        with self.assertRaises(AssertionError):af.c2_exit_value(sc,c2.State(),'EXIT(+1)')
        with self.assertRaises(AssertionError):af.c2_exit_value(sc,c2.State(),'WRONG')

    def test_independent_latent_world_path_score(self):
        """Actual outcome scoring independent of c2 posterior/predictive helpers."""
        sc=fixture((.23,.17),acc=.81,cost=.037,groups=(0,1,0,1,0,1,0,1))
        st=c2.State(((0,1),(1,-1)))
        old=af.blind_scene(sc)
        def likelihood(world,idx,sign):
            aa,bb,flips=world
            src=sc.sources[idx]
            if src.role=='N':return .5
            truth=aa if src.role=='A' else bb
            return src.intrinsic_accuracy if sign==truth*flips[src.group] else 1-src.intrinsic_accuracy
        def action_at(obs,arm):
            state=c2.State(obs)
            if arm in ('marginal_naive','marginal_true_exit'):
                return ExactVOI(old,20000).solve(PublicState(obs)).choice
            if arm=='grouped_myopic':return af.one_step_grouped(sc,state)
            return c2.exact_plan(sc,state).action
        for arm in af.ARMS:
            numerator=denominator=0.
            for aa,bb in itertools.product((-1,1),repeat=2):
                for flips in itertools.product((-1,1),repeat=2):
                    prior=.25
                    for flip,p in zip(flips,sc.flip_probabilities):
                        prior*=p if flip==-1 else 1-p
                    world=(aa,bb,flips)
                    branch=prior
                    for idx,sgn in st.observations:branch*=likelihood(world,idx,sgn)
                    denominator+=branch
                    if branch==0:continue
                    def path_value(obs):
                        act=action_at(obs,arm)
                        if act.startswith('EXIT('):
                            if arm=='marginal_true_exit':act=c2.terminal(sc,c2.State(obs))[1]
                            if act=='EXIT(UNKNOWN)':return .30
                            guess=1 if act=='EXIT(+1)' else -1
                            return guess*aa*bb
                        idx=int(act[5:-1]);value=-sc.sources[idx].cost
                        for sign in (-1,1):
                            probability=likelihood(world,idx,sign)
                            if probability>0:value+=probability*path_value(tuple(sorted((*obs,(idx,sign)))))
                        return value
                    numerator+=branch*path_value(st.observations)
            manual=numerator/denominator
            computed=af.evaluate_policy(sc,st,arm)[0]
            self.assertAlmostEqual(manual,computed,delta=1e-10,msg=arm)

    def test_no_learned_state_or_weights(self):
        self.assertFalse(hasattr(af,'torch'))
        self.assertFalse(hasattr(af,'reconstruct_ensemble'))
        self.assertEqual(af.ARMS,('grouped_exact','marginal_naive','marginal_true_exit','grouped_myopic'))
        self.assertEqual(af.FIRST_PAIR,(0,1))

if __name__=='__main__':unittest.main()
