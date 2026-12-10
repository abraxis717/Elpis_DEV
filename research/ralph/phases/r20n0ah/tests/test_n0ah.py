"""R20N0AH independent nonprospective mechanics and mutation witnesses."""
from __future__ import annotations
import itertools
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import n0ag_latent_partition_reference as ref
import n0ah_latent_dependency_value_audit as a


def direct_worlds(scene,state):
    """Reference independent world-space enumeration; no joint_posterior calls."""
    worlds=[]
    for h,hyp in enumerate(scene.hypotheses):
        for A,B in itertools.product((-1,1),repeat=2):
            for flips in itertools.product((-1,1),repeat=len(hyp.flip_probabilities)):
                w=scene.prior[h]/4
                for p,f in zip(hyp.flip_probabilities,flips):w*=p if f==-1 else 1-p
                for i,obs in state.observations:
                    src=scene.sources[i]
                    if src.role=='N':w*=.5
                    else:
                        expected=(A if src.role=='A' else B)*flips[hyp.groups[i]]
                        w*=src.intrinsic_accuracy if obs==expected else 1-src.intrinsic_accuracy
                if w>0:worlds.append((h,A,B,flips,w))
    z=sum(w for *_,w in worlds)
    if z<=0:raise ValueError('impossible direct world history')
    return [(h,A,B,flips,w/z) for h,A,B,flips,w in worlds]


def direct_world_rollout(scene,state,planner):
    """Uncached independent conditional policy rollout under actual hidden worlds."""
    def conditional(obs,h,A,B,flips):
        action=planner.choose(obs)[1]
        if action=='EXIT(UNKNOWN)':return .30
        if action in ('EXIT(+1)','EXIT(-1)'):
            pred=1 if action=='EXIT(+1)' else -1
            return pred*A*B
        if not action.startswith('READ('):raise AssertionError('non-action')
        i=int(action[5:-1])
        src=scene.sources[i]
        t=0.
        for sign in (-1,1):
            if src.role=='N':prob=.5
            else:
                expected=(A if src.role=='A' else B)*flips[scene.hypotheses[h].groups[i]]
                prob=src.intrinsic_accuracy if sign==expected else 1-src.intrinsic_accuracy
            if prob>0:
                next_obs=ref.State(obs).append(scene,i,sign).observations
                t+=prob*conditional(next_obs,h,A,B,flips)
        return t-src.cost
    return sum(w*conditional(state.observations,h,A,B,flips)
               for h,A,B,flips,w in direct_worlds(scene,state))


class TestC2BValueAudit(unittest.TestCase):
    def setUp(self):
        self.scene=a.make_scene('same_role_split',a.random.Random(709))
        self.state=ref.State(((0,1),(1,-1)))

    def test_01_mix_policy_equals_real_ag_exact_dp(self):
        policy=a.Planner(self.scene,'mixture')
        self.assertAlmostEqual(policy.choose(self.state.observations)[0],
                               ref.exact_plan(self.scene,self.state).value,delta=1e-11)
        self.assertAlmostEqual(a.evaluate_policy(self.scene,self.state,policy)[0],
                               ref.exact_plan(self.scene,self.state).value,delta=1e-11)

    def test_02_independent_latent_world_rollout_all_models(self):
        for name in ('mixture','frozen_prior','fixed_map','myopic'):
            with self.subTest(name=name):
                policy=a.Planner(self.scene,name)
                expected=direct_world_rollout(self.scene,self.state,policy)
                actual=a.evaluate_policy(self.scene,self.state,policy)[0]
                self.assertAlmostEqual(actual,expected,delta=2e-11)

    def test_03_world_space_conditioning_normalizes(self):
        for st in (ref.State(),self.state,ref.State(((0,1),(1,-1),(2,1)))):
            worlds=direct_worlds(self.scene,st)
            prod={}
            for h,_,_,_,w in worlds:prod[h]=prod.get(h,0.)+w
            self.assertAlmostEqual(sum(prod.values()),1.,delta=1e-12)
            for h,p in prod.items():self.assertAlmostEqual(ref.hypothesis_posterior(self.scene,st)[h],p,delta=1e-12)

    def test_04_hypothesis_weights_update_only_for_bayesian_policy(self):
        sc=a.make_scene('same_role_split',a.random.Random(22))
        st=ref.State(((0,1),(1,1),(2,-1)))
        self.assertGreater(abs(ref.hypothesis_posterior(sc,st)[0]-sc.prior[0]),1e-3)
        frozen=a.Planner(sc,'frozen_prior')
        m=sum(w*ref.mean_y(a.singleton(sc,h),st) for h,w in enumerate(sc.prior))
        self.assertAlmostEqual(frozen.terminal(st.observations)[0],
            abs(m) if abs(m)>.3 else .3,delta=1e-12)

    def test_05_control_zero_flip(self):
        sc=a.make_scene('zero_flip_control',a.random.Random(37))
        result=a.one_scene(sc)
        for label in ('frozen_prior_gain','fixed_map_gain','known_h_gain'):
            self.assertAlmostEqual(result[label],result['mixture_gain'],delta=1e-10)

    def test_06_control_singleton_hypothesis(self):
        sc=a.make_scene('singleton_control',a.random.Random(47))
        result=a.one_scene(sc)
        for label in ('frozen_prior_gain','fixed_map_gain','known_h_gain'):
            self.assertAlmostEqual(result[label],result['mixture_gain'],delta=1e-10)

    def test_07_regret_decomposition(self):
        r=a.one_scene(self.scene)
        for mode in ('frozen_prior','fixed_map','myopic'):
            total=r['exact_gain']-r[mode+'_gain']
            parts=r[mode+'_acquisition_regret']+r[mode+'_terminal_regret']
            self.assertAlmostEqual(total,parts,delta=1e-10)
            self.assertGreaterEqual(parts,-1e-9)

    def test_08_known_h_upper_bound(self):
        for family in ('same_role_split','cross_role','asymmetric','three_hypotheses'):
            r=a.one_scene(a.make_scene(family,a.random.Random(71)))
            self.assertGreaterEqual(r['known_h_gain']+1e-9,r['exact_gain'])
            self.assertGreaterEqual(r['exact_gain']+1e-9,r['frozen_prior_gain'])
            self.assertGreaterEqual(r['exact_gain']+1e-9,r['fixed_map_gain'])

    def test_09_heldout_seed_cardinality_and_nonreuse(self):
        self.assertEqual(len(set(a.SEEDS)),3)
        old={79441011,79441023,79441037,86204111,86204129,86204147,
             94201021,94201039,94201057,95831021,95831039,95831057}
        self.assertTrue(set(a.SEEDS).isdisjoint(old))
        self.assertEqual(a.MAX_SCENES,150)
        self.assertEqual(len(a.FAMILIES),10)
        self.assertEqual(a.SCENES_PER_FAMILY,5)

    def test_10_pilot_is_not_prospective(self):
        out=a.run(pilot=True)
        self.assertEqual(out['scenes'],10)
        self.assertEqual(out['control_scenes'],2)
        self.assertTrue(out['controls_pass'])

    def test_11_forbidden_after_budget_and_invalid_policy(self):
        with self.assertRaises(ValueError):a.Planner(self.scene,'secret_oracle')
        exhausted=ref.State(((0,1),(1,1),(2,1),(3,1)))
        for name in ('mixture','frozen_prior','fixed_map','myopic'):
            self.assertTrue(a.Planner(self.scene,name).choose(exhausted.observations)[1].startswith('EXIT('))
        self.assertLessEqual(ref.MAX_NODES,20000)
        self.assertEqual(ref.MAX_SOURCES,8)

    def test_12_false_green_exact_value_mutation_rejected(self):
        real=ref.exact_plan
        def forged(scene,state=ref.State(),max_nodes=ref.MAX_NODES):
            decision=real(scene,state,max_nodes)
            return ref.Decision(decision.value+.05,decision.action,decision.root_q,decision.nodes)
        with patch.object(ref,'exact_plan',side_effect=forged):
            with self.assertRaisesRegex(AssertionError,'independent frozen exact DP'):
                a.one_scene(self.scene)

    def test_13_mutation_of_true_model_expected_value_detected(self):
        planner=a.Planner(self.scene,'mixture')
        expected=direct_world_rollout(self.scene,self.state,planner)
        true=a.evaluate_policy(self.scene,self.state,planner)[0]
        self.assertAlmostEqual(expected,true,delta=1e-11)
        with self.assertRaises(AssertionError):
            self.assertAlmostEqual(expected,true+.01,delta=1e-11)

    def test_14_bank_ticket_is_once_only(self):
        # No Ouroboros writes: only an isolated temporary registry fixture.
        import os
        with tempfile.TemporaryDirectory(dir='/dev/shm' if Path('/dev/shm').is_dir() else None) as d:
            ticket=Path(d)/'R20N0AH_BANK_RESERVED.json'
            a.reserve(ticket)
            self.assertEqual(__import__('json').loads(ticket.read_text())['status'],'CONSUMED_AT_EVAL_BEGIN')
            with self.assertRaises(RuntimeError):a.reserve(ticket)

    def test_15_no_true_h_in_inference_scene(self):
        self.assertFalse(hasattr(self.scene,'true_hypothesis'))
        self.assertEqual(a.PAIR_INDICES,(0,1))
        self.assertEqual(a.Planner(self.scene,'mixture').map_scene,None)
        self.assertEqual(len(a.CONTROL_FAMILIES),2)

if __name__=='__main__':unittest.main()
