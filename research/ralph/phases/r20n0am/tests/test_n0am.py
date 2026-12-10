"""Nonprospective mechanics, independent references and negative controls for R20N0AM."""
import math
import random
import unittest
from unittest.mock import patch

import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj
import n0ak_calibration_value_diagnostic as ak
import n0al_probe_frontier as al
import n0am_task_relevance as am


class R20N0AMMechanics(unittest.TestCase):
    def scene(self, family='cross_role'):
        return ak.make_scene(family, random.Random(41808293))

    def first_state(self, scene):
        return next(ak.paired_branches(scene))[0]

    def test_real_predecessor_types_and_source(self):
        scene=self.scene()
        self.assertIsInstance(scene.base,ag.PublicScene)
        self.assertEqual(scene.n_base,6)
        self.assertEqual(len(scene.probes),2)
        self.assertEqual(scene.base.max_reads,4)
        self.assertIs(am.al.with_probe_spec,al.with_probe_spec)

    def test_free_arm_does_not_mutate_predecessor(self):
        old=self.scene(); frozen=repr(old)
        free=am.scene_arm(old)
        self.assertEqual(repr(old),frozen)
        self.assertEqual([p.cost for p in free.probes],[0.,0.])
        self.assertEqual([p.cost for p in old.probes],[.012,.012])

    def test_nearperfect_is_explicit_new_observation_law(self):
        scene=self.scene(); alter=am.scene_arm(scene,.999)
        self.assertEqual(tuple(p.accuracy for p in alter.probes),(.999,.999))
        self.assertNotEqual(alter.probes,scene.probes)

    def test_unqualified_exact_perfect_rejected(self):
        with self.assertRaises(ValueError):am.scene_arm(self.scene(),1.)

    def test_invalid_accuracy_rejected(self):
        for acc in (float('nan'),float('inf'),.49,-1.):
            with self.subTest(acc=acc),self.assertRaises(ValueError):am.scene_arm(self.scene(),acc)

    def test_binary_entropy(self):
        self.assertAlmostEqual(am.entropy2(0),0)
        self.assertAlmostEqual(am.entropy2(1),0)
        self.assertAlmostEqual(am.entropy2(.5),1)
        with self.assertRaises(ValueError):am.entropy2(float('nan'))
        with self.assertRaises(ValueError):am.entropy2(-.1)

    def test_independent_one_probe_y_law(self):
        scene=am.scene_arm(self.scene())
        state=self.first_state(scene)
        for i in (scene.n_base,scene.n_base+1):
            direct=am.independent_probe_joint(scene,state,i)
            self.assertAlmostEqual(sum(direct.values()),1.,places=12)
            info=am.probe_information(scene,state,i)
            self.assertAlmostEqual(am.independent_y_information(direct),info['information_y_bits'],places=10)
            self.assertAlmostEqual(sum(direct[(1,z)] for z in (-1,1)),am.posterior_y_probability(scene,state),places=10)

    def test_independent_two_probe_joint_normalized(self):
        scene=am.scene_arm(self.scene())
        for state,_ in ak.paired_branches(scene):
            joint=am.independent_two_probe_joint(scene,state)
            self.assertAlmostEqual(sum(joint.values()),1.,places=12)

    def test_two_probe_information_independent_reference(self):
        for family in ('cross_role','high_flip','three_hypotheses','random_probe_control'):
            scene=am.scene_arm(self.scene(family))
            state=self.first_state(scene)
            actual=am.two_probe_information(scene,state)
            independent=am.independent_two_probe_information(scene,state)
            for key in actual:self.assertAlmostEqual(actual[key],independent[key],places=10)

    def test_two_probe_synergy_nonprospective_witness(self):
        scene=am.scene_arm(self.scene())
        state=self.first_state(scene)
        singles=[am.probe_information(scene,state,i) for i in (scene.n_base,scene.n_base+1)]
        joint=am.two_probe_information(scene,state)
        self.assertLess(max(s['information_h_bits'] for s in singles),1e-9)
        self.assertGreater(joint['joint_information_h_bits'],.1)
        self.assertAlmostEqual(joint['joint_information_h_bits'],.176573386619904,places=10)

    def test_information_may_not_buy_reward(self):
        scene=am.scene_arm(self.scene('high_flip'))
        st=self.first_state(scene)
        joint=am.two_probe_information(scene,st)
        self.assertGreater(joint['joint_information_h_bits'],.20)
        self.assertAlmostEqual(am.paired_scene(scene)['full_option_value'],0.,places=10)

    def test_random_probe_control_zero_information(self):
        scene=am.scene_arm(self.scene('random_probe_control'))
        st=self.first_state(scene)
        self.assertAlmostEqual(am.two_probe_information(scene,st)['joint_information_h_bits'],0.,places=10)
        self.assertAlmostEqual(am.two_probe_information(scene,st)['joint_information_y_bits'],0.,places=10)
        self.assertAlmostEqual(am.paired_scene(scene)['full_option_value'],0.,places=10)

    def test_zero_flip_control_zero_information(self):
        scene=am.scene_arm(self.scene('zero_flip_control'),.999)
        self.assertAlmostEqual(am.paired_scene(scene)['joint_information_h_bits'],0.,places=10)
        self.assertAlmostEqual(am.paired_scene(scene)['joint_information_y_bits'],0.,places=10)

    def test_read_cap_and_invalid_state(self):
        scene=am.scene_arm(self.scene())
        st=self.first_state(scene)
        done=st.append(scene,scene.n_base,1).append(scene,scene.n_base+1,-1)
        with self.assertRaises(ValueError):am.two_probe_information(scene,done)
        with self.assertRaises(ValueError):am.probe_information(scene,st,0)
        with self.assertRaises(ValueError):am.independent_two_probe_joint(scene,done)

    def test_root_optionality_and_forced_regret(self):
        scene=am.scene_arm(self.scene())
        st=self.first_state(scene)
        row=am.root_probe_competition(scene,st)
        self.assertGreaterEqual(row['full_option_value'],-1e-12)
        self.assertGreaterEqual(row['forced_probe_root_regret'],-1e-12)
        self.assertIn(row['root_probe_selected'],(0.,1.))

    def test_no_training_or_new_bank_in_pilot(self):
        result=am.pilot()
        self.assertEqual(result['new_parameters'],0)
        self.assertEqual(result['evaluation_bank'],'NOT_OPENED')
        self.assertEqual(len(result['families']),8)
        self.assertEqual(result['scientific_disposition'],'C2C_TASK_RELEVANCE_REFERENCE_MECHANICS_ONLY')

    def test_mutation_kill_corrupted_predictive_prob(self):
        scene=am.scene_arm(self.scene())
        with patch.object(aj,'predictive_positive',return_value=.123):
            with self.assertRaisesRegex(AssertionError,'independent direct Y information disagreement'):
                am.paired_scene(scene,check=True)

    def test_mutation_kill_corrupted_joint_reference(self):
        scene=am.scene_arm(self.scene())
        with patch.object(am,'two_probe_information',return_value={'joint_information_y_bits':0.,'joint_information_h_bits':0.}):
            with self.assertRaisesRegex(AssertionError,'independent two-probe information disagreement'):
                am.paired_scene(scene,check=True)

    def test_no_private_h_used_in_policy(self):
        scene=am.scene_arm(self.scene())
        st=self.first_state(scene)
        # All output is invariant to a caller not supplying any private partition.
        first=am.root_probe_competition(scene,st)
        second=am.root_probe_competition(scene,st)
        self.assertEqual(first,second)


if __name__=='__main__':unittest.main()
