"""Nonprospective R20N0AN constraints, independent raw-world reference and mutation adequacy."""
import math, random, unittest
from unittest.mock import patch

import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj
import n0ak_calibration_value_diagnostic as ak
import n0al_probe_frontier as al
import n0am_task_relevance as am
import n0an_probe_value_attribution as an

class TestAN(unittest.TestCase):
    def scene(self,f='cross_role',quality=None):
        return am.scene_arm(ak.make_scene(f,random.Random(51830921)),quality)
    def state(self,scene):return next(ak.paired_branches(scene))[0]

    def test_real_parent_contracts(self):
        scene=self.scene()
        self.assertIsInstance(scene,aj.AnchoredScene)
        self.assertIsInstance(scene.base,ag.PublicScene)
        self.assertIs(am.al.with_probe_spec,al.with_probe_spec)
        self.assertEqual(scene.base.max_reads,4)

    def test_constrained_zero_probe_matches_frozen(self):
        scene=self.scene()
        for st,_ in ak.paired_branches(scene):
            a=an.limited_plan(scene,st,0).value
            b=aj.exact_plan(ak.no_anchor_scene(scene),st).value
            self.assertAlmostEqual(a,b,places=10)

    def test_constrained_two_probe_matches_full_planner(self):
        scene=self.scene()
        for st,_ in ak.paired_branches(scene):
            self.assertAlmostEqual(an.limited_plan(scene,st,2).value,aj.exact_plan(scene,st).value,places=10)

    def test_monotonicity_for_probes(self):
        for f in ('cross_role','high_flip','mixed_cost'):
            scene=self.scene(f)
            st=self.state(scene)
            vals=[an.limited_plan(scene,st,k).value for k in (0,1,2)]
            self.assertLessEqual(vals[0],vals[1]+an.TOL)
            self.assertLessEqual(vals[1],vals[2]+an.TOL)

    def test_two_step_explicit_direct_world_parity(self):
        for f in ('cross_role','high_flip','mixed_cost','random_probe_control'):
            scene=self.scene(f)
            for state,_ in ak.paired_branches(scene):
                for k in (0,1,2):
                    self.assertAlmostEqual(an.enumerate_two_step(scene,state,k),an.limited_plan(scene,state,k).value,places=9)

    def test_direct_world_terminal_parity(self):
        scene=self.scene('cross_role')
        for st,_ in ak.paired_branches(scene):
            self.assertAlmostEqual(an.direct_world_exit(scene,st),aj.terminal(scene,st)[0],places=10)
            for i in range(scene.n_total):
                if aj.feasible(scene,st,i):
                    self.assertAlmostEqual(an.direct_probability_plus(scene,st,i),aj.predictive_positive(scene,st,i),places=10)

    def test_observed_order_canonical(self):
        scene=self.scene()
        st=self.state(scene)
        self.assertEqual(tuple(sorted(st.observations)),st.observations)
        for k in (0,1,2): self.assertGreater(an.limited_plan(scene,st,k).nodes,0)

    def test_invalid_limits_fail_closed(self):
        scene=self.scene();st=self.state(scene)
        for bad in (-1,3,2.5,True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):an.limited_plan(scene,st,bad)
        with self.assertRaises(ValueError):an.limited_plan(scene,st,1,max_nodes=0)
        with self.assertRaises(RuntimeError):an.limited_plan(scene,st,1,max_nodes=1)

    def test_probe_bound_rejects_mismatched_history(self):
        scene=self.scene();st=self.state(scene)
        with self.assertRaises(ValueError):an.limited_plan(scene,st.append(scene,scene.n_base,1),0)

    def test_raw_world_impossible_history_rejected(self):
        scene=self.scene()
        with self.assertRaises(ValueError):an.enumerate_two_step(scene,aj.AnchorState(),1)

    def test_decomposition_across_families(self):
        for f in an.FAMILIES:
            row=an.paired_metrics(self.scene(f))
            self.assertAlmostEqual(row['one_probe_value']+row['second_probe_incremental_value'],row['all_probe_option_value'],places=9)
            self.assertGreaterEqual(row['all_probe_option_value'],-an.TOL)
            self.assertGreaterEqual(row['second_probe_incremental_value'],-an.TOL)

    def test_cross_role_single_probe_witness(self):
        row=an.paired_metrics(self.scene('cross_role'),independent=True)
        self.assertGreater(row['joint_information_h_bits'],.1)
        self.assertGreater(row['all_probe_option_value'],0)
        self.assertAlmostEqual(row['second_probe_incremental_value'],0.,places=10)
        self.assertAlmostEqual(row['two_probe_execution_probability'],0.,places=10)

    def test_high_flip_information_no_reward_witness(self):
        scene=am.scene_arm(ak.make_scene('high_flip',random.Random(41808293)))
        row=an.paired_metrics(scene)
        self.assertGreater(row['joint_information_h_bits'],.2)
        self.assertAlmostEqual(row['all_probe_option_value'],0.,places=10)

    def test_negative_controls_reject_false_option_value(self):
        for f in an.CONTROLS:
            row=an.paired_metrics(self.scene(f))
            self.assertAlmostEqual(row['all_probe_option_value'],0.,places=10)
            self.assertAlmostEqual(row['two_probe_execution_probability'],0.,places=10)

    def test_quality_change_explicit_not_causal_price_claim(self):
        scene=self.scene('cross_role')
        alt=self.scene('cross_role',.999)
        self.assertNotEqual(scene.probes,alt.probes)
        self.assertEqual(tuple(p.cost for p in scene.probes),tuple(p.cost for p in alt.probes))

    def test_random_probe_control_does_not_apply_to_redesigned_probe(self):
        scene=self.scene('random_probe_control',.999)
        self.assertGreater(an.paired_metrics(scene)['joint_information_h_bits'],0.)

    def test_false_green_predictive_corruption_detected(self):
        scene=self.scene()
        with patch.object(aj,'predictive_positive',return_value=.123):
            with self.assertRaises(AssertionError):an.paired_metrics(scene,independent=True)

    def test_false_green_restricted_value_corruption_detected(self):
        scene=self.scene()
        original=an.limited_plan
        def wrong(scene,state,max_probes=1,max_nodes=aj.MAX_NODES):
            d=original(scene,state,max_probes,max_nodes)
            if max_probes==1:return an.LimitedDecision(d.value+10,d.action,d.root_q,d.nodes)
            return d
        with patch.object(an,'limited_plan',side_effect=wrong):
            with self.assertRaisesRegex(AssertionError,'restricted hierarchy'):
                an.paired_metrics(scene)

    def test_pilot_mechanics_no_bank(self):
        result=an.pilot()
        self.assertEqual(result['evaluation_bank'],'NOT_OPENED')
        self.assertEqual(result['new_parameters'],0)
        self.assertEqual(len(result['families']),8)
        self.assertEqual(result['scientific_disposition'],'C2C_PROBE_PAIR_DECISION_VALUE_MECHANICS_ONLY')

if __name__=='__main__':unittest.main()
