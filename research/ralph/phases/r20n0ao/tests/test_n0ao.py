"""R20N0AO nonprospective checks; no evaluation bank is opened."""
import math
import random
import unittest
from unittest.mock import patch
import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj
import n0ak_calibration_value_diagnostic as ak
import n0al_probe_frontier as al
import n0am_task_relevance as am
import n0an_probe_value_attribution as an
import n0ao_probe_complementarity_audit as ao

class TestAO(unittest.TestCase):
    def scene(self, family='cross_role', seed=62517391):
        return ak.make_scene(family,random.Random(seed))

    def an_fixed_scene(self, family):
        rng=random.Random(an.SEED)
        for f in an.FAMILIES:
            scene=ak.make_scene(f,rng)
            if f==family:return scene
        raise ValueError(family)

    def test_genuine_parent_types(self):
        s=self.scene()
        self.assertIsInstance(s,aj.AnchoredScene)
        self.assertIsInstance(s.base,ag.PublicScene)
        self.assertEqual(s.base.max_reads,4)
        self.assertEqual(s.n_base,6)
        self.assertEqual(len(s.probes),2)

    def test_exact_pinned_restricted_reference(self):
        s=am.scene_arm(self.scene())
        for st,_ in ak.paired_branches(s):
            d=[an.limited_plan(s,st,k).value for k in (0,1,2)]
            self.assertLessEqual(d[0],d[1]+ao.TOL)
            self.assertLessEqual(d[1],d[2]+ao.TOL)
            self.assertAlmostEqual(d[2],aj.exact_plan(s,st).value,places=9)
            self.assertAlmostEqual(d[0],aj.exact_plan(ak.no_anchor_scene(s),st).value,places=9)

    def test_independent_raw_world_two_step(self):
        s=am.scene_arm(self.scene('mixed_cost'))
        for state,_ in ak.paired_branches(s):
            for k in (0,1,2):
                self.assertAlmostEqual(an.enumerate_two_step(s,state,k),an.limited_plan(s,state,k).value,places=8)

    def test_two_price_arms_preserve_observation_law(self):
        s=self.scene('cross_role')
        arms=[al.with_probe_spec(s,x) for x in ao.COST_ARMS.values()]
        self.assertEqual(arms[0].base,arms[1].base)
        self.assertEqual(arms[0].probe_groups,arms[1].probe_groups)
        self.assertEqual(tuple(p.accuracy for p in arms[0].probes),tuple(p.accuracy for p in arms[1].probes))
        self.assertNotEqual(tuple(p.cost for p in arms[0].probes),tuple(p.cost for p in arms[1].probes))

    def test_per_scene_results_nonnegative(self):
        for f in ('cross_role','mixed_cost','high_flip','same_role_split'):
            row=ao.audit_scene(self.scene(f))
            for arm in ao.COST_ARMS:
                self.assertGreaterEqual(row[arm]['second_probe_incremental_value'],-ao.TOL)
                self.assertGreaterEqual(row[arm]['one_probe_value'],-ao.TOL)
                self.assertAlmostEqual(row[arm]['one_probe_value']+row[arm]['second_probe_incremental_value'],row[arm]['all_probe_option_value'],places=9)

    def test_cross_role_one_probe_fixed_witness(self):
        row=ao.audit_scene(self.an_fixed_scene('cross_role'))['free']
        self.assertGreater(row['one_probe_value'],0.01)
        self.assertAlmostEqual(row['second_probe_incremental_value'],0.,places=9)

    def test_mixed_cost_pair_needed_fixed_witness(self):
        row=ao.audit_scene(self.an_fixed_scene('mixed_cost'))['free']
        self.assertAlmostEqual(row['one_probe_value'],0.,places=9)
        self.assertGreater(row['second_probe_incremental_value'],.01)
        self.assertGreater(row['two_probe_execution_probability'],.99)

    def test_informative_pair_not_always_valuable(self):
        row=ao.audit_scene(self.an_fixed_scene('high_flip'))['free']
        self.assertGreater(row['joint_information_h_bits'],.1)
        self.assertAlmostEqual(row['all_probe_option_value'],0.,places=9)

    def test_random_probe_control_observation_law(self):
        s=self.scene('random_probe_control')
        self.assertTrue(all(p.accuracy==.5 for p in s.probes))
        row=ao.audit_scene(s)
        for arm in ao.COST_ARMS:
            self.assertAlmostEqual(row[arm]['joint_information_h_bits'],0.,places=9)
            self.assertAlmostEqual(row[arm]['all_probe_option_value'],0.,places=9)

    def test_zero_flip_control_no_option_value(self):
        row=ao.audit_scene(self.scene('zero_flip_control'))
        for arm in ao.COST_ARMS:
            self.assertAlmostEqual(row[arm]['all_probe_option_value'],0.,places=9)
            self.assertAlmostEqual(row[arm]['two_probe_execution_probability'],0.,places=9)

    def test_price_cannot_raise_value(self):
        for f in ao.FAMILIES:
            row=ao.audit_scene(self.scene(f))
            self.assertGreaterEqual(row['free']['all_probe_option_value']+ao.TOL,row['priced']['all_probe_option_value'])

    def test_mutation_ability_false_green_rejected(self):
        s=self.scene()
        original=an.paired_metrics
        def bad(scene, independent=False):
            r=original(scene,independent=independent)
            r['second_probe_incremental_value']=-.5
            return r
        with patch.object(an,'paired_metrics',side_effect=bad):
            with self.assertRaises(AssertionError):ao.audit_scene(s)

    def test_cost_reliability_mutation_detected(self):
        s=self.scene()
        actual=al.with_probe_spec
        def forged(scene,price):
            result=actual(scene,price)
            if price>0:
                from dataclasses import replace
                return replace(result,probes=tuple(aj.CalibrationProbe(.60,p.cost) for p in result.probes))
            return result
        with patch.object(al,'with_probe_spec',side_effect=forged):
            with self.assertRaisesRegex(AssertionError,'price changed observation law'):
                ao.audit_scene(s)

    def test_invalid_model_rejected(self):
        s=self.scene()
        from dataclasses import replace
        with self.assertRaises(ValueError):ao.audit_scene(replace(s,probes=(s.probes[0],)))

    def test_exact_perfect_fails_closed(self):
        s=self.scene()
        from dataclasses import replace
        bad=replace(s,probes=tuple(aj.CalibrationProbe(1.0,p.cost) for p in s.probes))
        with self.assertRaises(ValueError):ao.audit_scene(bad)

    def test_pilot_only_uses_nonprospective_seed(self):
        self.assertEqual(len(set(ao.SEEDS)),3)
        self.assertNotIn(ao.PILOT_SEED,ao.SEEDS)
        self.assertTrue(set(ao.CONTROLS).issubset(set(ao.FAMILIES)))
        for old in (99372011,99372029,99372047,51830921,41808293,98462111,98462129,98462147):
            self.assertNotIn(old,ao.SEEDS)

    def test_pilot_result_and_controls(self):
        report=ao.run(pilot=True)
        self.assertEqual(report['scientific_disposition'],'PILOT_NONPROSPECTIVE')
        self.assertEqual(report['scenes'],len(ao.FAMILIES))
        self.assertEqual(report['control_scenes'],len(ao.CONTROLS))
        self.assertTrue(report['controls_pass'])
        self.assertEqual(report['model_params_added'],0)
        self.assertEqual(len(report['streams']),1)

    def test_aggregation_fail_closed(self):
        with self.assertRaises(ValueError):ao.average([])
        with self.assertRaises(ValueError):ao.aggregate([])
        with self.assertRaises(ValueError):ao.average([{'x':1.}]*501)

if __name__=='__main__':unittest.main()
