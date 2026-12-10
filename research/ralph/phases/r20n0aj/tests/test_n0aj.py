"""Actual-frozen-contract R20N0AJ nonprospective tests. Uses real AG module."""
import unittest
from dataclasses import replace
from unittest.mock import patch
import n0ag_latent_partition_reference as ref
import n0aj_calibration_anchor_reference as m

class CalibrationMechanics(unittest.TestCase):
    def setUp(self):
        self.scene=m.fixture()
        self.base=self.scene.base
        self.n=self.scene.n_base
    def test_real_predecessor_contract(self):
        self.assertIsInstance(self.base,ref.PublicScene)
        self.assertIsInstance(self.base.hypotheses[0],ref.DependencyHypothesis)
        self.assertEqual(len(self.scene.probe_groups),len(self.base.hypotheses))
    def test_baseline_unknown_h_in_fixture(self):
        self.assertAlmostEqual(m.direct_information_bits(self.scene,range(self.n)),0.,places=10)
    def test_anchor_probes_have_positive_information(self):
        self.assertGreater(m.direct_information_bits(self.scene,(self.n,self.n+1)),.1)
    def test_all_sources_gain_over_unanchored(self):
        full=m.direct_information_bits(self.scene,range(self.scene.n_total))
        bare=m.AnchoredScene(self.base,(),((),()))
        self.assertGreater(full-m.direct_information_bits(bare,range(bare.n_total)),.1)
    def test_one_probe_is_not_two_probes(self):
        one=m.direct_information_bits(self.scene,(self.n,))
        two=m.direct_information_bits(self.scene,(self.n,self.n+1))
        self.assertLess(one,1e-10)
        self.assertGreater(two-one,.1)
    def test_posterior_matches_independent_worlds(self):
        st=m.AnchorState(((0,1),(1,-1),(self.n,1)))
        self.assertTrue(m.verify_independent_posterior(self.scene,st))
    def test_posterior_after_two_calibration_signs(self):
        st=m.AnchorState(((self.n,1),(self.n+1,1)))
        self.assertTrue(m.verify_independent_posterior(self.scene,st))
        p=m.hypothesis_posterior(self.scene,st)
        self.assertGreater(p[0],.5)
        self.assertAlmostEqual(sum(p),1.)
    def test_no_anchors_exact_reduction_to_frozen_ag(self):
        bare=m.AnchoredScene(self.base,(),((),()))
        for st in (m.AnchorState(),m.AnchorState(((0,1),(1,-1)))):
            ag=ref.State(st.observations)
            self.assertEqual(m.hypothesis_posterior(bare,st),ref.hypothesis_posterior(self.base,ag))
            self.assertAlmostEqual(m.terminal(bare,st)[0],ref.terminal(self.base,ag)[0])
            self.assertAlmostEqual(m.exact_plan(bare,st).value,ref.exact_plan(self.base,ag).value)
    def test_no_group_flips_anchor_uninformative(self):
        h=tuple(ref.DependencyHypothesis(x.groups,(0.,0.)) for x in self.base.hypotheses)
        z=replace(self.base,hypotheses=h)
        scene=replace(self.scene,base=z)
        self.assertAlmostEqual(m.direct_information_bits(scene,(self.n,self.n+1)),0.,places=10)
    def test_random_calibration_has_zero_information(self):
        probes=(m.CalibrationProbe(.5,.01),m.CalibrationProbe(.5,.01))
        s=replace(self.scene,probes=probes)
        self.assertAlmostEqual(m.direct_information_bits(s,(self.n,self.n+1)),0.,places=10)
    def test_equal_public_anchor_memberships_zero_anchor_info(self):
        s=replace(self.scene,probe_groups=((0,0),(0,0)))
        self.assertAlmostEqual(m.direct_information_bits(s,(self.n,self.n+1)),0.,places=10)
    def test_invalid_alignment_rejected(self):
        with self.assertRaises(ValueError):replace(self.scene,probe_groups=((0,0),))
        with self.assertRaises(ValueError):replace(self.scene,probe_groups=((0,0),(2,1)))
    def test_probe_bounds_and_types(self):
        with self.assertRaises(ValueError):replace(self.scene,probes=self.scene.probes+(m.CalibrationProbe(.8,.02),))
        with self.assertRaises(ValueError):m.CalibrationProbe(.4,.01)
        with self.assertRaises(ValueError):m.CalibrationProbe(.9,-.01)
    def test_history_duplicates_and_order_fail(self):
        with self.assertRaises(ValueError):m.AnchorState(((0,1),(0,-1))).validate(self.scene)
        with self.assertRaises(ValueError):m.AnchorState(((1,1),(0,-1))).validate(self.scene)
        with self.assertRaises(ValueError):m.AnchorState(((self.scene.n_total,1),)).validate(self.scene)
    def test_read_budget_no_duplicate(self):
        st=m.AnchorState(((0,1),(1,1),(2,1),(3,-1)))
        with self.assertRaises(ValueError):st.append(self.scene,self.n,1)
        with self.assertRaises(ValueError):st.append(self.scene,0,1)
    def test_calibration_cannot_strand_role_completion(self):
        st=m.AnchorState(((0,1),(self.n,1),(self.n+1,-1)))
        self.assertTrue(m.feasible(self.scene,st,1))
        self.assertFalse(m.feasible(self.scene,st,2))
    def test_perfect_calibration_impossible_history_rejected(self):
        h=tuple(ref.DependencyHypothesis(x.groups,(0.,0.)) for x in self.base.hypotheses)
        z=replace(self.scene,base=replace(self.base,hypotheses=h),probes=(m.CalibrationProbe(1.,.01),)*2)
        with self.assertRaises(ValueError):m.joint_posterior(z,m.AnchorState(((self.n,-1),)))
    def test_direct_world_all_observation_normalized(self):
        from itertools import product
        s=self.scene
        indices=tuple(range(s.n_total))
        total=0.
        for signs in product((-1,1),repeat=s.n_total):
            total+=sum(m.direct_law_for_signs(s,indices,signs))
        self.assertAlmostEqual(total,1.,places=11)
    def test_exact_planner_respects_bounded_nodes(self):
        with self.assertRaises(RuntimeError):m.exact_plan(self.scene,max_nodes=1)
        root=m.exact_plan(self.scene)
        self.assertTrue(0<root.nodes<m.MAX_NODES)
    def test_calibrator_option_cannot_lower_exact_optimum(self):
        self.assertGreaterEqual(m.exact_plan(self.scene).value+1e-10,ref.exact_plan(self.base).value)
    def test_fake_posterior_mutation_is_detected(self):
        st=m.AnchorState(((self.n,1),(self.n+1,1)))
        with patch.object(m,'hypothesis_posterior',return_value=(.5,.5)):
            with self.assertRaisesRegex(AssertionError,'hypothesis posterior mismatch'):
                m.verify_independent_posterior(self.scene,st)
    def test_nonprospective_report_finite(self):
        report=m.mechanics_report()
        self.assertGreater(report['calibration_only_information_bits'],0)
        self.assertGreaterEqual(report['augmented_exact_root_value'],report['base_exact_root_value'])

if __name__=='__main__':unittest.main()
