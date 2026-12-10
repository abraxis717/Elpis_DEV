"""Nonprospective R20N0AK adversarial contracts; no holdout seeds or bank use."""
import math
import random
import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch
import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj
import n0ak_calibration_value_diagnostic as ak


def independent_signed_mean(scene,state):
    """Direct raw A,B,H,flip enumeration; does not call production posterior."""
    num=den=0.
    for h,model in enumerate(scene.base.hypotheses):
        for a,b in product((-1,1),repeat=2):
            for flips in product((-1,1),repeat=len(model.flip_probabilities)):
                w=scene.base.prior[h]*.25
                for p,s in zip(model.flip_probabilities,flips):w*=p if s==-1 else 1-p
                for i,sgn in state.observations:
                    if i<scene.n_base:
                        src=scene.base.sources[i]
                        if src.role=='N':lk=.5
                        else:
                            truth=a if src.role=='A' else b
                            lk=src.intrinsic_accuracy if sgn==truth*flips[model.groups[i]] else 1-src.intrinsic_accuracy
                    else:
                        j=i-scene.n_base;probe=scene.probes[j]
                        lk=probe.accuracy if sgn==flips[scene.probe_groups[h][j]] else 1-probe.accuracy
                    w*=lk
                num+=a*b*w;den+=w
    if den<=0:raise ValueError('impossible observed state')
    return num/den


def independent_policy_value(scene,state):
    """Evaluate frozen exact controller under an independently enumerated law."""
    @__import__('functools').lru_cache(maxsize=256)
    def recurse(obs):
        state=aj.AnchorState(obs)
        act=aj.exact_plan(scene,state).action
        if act=='EXIT(UNKNOWN)':return ag.UNKNOWN
        if act.startswith('EXIT('):
            return independent_signed_mean(scene,state)*(1 if act=='EXIT(+1)' else -1)
        i=int(act[5:-1])
        ids=tuple(index for index,_ in state.observations)
        signs=tuple(sign for _,sign in state.observations)
        base=sum(aj.direct_law_for_signs(scene,ids,signs))
        if base<=0:raise AssertionError('zero-mass branch')
        cost=scene.base.sources[i].cost if i<scene.n_base else scene.probes[i-scene.n_base].cost
        value=-cost
        for s in (-1,1):
            mass=sum(aj.direct_law_for_signs(scene,ids+(i,),signs+(s,)))
            if mass>0:value+=mass/base*recurse(state.append(scene,i,s).observations)
        return value
    return recurse(state.observations)

class R20N0AKContracts(unittest.TestCase):
    def setUp(self):
        self.scene=ak.make_scene('same_role_split',random.Random(19))
        self.pair=aj.AnchorState(((0,1),(1,-1)))

    def test_real_frozen_contracts(self):
        self.assertIsInstance(self.scene.base,ag.PublicScene)
        self.assertIsInstance(self.scene,aj.AnchoredScene)
        self.assertEqual(self.scene.n_total,8)
        self.assertEqual(self.scene.base.max_reads,4)

    def test_fresh_seeds_and_protocol(self):
        self.assertEqual(len(set(ak.SEEDS)),3)
        self.assertNotIn(ak.PILOT_SEED,ak.SEEDS)
        for old in (96112011,96112029,96112047,97550111,97550129,97550147):
            self.assertNotIn(old,ak.SEEDS)
        self.assertEqual(len(ak.FAMILIES),12)
        self.assertEqual(ak.SCENES_PER_FAMILY,5)

    def test_all_families_valid_and_diverse(self):
        for family in ak.FAMILIES:
            with self.subTest(family=family):
                sc=ak.make_scene(family,random.Random(101))
                self.assertEqual(sc.n_total,8)
                self.assertEqual(len(sc.probe_groups),len(sc.base.hypotheses))
                self.assertIn(sc.base.sources[0].role,('A',))

    def test_unknown_family_rejected(self):
        with self.assertRaises(ValueError):ak.make_scene('secret',random.Random(4))

    def test_unanchored_reduces_exactly_to_frozen_ag(self):
        n=ak.no_anchor_scene(self.scene)
        for st in (aj.AnchorState(),self.pair):
            self.assertAlmostEqual(aj.exact_plan(n,st).value,ag.exact_plan(self.scene.base,ag.State(st.observations)).value,places=10)

    def test_pair_law_normalized(self):
        self.assertAlmostEqual(sum(p for _,p in ak.paired_branches(self.scene)),1.,places=10)

    def test_posterior_independent_direct_worlds(self):
        self.assertTrue(aj.verify_independent_posterior(self.scene,self.pair))
        st=aj.AnchorState(((self.scene.n_base,1),(self.scene.n_base+1,1)))
        self.assertTrue(aj.verify_independent_posterior(self.scene,st))

    def test_independent_y_posterior(self):
        for st in (self.pair,aj.AnchorState(((0,-1),(1,1),(6,1),(7,-1)))):
            self.assertAlmostEqual(independent_signed_mean(self.scene,st),aj.mean_y(self.scene,st),places=10)

    def test_independent_expected_return_against_dp(self):
        self.assertAlmostEqual(independent_policy_value(self.scene,self.pair),aj.exact_plan(self.scene,self.pair).value,places=9)

    def test_forged_terminal_mutation_detected(self):
        with patch.object(aj,'terminal',return_value=(1.5,'EXIT(UNKNOWN)')):
            with self.assertRaises(AssertionError):
                self.assertAlmostEqual(independent_policy_value(self.scene,self.pair),aj.exact_plan(self.scene,self.pair).value,places=9)

    def test_forged_posterior_mutation_detected(self):
        st=aj.AnchorState(((6,1),(7,1)))
        with patch.object(aj,'hypothesis_posterior',return_value=(.5,.5)):
            with self.assertRaisesRegex(AssertionError,'hypothesis posterior mismatch'):
                aj.verify_independent_posterior(self.scene,st)

    def test_same_initial_pair_and_strict_budgets(self):
        rec=ak.evaluate_scene(self.scene)
        self.assertLessEqual(rec['expected_additional_reads'],2.+ak.TOL)
        self.assertLessEqual(rec['expected_anchor_reads'],2.+ak.TOL)
        self.assertLessEqual(rec['any_anchor_probability'],1.+ak.TOL)

    def test_anchor_option_nonnegative_after_costs(self):
        for family in ('same_role_split','high_flip','three_hypotheses','mixed_cost'):
            rec=ak.evaluate_scene(ak.make_scene(family,random.Random(55)))
            self.assertGreaterEqual(rec['calibration_value_gain'],-ak.TOL)

    def test_known_h_is_privileged_upper_bound(self):
        r=ak.evaluate_scene(self.scene)
        self.assertGreaterEqual(r['known_h_value_gap_after_anchor'],-ak.TOL)

    def test_full_source_information_monotonicity(self):
        r=ak.evaluate_scene(self.scene)
        self.assertGreaterEqual(r['full_observation_calibration_information_gain_bits'],-ak.TOL)
        self.assertLessEqual(r['all_with_anchors_information_bits'],aj.entropy(self.scene.base.prior)+ak.TOL)

    def test_zero_flip_control(self):
        r=ak.evaluate_scene(ak.make_scene('zero_flip_control',random.Random(11)))
        self.assertAlmostEqual(r['calibration_value_gain'],0.,places=9)
        self.assertAlmostEqual(r['expected_anchor_reads'],0.,places=9)

    def test_random_probe_control(self):
        r=ak.evaluate_scene(ak.make_scene('random_probe_control',random.Random(11)))
        self.assertAlmostEqual(r['calibration_value_gain'],0.,places=9)
        self.assertAlmostEqual(r['calibration_only_information_bits'],0.,places=9)

    def test_prohibitive_cost_control(self):
        r=ak.evaluate_scene(ak.make_scene('prohibitive_cost_control',random.Random(11)))
        self.assertAlmostEqual(r['calibration_value_gain'],0.,places=9)
        self.assertAlmostEqual(r['expected_anchor_reads'],0.,places=9)

    def test_read_cost_matters(self):
        r=ak.evaluate_scene(self.scene)
        pricey=replace(self.scene,probes=(aj.CalibrationProbe(.98,.72),)*2)
        q=ak.evaluate_scene(pricey)
        self.assertGreaterEqual(r['calibration_value_gain']+ak.TOL,q['calibration_value_gain'])

    def test_no_hidden_truth_in_policy_api(self):
        self.assertEqual(len(self.scene.base.prior),2)
        self.assertFalse(hasattr(self.scene,'true_h'))
        self.assertFalse(hasattr(self.scene.base,'true_h'))

    def test_invalid_state_and_capacity_fail_closed(self):
        with self.assertRaises(ValueError):aj.AnchorState(((1,1),(0,-1))).validate(self.scene)
        with self.assertRaises(ValueError):aj.AnchorState(((0,1),(0,-1))).validate(self.scene)
        with self.assertRaises(ValueError):aj.exact_plan(self.scene,max_nodes=0)
        with self.assertRaises(RuntimeError):aj.exact_plan(self.scene,max_nodes=1)

    def test_heldout_not_used_in_pilot(self):
        result=ak.run(pilot=True)
        self.assertEqual(result['seeds'],[ak.PILOT_SEED])
        self.assertEqual(result['scenes'],len(ak.FAMILIES))
        self.assertEqual(result['scientific_disposition'],'PILOT_NONPROSPECTIVE')
        self.assertTrue(all(math.isfinite(x) for x in result['summary'].values()))

if __name__=='__main__':unittest.main()
