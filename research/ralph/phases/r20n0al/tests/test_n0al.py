"""Independent, deterministic nonprospective R20N0AL contracts."""
import math
import random
import unittest
from dataclasses import replace
from functools import lru_cache
from unittest.mock import patch

import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj
import n0ak_calibration_value_diagnostic as ak
import n0al_probe_frontier as al


def external_rollout_value(scene,state):
    """Policy from frozen AJ, return independently from raw latent-world law."""
    @lru_cache(maxsize=1024)
    def recurse(obs):
        st=aj.AnchorState(obs)
        action=aj.exact_plan(scene,st).action
        if action=='EXIT(UNKNOWN)':return ag.UNKNOWN
        if action.startswith('EXIT('):
            indices=tuple(i for i,_ in st.observations)
            signs=tuple(sign for _,sign in st.observations)
            mass=sum(aj.direct_law_for_signs(scene,indices,signs))
            weighted=0.
            # independent enumeration includes (A,B) rather than production mean_y
            from itertools import product
            for h,hyp in enumerate(scene.base.hypotheses):
                for a,b in product((-1,1),repeat=2):
                    for flips in product((-1,1),repeat=len(hyp.flip_probabilities)):
                        w=scene.base.prior[h]*.25
                        for p,f in zip(hyp.flip_probabilities,flips):w*=p if f==-1 else 1-p
                        for idx,sgn in zip(indices,signs):
                            if idx<scene.n_base:
                                src=scene.base.sources[idx]
                                if src.role=='N':w*=.5
                                else:w*=src.intrinsic_accuracy if sgn==(a if src.role=='A' else b)*flips[hyp.groups[idx]] else 1-src.intrinsic_accuracy
                            else:
                                j=idx-scene.n_base
                                probe=scene.probes[j]
                                w*=probe.accuracy if sgn==flips[scene.probe_groups[h][j]] else 1-probe.accuracy
                        weighted+=w*a*b
            if mass<=0:raise AssertionError('zero-mass branch')
            return weighted/mass*(1 if action=='EXIT(+1)' else -1)
        index=int(action[5:-1]);ids=tuple(i for i,_ in st.observations);signs=tuple(s for _,s in st.observations)
        base=sum(aj.direct_law_for_signs(scene,ids,signs))
        cost=scene.base.sources[index].cost if index<scene.n_base else scene.probes[index-scene.n_base].cost
        value=-cost
        for sign in (-1,1):
            p=sum(aj.direct_law_for_signs(scene,ids+(index,),signs+(sign,)))/base
            if p>0:value+=p*recurse(st.append(scene,index,sign).observations)
        return value
    return recurse(state.observations)

class R20N0ALContracts(unittest.TestCase):
    def setUp(self):
        self.scene=ak.make_scene('cross_role',random.Random(42))
        self.state=aj.AnchorState(((0,1),(1,-1)))

    def test_authentic_frozen_interfaces(self):
        self.assertIsInstance(self.scene.base,ag.PublicScene)
        self.assertIsInstance(self.scene,aj.AnchoredScene)
        self.assertEqual(self.scene.n_total,8)
        self.assertEqual(self.scene.base.max_reads,4)

    def test_clean_seed_separation(self):
        self.assertEqual(len(set(al.SEEDS)),3)
        self.assertNotIn(al.PILOT_SEED,al.SEEDS)
        self.assertTrue(set(al.SEEDS).isdisjoint(set(ak.SEEDS)))
        self.assertTrue(set(al.SEEDS).isdisjoint({97550111,97550129,97550147,96112011,96112029,96112047}))

    def test_grid_strictly_ordered(self):
        self.assertEqual(al.COST_GRID,tuple(sorted(set(al.COST_GRID))))
        self.assertEqual(al.COST_GRID[0],0.)
        self.assertIn(.012,al.COST_GRID)

    def test_cost_substitution_no_retarget(self):
        alt=al.with_probe_spec(self.scene,.03)
        self.assertEqual(alt.base,self.scene.base)
        self.assertEqual(alt.probe_groups,self.scene.probe_groups)
        self.assertEqual(tuple(p.cost for p in alt.probes),(.03,.03))
        self.assertEqual(tuple(p.accuracy for p in alt.probes),tuple(p.accuracy for p in self.scene.probes))

    def test_nearperfect_probe_substitution(self):
        alt=al.with_probe_spec(self.scene,0.,al.NEARPERFECT_ACCURACY)
        self.assertEqual(tuple(p.accuracy for p in alt.probes),(al.NEARPERFECT_ACCURACY,al.NEARPERFECT_ACCURACY))
        self.assertEqual(tuple(p.cost for p in alt.probes),(0.,0.))

    def test_invalid_probe_spec_rejected(self):
        for c in (-1.,float('nan'),float('inf')):
            with self.subTest(cost=c),self.assertRaises(ValueError):al.with_probe_spec(self.scene,c)
        with self.assertRaises(ValueError):al.with_probe_spec(self.scene,0.,.4)
        with self.assertRaises(ValueError):al.with_probe_spec(self.scene,0.,float('nan'))

    def test_c2b_no_anchor_parity(self):
        s=ak.no_anchor_scene(self.scene)
        a=aj.exact_plan(s,self.state).value
        b=ag.exact_plan(self.scene.base,ag.State(self.state.observations)).value
        self.assertAlmostEqual(a,b,places=10)

    def test_real_source_posterior_independent_reference(self):
        self.assertTrue(aj.verify_independent_posterior(self.scene,self.state))
        self.assertTrue(aj.verify_independent_posterior(al.with_probe_spec(self.scene,0.,al.NEARPERFECT_ACCURACY),self.state))

    def test_replay_expected_reward_world_enumeration(self):
        for c in (0.,.012,.096):
            s=al.with_probe_spec(self.scene,c)
            self.assertAlmostEqual(external_rollout_value(s,self.state),aj.exact_plan(s,self.state).value,places=9)

    def test_forged_terminal_mutant_detected(self):
        with patch.object(aj,'terminal',return_value=(1.2,'EXIT(UNKNOWN)')):
            with self.assertRaises(AssertionError):
                self.assertAlmostEqual(external_rollout_value(self.scene,self.state),aj.exact_plan(self.scene,self.state).value,places=9)

    def test_forged_predictive_mutant_detected(self):
        with patch.object(aj,'predictive_positive',return_value=0.0):
            with self.assertRaises(AssertionError):
                self.assertAlmostEqual(external_rollout_value(self.scene,self.state),aj.exact_plan(self.scene,self.state).value,places=8)

    def test_cost_monotonic_and_budget(self):
        r=al.evaluate_scene(self.scene)
        vals=[r[al.arm_key(c)]['postpair_gain_over_no_probes'] for c in al.COST_GRID]
        self.assertTrue(all(a+al.TOL>=b for a,b in zip(vals,vals[1:])))
        self.assertTrue(all(r[k]['expected_additional_reads']<=2+al.TOL for k in r))

    def test_nearperfect_free_weakly_dominates_current_zero_cost(self):
        r=al.evaluate_scene(self.scene)
        self.assertGreaterEqual(r[al.NEARPERFECT_FREE]['postpair_gain_over_no_probes']+al.TOL,r[al.arm_key(0.)]['postpair_gain_over_no_probes'])

    def test_cost_accounting_and_optionality(self):
        r=al.evaluate_scene(self.scene)
        for c in al.COST_GRID:
            a=r[al.arm_key(c)]
            self.assertAlmostEqual(a['expected_anchor_cost'],a['expected_anchor_reads']*c,places=9)
            self.assertGreaterEqual(a['postpair_gain_over_no_probes'],-al.TOL)

    def test_zero_flip_no_calibration_value(self):
        r=al.evaluate_scene(ak.make_scene('zero_flip_control',random.Random(10)))
        self.assertTrue(all(abs(x['postpair_gain_over_no_probes'])<=al.TOL for x in r.values()))

    def test_random_probes_do_not_help_at_any_price(self):
        r=al.evaluate_scene(ak.make_scene('random_probe_control',random.Random(10)))
        for c in al.COST_GRID:
            a=r[al.arm_key(c)]
            self.assertAlmostEqual(a['postpair_gain_over_no_probes'],0.,places=9)
            self.assertAlmostEqual(a['expected_anchor_reads'],0.,places=9)

    def test_pilot_unconsumed_seeds_and_counts(self):
        result=al.run(pilot=True)
        self.assertEqual(result['seeds'],[al.PILOT_SEED])
        self.assertEqual(result['scenes'],len(al.FAMILIES))
        self.assertEqual(result['scientific_disposition'],'PILOT_NONPROSPECTIVE')
        self.assertTrue(all(math.isfinite(d['postpair_gain_over_no_probes']) for d in result['summary'].values()))

    def test_complete_family_roster(self):
        self.assertEqual(len(al.FAMILIES),11)
        self.assertTrue(al.CONTROLS.issubset(set(al.FAMILIES)))
        self.assertNotIn('prohibitive_cost_control',al.FAMILIES)

    def test_bank_not_created_by_pilot(self):
        self.assertFalse(hasattr(al,'_bank_reserved'))
        self.assertEqual(len(al.SEEDS),3)

if __name__=='__main__':unittest.main()
