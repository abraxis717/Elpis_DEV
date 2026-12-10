"""Nonprospective deterministic C2b identifiability mechanics and false-green tests."""
from __future__ import annotations
from itertools import product
import math
import random
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import n0ag_latent_partition_reference as ref
import n0ah_latent_dependency_value_audit as ah
import n0ai_identifiability_audit as ai


class IdentifiabilityMechanics(unittest.TestCase):
    def scene(self,name='same_role_split',seed=83):
        return ah.make_scene(name,random.Random(seed))

    def test_01_entropy_public_priors(self):
        self.assertAlmostEqual(ai.entropy((.5,.5)),1.)
        self.assertAlmostEqual(ai.entropy((1.,)),0.)
        self.assertAlmostEqual(ai.entropy((.8,.2)),.7219280948873623)

    def test_02_all_source_information_bounded(self):
        scene=self.scene()
        h=ai.full_observation_h_entropy(scene)
        self.assertGreaterEqual(h,-ai.TOL)
        self.assertLessEqual(h,ai.entropy(scene.prior)+ai.TOL)

    def test_03_direct_law_matches_posterior_for_full_patterns(self):
        # Independent direct sums in the AI reference versus frozen AG posterior.
        scene=ref.PublicScene(
            (ref.PublicSource('A',.92,.01),ref.PublicSource('B',.91,.01),
             ref.PublicSource('A',.88,.01),ref.PublicSource('B',.84,.01)),
            (ref.DependencyHypothesis((0,0,0,0),(.25,)),
             ref.DependencyHypothesis((0,1,1,0),(.25,.25))),(.5,.5),4)
        h_prior=ai.entropy(scene.prior)
        posterior_conditional=0.
        p_mass=0.
        for signs in product((-1,1),repeat=len(scene.sources)):
            obs=ref.State(tuple((i,s) for i,s in enumerate(signs)))
            # Direct predictive chain uses frozen AG but differs from AI's latent-world sum.
            p=1.
            st=ref.State()
            for i,sgn in enumerate(signs):
                prob=ref.predictive_positive(scene,st,i)
                p*=prob if sgn==1 else 1.-prob
                if p==0:break
                st=st.append(scene,i,sgn)
            if p>0.:
                p_mass+=p
                posterior_conditional+=p*ai.entropy(ref.hypothesis_posterior(scene,obs))
        self.assertAlmostEqual(p_mass,1.,places=10)
        self.assertAlmostEqual(posterior_conditional,ai.full_observation_h_entropy(scene),places=10)
        self.assertGreater(h_prior-posterior_conditional,0.)

    def test_04_observationally_unidentifiable_partition(self):
        scene=self.scene('mixed_reliability')
        record=ai.one_scene(scene)
        self.assertAlmostEqual(record['all_sources_information_bits'],0.,delta=ai.TOL)
        self.assertGreater(record['known_h_value_gap'],.01)

    def test_05_same_role_split_has_identifiable_h(self):
        record=ai.one_scene(self.scene('same_role_split'))
        self.assertGreater(record['all_sources_information_bits'],.02)
        self.assertGreater(record['information_policy_information_bits'],.01)

    def test_06_information_controller_abstains_at_zero_information(self):
        scene=self.scene('mixed_reliability')
        controller=ai.InformationPlanner(scene)
        pair=next(iter(ah.pair_outcomes(scene)))[0]
        self.assertEqual(controller.choose(pair.observations)[1],'EXIT')

    def test_07_information_policy_dominates_value_information(self):
        record=ai.one_scene(self.scene('cross_role'))
        self.assertGreaterEqual(record['information_policy_information_bits']+ai.TOL,
                                record['value_policy_information_bits'])

    def test_08_information_ceiling_monotonicity(self):
        for fam in ai.FAMILIES:
            with self.subTest(fam=fam):
                r=ai.one_scene(self.scene(fam))
                self.assertLessEqual(r['information_policy_information_bits'],r['all_sources_information_bits']+ai.TOL)
                self.assertLessEqual(r['all_sources_information_bits'],r['initial_h_entropy_bits']+ai.TOL)

    def test_09_reward_planner_dominance(self):
        record=ai.one_scene(self.scene('same_role_split'))
        self.assertGreaterEqual(record['reward_cost_of_information_policy'],-ai.TOL)

    def test_10_zero_flip_control(self):
        r=ai.one_scene(self.scene('zero_flip_control'))
        self.assertAlmostEqual(r['all_sources_information_bits'],0.,delta=ai.TOL)
        self.assertAlmostEqual(r['known_h_value_gap'],0.,delta=ai.TOL)

    def test_11_singleton_control(self):
        r=ai.one_scene(self.scene('singleton_control'))
        self.assertAlmostEqual(r['all_sources_information_bits'],0.,delta=ai.TOL)
        self.assertAlmostEqual(r['known_h_value_gap'],0.,delta=ai.TOL)

    def test_12_three_hypotheses(self):
        r=ai.one_scene(self.scene('three_hypotheses'))
        self.assertGreater(r['initial_h_entropy_bits'],1.)
        self.assertGreater(r['all_sources_information_bits'],0.)

    def test_13_invariants_decompose_information(self):
        record=ai.one_scene(self.scene('asymmetric'))
        pieces=sum(record[k] for k in ('value_policy_information_bits',
                    'unacquired_budget_information_bits','unobservable_within_budget_bits',
                    'unobservable_even_with_all_sources_bits'))
        self.assertAlmostEqual(pieces,record['initial_h_entropy_bits'],places=10)

    def test_14_mutant_full_ceiling_caught(self):
        scene=self.scene('same_role_split')
        with patch.object(ai,'full_observation_h_entropy',return_value=-1.):
            with self.assertRaisesRegex(AssertionError,'negative information/value dominance gap'):
                ai.one_scene(scene)

    def test_15_mutant_predictive_probability_caught(self):
        # Corrupt frozen predictive; independent latent-world reference catches it.
        scene=self.scene('same_role_split')
        original=ref.predictive_positive
        def broken(s,st,index):
            if len(st.observations)>=2:return 0.6
            return original(s,st,index)
        with patch.object(ref,'predictive_positive',side_effect=broken):
            with self.assertRaisesRegex(AssertionError,'independent public predictive parity failure'):
                ai.one_scene(scene)

    def test_16_node_bound_fail_closed(self):
        scene=self.scene('same_role_split')
        pair=next(iter(ah.pair_outcomes(scene)))[0]
        with patch.object(ai,'MAX_POLICY_STATES',1):
            with self.assertRaisesRegex(RuntimeError,'node bound exceeded'):
                ai.InformationPlanner(scene).choose(pair.observations)

    def test_17_fresh_bank_seeds(self):
        self.assertEqual(len(set(ai.SEEDS)),3)
        self.assertFalse(set(ai.SEEDS)&set(ah.SEEDS))
        self.assertNotIn(ai.PILOT_SEED,ai.SEEDS)
        self.assertEqual(ai.SCENES_PER_FAMILY,5)

    def test_19_observational_equivalence_target_disagreement(self):
        # All observations have the same law under H0 and H1 for the
        # role-aligned hypothesis pair, although their Y posteriors differ.
        # Independent direct-world enumeration; this is an identifiability test.
        scene=self.scene('mixed_reliability')
        self.assertEqual(len(scene.hypotheses),2)
        def moments(h_idx,signs):
            h=scene.hypotheses[h_idx]
            p=0.;ey=0.
            for a,b in product((-1,1),repeat=2):
                for flips in product((-1,1),repeat=len(h.flip_probabilities)):
                    w=.25
                    for pf,flip in zip(h.flip_probabilities,flips):
                        w*=pf if flip==-1 else 1-pf
                    for i,sign in enumerate(signs):
                        w*=ref.sensor_likelihood(scene.sources[i],sign,a,b,flips[h.groups[i]])
                    p+=w;ey+=w*a*b
            return p,ey/p if p>0 else 0.
        largest_y_disagreement=0.
        for signs in product((-1,1),repeat=len(scene.sources)):
            l0,y0=moments(0,signs)
            l1,y1=moments(1,signs)
            self.assertAlmostEqual(l0,l1,delta=3e-12)
            largest_y_disagreement=max(largest_y_disagreement,abs(y0-y1))
        self.assertGreater(largest_y_disagreement,.1)

    def test_18_bank_reservation_one_shot(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'reserve.json'
            # The frozen protocol is included in the runtime directory.
            with patch.object(ai,'__file__',str(Path(__file__).parent/'n0ai_identifiability_audit.py')):
                # write only to isolated temporary test directory
                (Path(td)/'protocol.json').write_text('{}')
                with patch.object(ai,'__file__',str(Path(td)/'n0ai_identifiability_audit.py')):
                    ai.reserve(str(out))
                    with self.assertRaisesRegex(RuntimeError,'consumed'):
                        ai.reserve(str(out))
            self.assertTrue(out.is_file())


if __name__=='__main__':unittest.main()
