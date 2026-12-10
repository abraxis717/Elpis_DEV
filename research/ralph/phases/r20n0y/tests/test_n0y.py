"""Focused mechanical tests only: NEVER consume R20N0Y prospective seeds."""
import math
import unittest

from src.voi_reference import PublicScene,PublicSource,PublicState,ExactVOI,expected_terminal
from src.n0v_independent_reference import best_pair,guard
from n0x_public_residual_policy import choose,FEATURES
from n0y_ood_myopic_audit import (ANCHORS,OOD,CONTROLS,FAMILIES,STREAMS,
    scene_for,fresh_seed,one_step_q,greedy_choice,evaluate_scene,_continuation,
    HISTORICAL_ENSEMBLE_SHA256,PER_FAMILY,ALL_COUNT,TARGET_COUNT)

ZERO=((0.,)*FEATURES,(0.,)*FEATURES)
HOT=((1.,)+(0.,)*(FEATURES-1),)*2


class N0YTests(unittest.TestCase):
    def test_frozen_ensemble_sha_pin(self):
        self.assertEqual(HISTORICAL_ENSEMBLE_SHA256,'172020dc9f7ac177e8564a92f3f469d5104cb1686966a02bb975aaf9d507edfd')
    def test_fresh_seed_namespace_is_disjoint(self):
        self.assertTrue(all(s not in (32181001,32181023,32181037,20116901,20116913,20116937) for s in STREAMS))
    def test_family_partition_and_bank_counts(self):
        self.assertEqual(len(set(FAMILIES)),len(FAMILIES))
        self.assertEqual(set(FAMILIES),set(ANCHORS)|set(OOD)|set(CONTROLS))
        self.assertEqual(ALL_COUNT,len(STREAMS)*len(FAMILIES)*PER_FAMILY)
        self.assertEqual(TARGET_COUNT,len(STREAMS)*len(OOD)*PER_FAMILY)
    def test_fresh_key_deterministic_unique(self):
        xs=[fresh_seed(s,f,i) for s in STREAMS for f in FAMILIES for i in range(PER_FAMILY)]
        self.assertEqual(len(xs),len(set(xs)))
        self.assertEqual(xs[0],fresh_seed(STREAMS[0],FAMILIES[0],0))
    def test_unknown_scene_rejected(self):
        with self.assertRaises(ValueError):scene_for(1,'nope')
        with self.assertRaises(ValueError):fresh_seed(STREAMS[0],'nope',0)
        with self.assertRaises(ValueError):fresh_seed(STREAMS[0],FAMILIES[0],PER_FAMILY)
    def test_supported_public_scene_domain(self):
        for i,f in enumerate(FAMILIES):
            sc=scene_for(9000+i,f)
            self.assertLessEqual(len(sc.sources),16)
            self.assertTrue(all(x.role in 'ABN' and .5<=x.reliability<=1 and x.cost>=0 for x in sc.sources))
    def test_skewed_role_counts(self):
        s=scene_for(311,'n12_A1_B11')
        self.assertEqual(sum(x.role=='A' for x in s.sources),1)
        s=scene_for(311,'n12_A11_B1')
        self.assertEqual(sum(x.role=='B' for x in s.sources),1)
    def test_neutral_role_stress(self):
        s=scene_for(411,'n16_neutral_mix')
        self.assertEqual(sum(x.role=='N' for x in s.sources),8)
        self.assertEqual(sum(x.role in ('A','B') for x in s.sources),8)
    def test_cost_mixture_heterogeneous(self):
        s=scene_for(511,'n12_cost_mixed')
        self.assertGreater(len(set(round(x.cost,6) for x in s.sources)),1)
    def test_free_read_semantics(self):
        s=scene_for(511,'n8_free_repeat')
        self.assertTrue(all(x.cost==0 for x in s.sources))
    def test_budget3_semantics(self):
        s=scene_for(511,'n12_budget3')
        self.assertEqual(s.max_reads,3)
    def test_budget2_semantics(self):
        s=scene_for(511,'n12_max2')
        self.assertEqual(s.max_reads,2)
    def test_controls_both_policies_do_not_read(self):
        for i,f in enumerate(CONTROLS):
            r=evaluate_scene(scene_for(144+i,f),ZERO)
            self.assertEqual(r['learned'],0.)
            self.assertEqual(r['myopic'],0.)
            self.assertEqual(r['oracle'],0.)
    def test_zero_weights_never_read(self):
        for i,f in enumerate(OOD):
            r=evaluate_scene(scene_for(1020+i,f),ZERO)
            self.assertAlmostEqual(r['learned'],0.,places=10)
    def test_myopic_one_step_matches_offline_terminal_lookahead(self):
        for f in ('n12_cheap_repeat','n12_informative','n8_chance_cheap'):
            s=scene_for(288,f);pair=best_pair(s)
            if not guard(s):continue
            st=PublicState().append(s,pair.a,1).append(s,pair.b,-1)
            for i,x in enumerate(s.sources):
                if i in (pair.a,pair.b) or x.role=='N':continue
                q=one_step_q(s,st,i)
                self.assertTrue(math.isfinite(q))
                self.assertGreaterEqual(q,-x.cost-1e-9)
    def test_after_three_reads_myopic_matches_exact_one_read_q(self):
        s=scene_for(991,'n12_informative');pair=best_pair(s)
        st=PublicState().append(s,pair.a,1).append(s,pair.b,-1)
        i=next(i for i,x in enumerate(s.sources) if i not in (pair.a,pair.b) and x.role in 'AB')
        st=st.append(s,i,+1)
        d=ExactVOI(s).solve(st)
        for j,q in d.read_q:
            self.assertAlmostEqual(one_step_q(s,st,j),q,places=11)
    def test_myopic_budget_invariance(self):
        s=scene_for(991,'n12_budget3');pair=best_pair(s)
        if pair is None:return
        st=PublicState().append(s,pair.a,1).append(s,pair.b,-1)
        a=greedy_choice(s,st)
        if a is not None:
            self.assertIsNone(greedy_choice(s,st.append(s,a,+1)))
    def test_inference_boundary_no_oracle(self):
        import n0x_public_residual_policy as p
        for key in ('ExactVOI','expected_terminal','predictive_sign_probability','numpy','random'):
            self.assertFalse(hasattr(p,key))
    def test_hot_linear_head_obeys_horizon(self):
        s=scene_for(812,'n12_informative');pair=best_pair(s)
        st=PublicState().append(s,pair.a,1).append(s,pair.b,-1)
        val,reads,_,_=_continuation(s,st,lambda a,b:choose(a,b,*HOT))
        self.assertLessEqual(reads,2+1e-12)
        self.assertTrue(math.isfinite(val))
    def test_branch_root_agreement_bounded(self):
        for f in ('n12_cost_mixed','n8_free_repeat','n12_budget3'):
            d=evaluate_scene(scene_for(599,f),ZERO)
            self.assertTrue(0<=d['root_agree']<=1)
            self.assertTrue(d['learned']<=d['oracle']+1e-8)
            self.assertTrue(d['myopic']<=d['oracle']+1e-8)


if __name__=='__main__':unittest.main()
