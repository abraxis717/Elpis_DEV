"""Nonprospective, fixed-fixture tests. Never touch R20N0AA evaluation streams."""
from __future__ import annotations
import math,random,unittest
import numpy as np
from src.voi_reference import PublicState,PublicScene,PublicSource,ExactVOI,expected_terminal
from src.n0v_independent_reference import best_pair,guard
from n0x_public_residual_policy import choose,FEATURES
from n0y_ood_myopic_audit import one_step_q,greedy_choice
from n0z_horizon_policy import choose_horizon
from n0aa_public_last_read import one_read_value,choose_last_public,choose_hybrid
from n0aa_last_read_study import (STREAMS,ALL_FAMILIES,TARGETS,ZERO,BUDGET4,
    PER_FAMILY,SCENES,TARGET_SCENES,scene_for,key,evaluate_scene)

ZERO_HEADS=(np.zeros(FEATURES),np.zeros(FEATURES))
HIGH_HEADS=(np.array([1.]*1+[0.]*(FEATURES-1)),)*2

class PublicFinalTests(unittest.TestCase):
    def test_fresh_banks_fixed_cardinality(self):
        self.assertEqual(len(STREAMS),3)
        self.assertEqual(len(ALL_FAMILIES),24)
        self.assertEqual(len(TARGETS),20)
        self.assertEqual(SCENES,1008)
        self.assertEqual(TARGET_SCENES,720)
    def test_key_is_unique_for_every_scheduled_scene(self):
        keys=[key(s,f,i,b) for s in STREAMS for f,b in
              [(f,3) for f in ALL_FAMILIES]+[(f,4) for f in BUDGET4] for i in range(PER_FAMILY)]
        self.assertEqual(len(set(keys)),SCENES)
    def test_invalid_key_rejected(self):
        for arg in ((1122,TARGETS[0],0,3),(STREAMS[0],TARGETS[0],13,3),
                    (STREAMS[0],TARGETS[0],0,5),(STREAMS[0],'unknown',0,3)):
            with self.assertRaises(ValueError):key(*arg)
    def test_zero_controls_are_supported(self):
        for i,f in enumerate(ZERO):
            sc=scene_for(910010+i,f)
            d=evaluate_scene(sc,ZERO_HEADS,np.zeros(FEATURES))
            self.assertAlmostEqual(d['oracle'],0.,places=10)
            self.assertAlmostEqual(d['all_last_public_opt'],0.,places=10)
    def test_source_count_and_horizon_bound(self):
        for i,f in enumerate(ALL_FAMILIES):
            sc=scene_for(440040+i,f)
            self.assertLessEqual(len(sc.sources),16)
            self.assertLessEqual(sc.max_reads,3)
    def test_4read_same_public_sources(self):
        for i,f in enumerate(BUDGET4):
            a=scene_for(901110+i,f,3)
            b=scene_for(901110+i,f,4)
            self.assertEqual(a.sources,b.sources)
            self.assertEqual(a.max_reads,3)
            self.assertEqual(b.max_reads,4)
    def test_last_q_independent_one_step_parity(self):
        for k in range(14):
            f=TARGETS[k]
            sc=scene_for(930001+k,f)
            p=best_pair(sc)
            if p is None or not guard(sc):continue
            for sa in (-1,1):
                for sb in (-1,1):
                    st=PublicState().append(sc,p.a,sa).append(sc,p.b,sb)
                    for j,s in enumerate(sc.sources):
                        if j in (p.a,p.b) or s.role=='N':continue
                        self.assertAlmostEqual(one_read_value(sc,st,j),one_step_q(sc,st,j),places=10)
                    self.assertEqual(choose_last_public(sc,st,.005),greedy_choice(sc,st))
    def test_last_opt_matches_offline_teacher(self):
        for k in range(9):
            sc=scene_for(981220+k,TARGETS[k]);p=best_pair(sc)
            if p is None or not guard(sc):continue
            for a in (-1,1):
                for b in (-1,1):
                    st=PublicState().append(sc,p.a,a).append(sc,p.b,b)
                    action=choose_last_public(sc,st,0.)
                    exact=ExactVOI(sc,4000).solve(st)
                    if action is None:
                        self.assertLessEqual(exact.value-expected_terminal(sc,st)[0],1e-10)
                    else:
                        self.assertAlmostEqual(one_read_value(sc,st,action),exact.value,places=10)
    def test_four_read_root_remains_original_for_all_arms(self):
        for k,f in enumerate(BUDGET4):
            sc=scene_for(800100+k,f,4);p=best_pair(sc)
            if p is None or not guard(sc):continue
            for a in (-1,1):
                for b in (-1,1):
                    st=PublicState().append(sc,p.a,a).append(sc,p.b,b)
                    for arm in ('legacy','budget3_public','all_last_public_005','all_last_public_opt'):
                        self.assertEqual(choose_hybrid(sc,st,HIGH_HEADS,arm),choose(sc,st,*HIGH_HEADS))
    def test_budget3_public_does_not_change_four_read_any_stage(self):
        sc=scene_for(800201,BUDGET4[0],4);p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,-1)
        self.assertEqual(choose_hybrid(sc,st,HIGH_HEADS,'budget3_public'),choose(sc,st,*HIGH_HEADS))
        j=next(j for j in range(len(sc.sources)) if j not in (p.a,p.b))
        st3=st.append(sc,j,+1)
        self.assertEqual(choose_hybrid(sc,st3,HIGH_HEADS,'budget3_public'),choose(sc,st3,*HIGH_HEADS))
    def test_public_replaces_only_single_remaining_read(self):
        sc=scene_for(801001,'n12_budget3');p=best_pair(sc)
        st=PublicState().append(sc,p.a,+1).append(sc,p.b,-1)
        self.assertEqual(choose_hybrid(sc,st,HIGH_HEADS,'all_last_public_opt'),choose_last_public(sc,st))
    def test_neutral_source_rejected_in_q(self):
        sc=PublicScene(tuple([PublicSource('A',.96,.045),PublicSource('B',.94,.045)]+[PublicSource('N',.5,.0)]*6),3)
        st=PublicState().append(sc,0,+1).append(sc,1,-1)
        with self.assertRaises(ValueError):one_read_value(sc,st,2)
        self.assertIsNone(choose_last_public(sc,st))
    def test_invalid_read_index_rejected(self):
        sc=scene_for(810001,TARGETS[0]);p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,1)
        with self.assertRaises(ValueError):one_read_value(sc,st,p.a)
        with self.assertRaises(ValueError):one_read_value(sc,st,999)
    def test_invalid_margin_rejected(self):
        sc=scene_for(810002,TARGETS[0]);p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,1)
        for x in (-.01,float('nan'),float('inf')):
            with self.assertRaises(ValueError):choose_last_public(sc,st,x)
    def test_wrong_head_shape_rejected(self):
        sc=scene_for(810003,TARGETS[0]);p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,1)
        with self.assertRaises(ValueError):choose_hybrid(sc,st,([0.],[0.]))
    def test_unknown_arm_rejected(self):
        sc=scene_for(810004,TARGETS[0]);p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,1)
        with self.assertRaises(ValueError):choose_hybrid(sc,st,ZERO_HEADS,'mystery')
    def test_exhausted_budget_never_reads(self):
        sc=scene_for(810005,'n12_max2')
        p=best_pair(sc)
        if p:
            st=PublicState().append(sc,p.a,1).append(sc,p.b,-1)
            self.assertIsNone(choose_last_public(sc,st))
    def test_perfect_information_zero_read(self):
        sc=scene_for(810006,'n8_perfect');p=best_pair(sc)
        if p:
            st=PublicState().append(sc,p.a,1).append(sc,p.b,-1)
            self.assertIsNone(choose_last_public(sc,st))
    def test_public_head_has_no_oracle_import(self):
        import inspect,n0aa_public_last_read as module
        code=inspect.getsource(module)
        self.assertNotIn('from src.voi_reference import',code)
        self.assertNotIn('ExactVOI(',code)
        self.assertNotIn('torch',code)
    def test_pilot_fixture_value_bounds(self):
        for k in range(5):
            sc=scene_for(820001+k,TARGETS[k]);d=evaluate_scene(sc,ZERO_HEADS,np.zeros(FEATURES))
            self.assertGreaterEqual(d['oracle']+1e-9,d['all_last_public_opt'])
            self.assertGreaterEqual(d['all_last_public_opt']+1e-9,d['trained_z'])

if __name__=='__main__':unittest.main()
