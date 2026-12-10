"""R20N0Z: exclusively mechanical tests. NEVER run new prospective seeds."""
from __future__ import annotations
import math,unittest
import numpy as np
from src.voi_reference import PublicState
from src.n0v_independent_reference import best_pair
from n0x_public_residual_policy import choose,FEATURES,_features
from n0y_ood_myopic_audit import one_step_q
from n0z_horizon_policy import choose_horizon
from n0z_horizon_study import (scene_for,key,train_last_head,eval_scene,
  TARGETS,TRAIN_FAMILIES,FOUR_READ_CONTROLS,ZERO_CONTROLS,
  EVAL_STREAMS,TRAIN_STREAMS,EVAL_PER_FAMILY,TRAIN_PER_FAMILY)

ZERO=(np.zeros(FEATURES),np.zeros(FEATURES))
HOT=(np.array([1.0]+[0.]*(FEATURES-1)),)*2

class TestZ(unittest.TestCase):
    def test_training_bank_distinct_from_evaluation_bank(self):
        self.assertFalse(set(TRAIN_STREAMS)&set(EVAL_STREAMS))
    def test_evaluation_bank_unique_and_bounded(self):
        ids=[key(s,f,i,True) for s in EVAL_STREAMS for f in TARGETS+ZERO_CONTROLS for i in range(EVAL_PER_FAMILY)]
        self.assertEqual(len(ids),len(set(ids)))
    def test_bank_rejects_other_seeds(self):
        with self.assertRaises(ValueError):key(TRAIN_STREAMS[0],TARGETS[0],0,True)
        with self.assertRaises(ValueError):key(EVAL_STREAMS[0],TARGETS[0],0,False)
    def test_bank_rejects_out_of_bounds(self):
        with self.assertRaises(ValueError):key(EVAL_STREAMS[0],TARGETS[0],EVAL_PER_FAMILY,True)
        with self.assertRaises(ValueError):key(TRAIN_STREAMS[0],TARGETS[0],-1,False)
    def test_duplicate_family_checks(self):
        self.assertEqual(len(set(TARGETS)),len(TARGETS))
        self.assertEqual(len(set(TRAIN_FAMILIES)),len(TRAIN_FAMILIES))
    def test_budget3_and_4_matched_source_metadata(self):
        for f in FOUR_READ_CONTROLS:
            x=scene_for(101,f);y=scene_for(101,f,False)
            self.assertEqual(x.sources,y.sources)
            self.assertEqual(x.max_reads,3)
            self.assertEqual(y.max_reads,4)
    def test_exhausted_control_remains_two(self):
        self.assertEqual(scene_for(100,'n12_max2').max_reads,2)
    def test_odd_heldout_cardinality(self):
        self.assertEqual(len(scene_for(102,'n9_informative_heldout').sources),9)
        self.assertEqual(len(scene_for(103,'n13_informative_heldout').sources),13)
    def test_root_legacy_policy_unchanged_budget4(self):
        for f in FOUR_READ_CONTROLS:
            sc=scene_for(400,f,False);p=best_pair(sc)
            if p is None:continue
            for a in (-1,1):
                for b in (-1,1):
                    st=PublicState().append(sc,p.a,a).append(sc,p.b,b)
                    for arm in ('legacy','reuse_last','trained_final'):
                        self.assertEqual(choose(sc,st,*HOT),choose_horizon(sc,st,HOT,arm,HOT[0]))
    def test_final_head_only_when_one_read_left(self):
        sc=scene_for(127,'n12_budget3');p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,-1)
        self.assertEqual(choose_horizon(sc,st,HOT,'reuse_last'),choose(sc,st,HOT[1],HOT[1]))
    def test_zero_head_stops(self):
        sc=scene_for(128,'n12_budget3');p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,1)
        self.assertIsNone(choose_horizon(sc,st,ZERO,'trained_final',ZERO[0]))
    def test_wrong_arm_rejected(self):
        sc=scene_for(129,'n12_budget3')
        with self.assertRaises(ValueError):choose_horizon(sc,PublicState(),ZERO,'unknown')
    def test_wrong_final_shape_rejected(self):
        sc=scene_for(130,'n12_budget3');p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,1)
        with self.assertRaises(ValueError):choose_horizon(sc,st,ZERO,'trained_final',[0.])
    def test_all_control_families_zero(self):
        for i,f in enumerate(ZERO_CONTROLS):
            r=eval_scene(scene_for(240+i,f),ZERO,ZERO[0])
            self.assertAlmostEqual(r['oracle'],0.,places=10)
            self.assertAlmostEqual(r['trained_final'],0.,places=10)
    def test_exact_budget3_teacher_matches_one_step(self):
        sc=scene_for(256,'n12_budget3');p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,-1)
        from src.voi_reference import ExactVOI,expected_terminal
        d=ExactVOI(sc).solve(st);stop=expected_terminal(sc,st)[0]
        for j,q in d.read_q:
            self.assertAlmostEqual(q-stop,one_step_q(sc,st,j)-stop,places=10)
    def test_budget3_root_head_does_not_consume_fourth(self):
        sc=scene_for(192,'n12_budget3');x=eval_scene(sc,HOT,HOT[0])
        self.assertLessEqual(x['reads_trained'],1.)
    def test_budget4_same_value_on_pilot_scene(self):
        sc=scene_for(190,'n8_informative',False)
        x=eval_scene(sc,HOT,HOT[0])
        self.assertAlmostEqual(x['legacy'],x['trained_final'],places=10)
    def test_cheap_family_nonnegative_offline_ceiling(self):
        sc=scene_for(193,'n12_cheap_repeat')
        x=eval_scene(sc,ZERO,ZERO[0]);self.assertTrue(x['oracle']>=0)
    def test_pilot_training_budget_and_finite(self):
        w,meta=train_last_head(per_family=1)
        self.assertEqual(w.shape,(FEATURES,));self.assertFalse(w.flags.writeable)
        self.assertTrue(np.isfinite(w).all());self.assertTrue(meta['head']['n']>0)
    def test_all_sign_branches_budget4_root_and_continuation_parity(self):
        sc=scene_for(811,'n12_informative',False);pair=best_pair(sc)
        for a in (-1,1):
            for b in (-1,1):
                st=PublicState().append(sc,pair.a,a).append(sc,pair.b,b)
                for arm in ('legacy','reuse_last','trained_final'):
                    self.assertEqual(choose_horizon(sc,st,HOT,arm,HOT[0]),choose(sc,st,*HOT))
                third=next(i for i,x in enumerate(sc.sources) if i not in (pair.a,pair.b) and x.role in 'AB')
                for c in (-1,1):
                    s3=st.append(sc,third,c)
                    for arm in ('legacy','reuse_last','trained_final'):
                        self.assertEqual(choose_horizon(sc,s3,HOT,arm,HOT[0]),choose(sc,s3,*HOT))
    def test_budget3_abstains_after_third_read(self):
        sc=scene_for(815,'n12_budget3');pair=best_pair(sc)
        st=PublicState().append(sc,pair.a,1).append(sc,pair.b,1)
        third=next(i for i,x in enumerate(sc.sources) if i not in (pair.a,pair.b) and x.role in 'AB')
        s3=st.append(sc,third,1)
        for arm in ('legacy','reuse_last','trained_final'):
            self.assertIsNone(choose_horizon(sc,s3,HOT,arm,HOT[0]))
    def test_neutral_cannot_be_selected(self):
        sc=scene_for(816,'n16_neutral_mix');pair=best_pair(sc)
        st=PublicState().append(sc,pair.a,1).append(sc,pair.b,-1)
        i=choose_horizon(sc,st,HOT,'trained_final',HOT[0])
        self.assertIsNone(i) if i is None else self.assertIn(sc.sources[i].role,('A','B'))
    def test_no_fourth_read_on_two_read_budget(self):
        sc=scene_for(817,'n12_max2');p=best_pair(sc)
        st=PublicState().append(sc,p.a,1).append(sc,p.b,-1)
        for arm in ('legacy','reuse_last','trained_final'):
            self.assertIsNone(choose_horizon(sc,st,HOT,arm,HOT[0]))
    def test_new_inference_module_no_offline_oracles(self):
        import n0z_horizon_policy as x
        for name in ('ExactVOI','expected_terminal','one_step_q','fit','numpy','random'):
            self.assertFalse(hasattr(x,name))
    def test_public_features_do_not_carry_max_reads(self):
        s3=scene_for(197,'n12_budget3');s4=scene_for(197,'n12_budget3',False)
        pair=best_pair(s3);st=PublicState().append(s3,pair.a,1).append(s3,pair.b,1)
        j=next(i for i,x in enumerate(s3.sources) if i not in (pair.a,pair.b) and x.role in 'AB')
        self.assertEqual(_features(s3,st,j),_features(s4,st,j))

if __name__=='__main__':unittest.main()
