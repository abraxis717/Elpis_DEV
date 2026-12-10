"""R20N0AB fixed-fixture regression tests only; prospective streams unopened."""
from __future__ import annotations
import unittest
import numpy as np
import n0aa_last_read_study as aa
import n0ab_last_read_study as ab
from src.voi_reference import PublicState
from src.n0v_independent_reference import best_pair,guard
from n0x_public_residual_policy import FEATURES,choose
from n0aa_public_last_read import choose_hybrid,choose_last_public
from n0y_ood_myopic_audit import greedy_choice

ZERO=(np.zeros(FEATURES),np.zeros(FEATURES))

class ComparatorScopeTests(unittest.TestCase):
    def test_new_bank_disjoint_from_aa(self):
        self.assertTrue(set(ab.STREAMS).isdisjoint(set(aa.STREAMS)))
        self.assertEqual(ab.SCENES,1008)
        self.assertEqual(ab.TARGET_SCENES,720)
        self.assertEqual(ab.PER_FAMILY,12)

    def test_key_scope_and_unique(self):
        keys=[]
        for s in ab.STREAMS:
            for f in ab.ALL_FAMILIES:
                keys.extend(ab.key(s,f,i,3) for i in range(ab.PER_FAMILY))
            for f in ab.BUDGET4:
                keys.extend(ab.key(s,f,i,4) for i in range(ab.PER_FAMILY))
        self.assertEqual(len(keys),1008)
        self.assertEqual(len(set(keys)),1008)
        with self.assertRaises(ValueError):ab.key(aa.STREAMS[0],ab.TARGETS[0],0,3)

    def test_old_four_read_assertion_is_false(self):
        sc=ab.scene_for(10002,'n8_informative',4)
        # This fixed nonprospective fixture forces the frozen root to EXIT,
        # while public greedy chooses a profitable third READ.
        old=aa.evaluate_scene
        with self.assertRaisesRegex(AssertionError,'public one-step choice must dominate'):
            old(sc,ZERO,np.zeros(FEATURES))
        val=ab.evaluate_scene(sc,ZERO,np.zeros(FEATURES))
        self.assertEqual(val['all_last_public_opt'],0.)
        self.assertGreater(val['myopic'],0.05)
        self.assertAlmostEqual(val['legacy'],0.,places=11)

    def test_strict_budget3_optimality_preserved(self):
        for seed,f in ((126101,'n8_informative'),(126102,'n12_cheap_repeat'),(126103,'n12_budget3'),(126104,'n12_precise')):
            sc=ab.scene_for(seed,f,3)
            d=ab.evaluate_scene(sc,ZERO,np.zeros(FEATURES))
            self.assertLessEqual(abs(d['all_last_public_opt']-d['oracle']),5e-10)
            self.assertGreaterEqual(d['all_last_public_opt']+5e-10,d['myopic'])

    def test_shared_root_last_action_dominates(self):
        for k,f in enumerate(ab.BUDGET4):
            sc=ab.scene_for(127001+k,f,4)
            d=ab.evaluate_scene(sc,ZERO,np.zeros(FEATURES))
            for arm in ('legacy','trained_z','budget3_public'):
                self.assertGreaterEqual(d['all_last_public_opt']+5e-10,d[arm])

    def test_four_read_root_invariant(self):
        forced=np.zeros(FEATURES); forced[0]=0.7
        h=(forced,forced)
        for k,f in enumerate(ab.BUDGET4):
            sc=ab.scene_for(129001+k,f,4)
            p=best_pair(sc)
            if p is None or not guard(sc):continue
            for sa in (-1,1):
                for sb in (-1,1):
                    st=PublicState().append(sc,p.a,sa).append(sc,p.b,sb)
                    expected=choose(sc,st,*h)
                    for arm in ('legacy','budget3_public','all_last_public_005','all_last_public_opt'):
                        self.assertEqual(choose_hybrid(sc,st,h,arm),expected)

    def test_negative_controls_exact_zero(self):
        for k,f in enumerate(ab.ZERO):
            sc=ab.scene_for(128100+k,f,3)
            result=ab.evaluate_scene(sc,ZERO,np.zeros(FEATURES))
            for arm in ('legacy','trained_z','budget3_public','all_last_public_005','all_last_public_opt','myopic','oracle'):
                self.assertAlmostEqual(result[arm],0.,places=11)


    def test_nonprospective_four_read_stress(self):
        # This is deliberately NOT the fresh AB evaluation seed schedule.
        # Use both a permanently exiting and a forced-reading root.
        forced=np.zeros(FEATURES);forced[0]=0.7
        for heads in (ZERO,(forced,forced)):
            for fi,family in enumerate(ab.BUDGET4):
                for k in range(10):
                    sc=ab.scene_for(930000+fi*101+k,family,4)
                    d=ab.evaluate_scene(sc,heads,np.zeros(FEATURES))
                    self.assertGreaterEqual(d['all_last_public_opt']+5e-10,d['legacy'])
                    self.assertGreaterEqual(d['all_last_public_opt']+5e-10,d['trained_z'])
                    self.assertAlmostEqual(d['budget3_public'],d['legacy'],places=10)

    def test_aa_production_code_is_unchanged(self):
        # Direct import of the existing AA inference implementation.
        self.assertEqual(choose_last_public.__module__,'n0aa_public_last_read')
        import inspect,n0aa_public_last_read as inf
        text=inspect.getsource(inf)
        self.assertNotIn('ExactVOI',text)
        self.assertNotIn('torch',text)

if __name__=='__main__':unittest.main()
