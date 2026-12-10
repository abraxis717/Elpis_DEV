"""Independent R20N0AD mechanics; NEVER use prospective evaluation seeds."""
import unittest
from unittest.mock import patch

from src.voi_reference import PublicSource,PublicScene,PublicState,ExactVOI
from src.n0v_independent_reference import best_pair
import n0ad_lookahead_cost_audit as ad


class LookaheadMechanics(unittest.TestCase):
    def setUp(self):
        self.heads=([0.0]*25,[0.0]*25)

    def _state(self,scene):
        pair=best_pair(scene)
        self.assertIsNotNone(pair)
        return PublicState().append(scene,pair.a,+1).append(scene,pair.b,-1)

    def test_all_candidates_match_independent_dp(self):
        for f in ('n8_informative','n12_A1_B11','n8_free_repeat','n12_cost_mixed','n8_perfect'):
            with self.subTest(f=f):
                scene=ad.ac_scene_for(17489,f)
                state=self._state(scene)
                action,q,count=ad.shortlist_root(scene,state,16)
                oracle=ExactVOI(scene,ad.MAX_NODES).solve(state).value
                self.assertAlmostEqual(q,oracle,delta=ad.EPS)
                self.assertLessEqual(count,14)

    def test_monotonicity_of_actual_root_values(self):
        scene=ad.ac_scene_for(21074,'n12_cost_mixed')
        state=self._state(scene)
        q=[ad.shortlist_root(scene,state,k)[1] for k in ad.KS]
        self.assertTrue(all(b+ad.EPS>=a for a,b in zip(q,q[1:])))

    def test_empty_and_neutral_candidates(self):
        sc=PublicScene((PublicSource('A',.92,.045),PublicSource('B',.93,.045),PublicSource('N',.5,0.0)),4)
        state=PublicState().append(sc,0,+1).append(sc,1,+1)
        action,value,count=ad.shortlist_root(sc,state,2)
        self.assertIsNone(action)
        self.assertEqual(count,0)
        self.assertAlmostEqual(value,ExactVOI(sc,ad.MAX_NODES).solve(state).value,delta=ad.EPS)

    def test_stable_tie(self):
        sc=PublicScene((PublicSource('A',.72,.04),PublicSource('B',.74,.04),
            PublicSource('A',.8,.02),PublicSource('A',.8,.02)),4)
        st=PublicState().append(sc,0,+1).append(sc,1,+1)
        ranked=ad.candidate_rank(sc,st)
        self.assertEqual(ranked,(2,3))
        self.assertEqual(ad.shortlist_root(sc,st,2)[0],2)

    def test_reject_bad_k(self):
        sc=ad.ac_scene_for(11027,'n8_informative')
        st=self._state(sc)
        for k in (0,-1,17,1.2,True,None):
            with self.subTest(k=k),self.assertRaises(ValueError):
                ad.shortlist_root(sc,st,k)

    def test_branch_parity_and_no_teacher_overreach(self):
        sc=ad.ac_scene_for(24235,'n8_informative')
        st=self._state(sc)
        ans=ad.audit_branch(sc,st,self.heads)
        self.assertLessEqual(ans['k16_regret'],ad.EPS)
        self.assertGreaterEqual(ans['learned_regret'],-ad.EPS)
        self.assertGreaterEqual(ans['k1_regret'],-ad.EPS)

    def test_mutated_analytic_q_is_rejected(self):
        sc=ad.ac_scene_for(32374,'n8_informative')
        st=self._state(sc)
        # A deliberately invalid public root value must fail the independent
        # ceiling/parity gate; a false-green mutant test is not acceptable.
        with patch.object(ad,'offline_root_q',return_value=100.0):
            with self.assertRaises(AssertionError):
                ad.audit_branch(sc,st,self.heads)

    def test_nonprospective_controls(self):
        for f in ('n7_nonintervention','n8_neutral_guard','n8_perfect','n12_max2'):
            with self.subTest(f=f):
                result=ad.audit_scene(ad.ac_scene_for(8126,f),self.heads)
                for b in result['branches']:
                    self.assertAlmostEqual(b['oracle'],b['stop'],delta=ad.EPS)

    def test_seed_key_guard(self):
        self.assertNotEqual(ad.fresh_seed(ad.STREAMS[0],ad.TARGETS[0],0),
                            ad.fresh_seed(ad.STREAMS[0],ad.TARGETS[0],1))
        for args in ((0,ad.TARGETS[0],0),(ad.STREAMS[0],'absent',0),
                     (ad.STREAMS[0],ad.TARGETS[0],ad.PER_FAMILY)):
            with self.assertRaises(ValueError):ad.fresh_seed(*args)

    def test_ticket_guard(self):
        with self.assertRaises(ValueError):ad.reserve_ticket('relative/path')

if __name__=='__main__':unittest.main()
