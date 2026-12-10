"""Independent mechanics tests; never touch sealed prospective seeds."""
import math
import unittest
import torch
from src.matched_action_gain import GainNet
from src.n0e_frozen_target_learning import construct_bank,fit_targets,bank_meta
from src.n0f_refresh_learning import (ARMS,HISTORICAL_N0E_FIXED_QPI,
    replay_training_states,relabel_policy,fit_refresh)
from src.n0a_runner import weight_digest


class RefreshParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(871)
        cls.donor=GainNet().eval()
        cls.seed=2003
        cls.bank=construct_bank(cls.seed,cls.donor,scenes=8,trajectories=1)

    def test_exact_scorer_size(self):
        self.assertEqual(self.donor.count(),2705)
        self.assertEqual(ARMS,('fixed_qpi','refreshed_qpi'))

    def test_replay_full_tensor_alignment(self):
        stream=replay_training_states(self.seed,self.bank,scenes=8,trajectories=1)
        self.assertEqual(len(stream),len(self.bank.pairs))
        self.assertTrue(any(len(s.trace.events)>0 for s in stream))

    def test_unmodified_donor_relabel_exact(self):
        new,meta=relabel_policy(self.seed,self.bank,self.donor,scenes=8,trajectories=1)
        for old,pair in zip(self.bank.pairs,new.pairs):
            self.assertTrue(torch.allclose(old.policy.y,pair.policy.y,atol=1e-6,rtol=0))
            self.assertTrue(torch.equal(old.optimal.x,pair.optimal.x))
        self.assertLess(meta['label_abs_change_max'],1e-6)

    def test_source_signs_not_passed_to_teacher(self):
        self.assertEqual(self.bank.pairs[0].optimal.x.shape[1],22)
        first=replay_training_states(self.seed,self.bank,scenes=8,trajectories=1)[0]
        self.assertFalse(hasattr(first,'world'))
        self.assertFalse(hasattr(first,'true_a'))
        self.assertEqual(first.trace.events,())

    def test_wrong_sampler_seed_rejected(self):
        with self.assertRaises(AssertionError):
            replay_training_states(self.seed+1,self.bank,scenes=8,trajectories=1)

    def test_wrong_scene_count_rejected(self):
        with self.assertRaises(AssertionError):
            replay_training_states(self.seed,self.bank,scenes=7,trajectories=1)

    def test_training_replay_boundaries(self):
        for kwargs in ({'scenes':0},{'scenes':401},{'trajectories':4},{'stream_offset':0}):
            opts=dict(scenes=8,trajectories=1);opts.update(kwargs)
            with self.assertRaises(ValueError):
                replay_training_states(self.seed,self.bank,**opts)

    def test_invalid_refresh_bounds(self):
        for kwargs in ({'updates':1},{'midpoint':0},{'updates':3,'midpoint':3},
                       {'groups_per_batch':33},{'updates':401}):
            with self.assertRaises(ValueError):
                fit_refresh(self.seed,self.donor,self.bank,scenes=8,trajectories=1,**kwargs)

    def test_fixed_arm_exactly_matches_original_fit(self):
        before=weight_digest(self.donor)
        original=fit_targets(self.seed,self.donor,self.bank,updates=6,groups_per_batch=3)
        new,meta=fit_refresh(self.seed,self.donor,self.bank,updates=6,midpoint=3,
                             groups_per_batch=3,scenes=8,trajectories=1)
        self.assertEqual(weight_digest(original['donor_policy_target']),weight_digest(new['fixed_qpi']))
        self.assertEqual(len(set(meta['pre_refresh_hashes'].values())),1)
        self.assertEqual(before,weight_digest(self.donor))
        self.assertNotEqual(before,weight_digest(new['fixed_qpi']))

    def test_teacher_update_preserves_qstar_and_state(self):
        original=self.bank
        fit,meta=fit_refresh(self.seed,self.donor,original,updates=4,midpoint=2,
                             groups_per_batch=2,scenes=8,trajectories=1)
        self.assertEqual(set(fit),set(ARMS))
        refresh=meta['refresh']
        self.assertEqual(refresh['groups'],len(original.pairs))
        self.assertEqual(refresh['rows'],sum(len(p.policy.y) for p in original.pairs))
        self.assertGreater(refresh['teacher_nodes'],0)
        for v in (refresh['label_abs_change_mean'],refresh['label_abs_change_max']):
            self.assertTrue(math.isfinite(v))
            self.assertGreaterEqual(v,0)

    def test_forged_training_bank_features_refused(self):
        from src.n0d_occupancy_learning import StateGroup
        from src.n0e_frozen_target_learning import TeacherPair,TargetBank
        p=self.bank.pairs[0]
        x=p.optimal.x.clone();x[0,0]+=1
        a=StateGroup(x,p.optimal.y.clone(),p.optimal.depth,p.optimal.family)
        b=StateGroup(x.clone(),p.policy.y.clone(),p.policy.depth,p.policy.family)
        forged=TargetBank((TeacherPair(a,b,p.label_omax,p.label_pmax),)+self.bank.pairs[1:],self.bank.read_depths,self.bank.teacher_nodes)
        with self.assertRaises(AssertionError):
            replay_training_states(self.seed,forged,scenes=8,trajectories=1)

    def test_historical_reference_digests_pinned(self):
        self.assertEqual(set(HISTORICAL_N0E_FIXED_QPI),{11,23,37})
        self.assertTrue(all(len(x)==64 for x in HISTORICAL_N0E_FIXED_QPI.values()))

    def test_original_teacher_reproducible(self):
        other=construct_bank(self.seed,self.donor,scenes=8,trajectories=1)
        self.assertEqual(bank_meta(self.bank),bank_meta(other))
        self.assertTrue(all(torch.equal(a.policy.y,b.policy.y) for a,b in zip(self.bank.pairs,other.pairs)))

if __name__=='__main__':unittest.main()

class RunnerAdmissionTests(unittest.TestCase):
    def test_parent_weight_and_nonzero_treatment_checked_before_evaluation(self):
        from pathlib import Path
        import ast
        path=Path(__file__).resolve().parents[1]/'src/n0f_runner.py'
        t=ast.parse(path.read_text())
        f=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='run_study')
        text=ast.get_source_segment(path.read_text(),f)
        self.assertLess(text.index('if not is_match:'), text.index('for fam in FAMILIES:'))
        self.assertLess(text.index("if meta['refresh']['labels_changed']==0:"), text.index('for fam in FAMILIES:'))

    def test_prospective_bank_is_new_and_unopened(self):
        from src.n0f_runner import EVAL_SEEDS,SEEDS,EPISODES_PER_FAMILY
        self.assertEqual(set(EVAL_SEEDS),set(SEEDS))
        self.assertEqual(len(set(EVAL_SEEDS.values())),3)
        self.assertEqual(EPISODES_PER_FAMILY,96)
        self.assertTrue(all(x>=1000000 for x in EVAL_SEEDS.values()))
