"""Prospective-split hygiene, aggregation and gate regression tests."""
import math
import unittest
import torch
from src.n0e_runner import (
    SEEDS,EVAL_SEEDS,COUNT,NAMES,aggregate,eval_arms,promotion_gate,
    seed_interval,report,
)
from src.n0e_frozen_target_learning import ARMS
from src.matched_action_gain import GainNet,FAMILIES


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(30)
        cls.models={k:GainNet().eval() for k in NAMES}

    def test_seed_split_uniqueness(self):
        self.assertEqual(len(set(EVAL_SEEDS.values())),3)
        self.assertTrue(all(v not in (811911,821923,831937,481911,581923,681937) for v in EVAL_SEEDS.values()))
        self.assertEqual(tuple(SEEDS),(11,23,37))

    def test_model_set_invalid_rejected(self):
        with self.assertRaises(ValueError):eval_arms({'bad':GainNet()},101991,count=2,families=('strong',))

    def test_paired_worlds_and_full_metric_set(self):
        rows=eval_arms(self.models,101991,count=3,families=('strong',))
        self.assertEqual(len(rows),3)
        r=rows[0]
        for name in NAMES:
            self.assertIn(name,r)
            self.assertIn(name+'_overread',r)
            self.assertIn(name+'_wrong_address',r)
            self.assertIn(name+'_root_action_regret',r)
            self.assertGreaterEqual(r[name+'_reads'],0)
            self.assertLessEqual(r[name+'_reads'],4)

    def test_aggregation_deltas_sign(self):
        rows=eval_arms(self.models,101991,count=3,families=('mixed',))
        d=aggregate(rows)['mixed']
        self.assertAlmostEqual(d['delta_policy_vs_optimal'],d['donor_policy_target']-d['optimal_target'])
        self.assertEqual(d['n'],3)

    def test_empty_aggregation_fails(self):
        with self.assertRaises(ValueError):aggregate([])

    def test_interval_zero_spread(self):
        self.assertEqual(seed_interval({11:0,23:0,37:0}), (0,0))

    def test_interval_requires_all_three(self):
        with self.assertRaises(ValueError):seed_interval({11:.01,23:.02})

    def test_gate_hard_rejects_regression(self):
        data={fam:{'delta_policy_vs_optimal':-.1,'donor_policy_target_vs_pair':-.12,
          'optimal_target_reads':4.,'donor_policy_target_reads':4.,
          'optimal_target_wrong_address':.5,'donor_policy_target_wrong_address':.6,
          'optimal_target_overread':.1,'donor_policy_target_overread':.2,
          'donor_policy_target':.2} for fam in FAMILIES}
        gates=promotion_gate(data,{11:0,23:0,37:0},True)
        self.assertFalse(all(gates.values()))
        self.assertFalse(gates['weak_return_at_least_0_275'])
        self.assertFalse(gates['held_n6_gain_at_least_0_025'])

    def test_gate_requires_real_parent_parity(self):
        data={fam:{'delta_policy_vs_optimal':.06,'donor_policy_target_vs_pair':0.,
          'optimal_target_reads':3.,'donor_policy_target_reads':2.,
          'optimal_target_wrong_address':.5,'donor_policy_target_wrong_address':.3,
          'optimal_target_overread':.15,'donor_policy_target_overread':.1,
          'donor_policy_target':.4} for fam in FAMILIES}
        gates=promotion_gate(data,{11:.02,23:.02,37:.02},False)
        self.assertFalse(gates['historical_parent_hashes_3of3'])
        self.assertTrue(all(v for k,v in gates.items() if k!='historical_parent_hashes_3of3'))

    def test_evaluation_weights_immutable(self):
        import hashlib
        from src.n0a_runner import weight_digest
        before={k:weight_digest(m) for k,m in self.models.items()}
        eval_arms(self.models,101991,count=3,families=('held_n6',))
        self.assertEqual(before,{k:weight_digest(m) for k,m in self.models.items()})

if __name__=='__main__':unittest.main()
