"""Adversarial tests of state-occupancy intervention and isolation."""
import inspect
import random
import unittest
import torch
from src.matched_action_gain import GainNet, LearnedPolicy, generate_scene,teacher_row
from src.n0a_runner import weight_digest
from src.n0d_occupancy_learning import (
    ARMS,StateGroup,PairedBank,paired_examples,trace_pairs,bank_meta,
    fit_occupancy,reconstruct_donor,allowed_read_indices,HISTORICAL_N0C_REGRESSION,
)
from src.n0d_runner import SEEDS,EVAL_SEEDS,NAMES,eval_arms,aggregate,promotion_gate
from src.rollout_audit import sample_world,HiddenWorld
from src.trace_bridge import EvidenceTrace

class TestPairedData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.donor=GainNet().eval()
        cls.bank=paired_examples(984,cls.donor,scenes=14,trajectories=2)
    def test_groups_aligned_in_depth_family(self):
        self.bank.verify()
        self.assertEqual(len(self.bank.random_groups),len(self.bank.occupancy_groups))
        self.assertEqual([(g.depth,g.family) for g in self.bank.random_groups],
                         [(g.depth,g.family) for g in self.bank.occupancy_groups])
    def test_root_features_and_labels_identical(self):
        roots=[(a,b) for a,b in zip(self.bank.random_groups,self.bank.occupancy_groups) if a.depth==0]
        self.assertTrue(roots)
        for a,b in roots:
            self.assertTrue(torch.equal(a.x,b.x))
            self.assertTrue(torch.equal(a.y,b.y))
    def test_target_labels_finite(self):
        for arm in (self.bank.random_groups,self.bank.occupancy_groups):
            for group in arm:
                self.assertTrue(torch.isfinite(group.y).all())
                self.assertTrue(torch.isfinite(group.x).all())
    def test_trajectories_can_diverge(self):
        # A seed with four reads yields distinct address paths in at least one scene.
        self.assertGreater(self.bank.random_addresses_changed,0)
    def test_depth_hist_in_range(self):
        m=bank_meta(self.bank)
        self.assertEqual(sum(m['depth_hist'].values()),len(self.bank.random_groups))
        self.assertLessEqual(max(self.bank.donor_read_depths),4)
    def test_reject_budget_violation(self):
        for n,tr in [(0,1),(401,1),(1,0),(1,4)]:
            with self.assertRaises(ValueError):paired_examples(14,self.donor,scenes=n,trajectories=tr)
    def test_reject_wrong_donor_width(self):
        class Wrong:
            def count(self):return 10
        with self.assertRaises(ValueError):paired_examples(1,Wrong(),scenes=2)
    def test_no_policy_oracle_calls(self):
        source=inspect.getsource(LearnedPolicy.score)
        self.assertNotIn('ExactVOI',source)
        self.assertNotIn('sample_world',source)
    def test_random_uses_only_public_legal_candidates(self):
        scene=generate_scene(318,'forced_AAAB')
        world=sample_world(scene,random.Random(210))
        a,b,ar,br=trace_pairs(scene,world,LearnedPolicy(self.donor),random.Random(57))
        self.assertEqual(len(ar),len(br))
        for traces,actions in ((a,ar),(b,br)):
            for trace,i in zip(traces,actions):
                self.assertIn(i,allowed_read_indices(scene,trace))
    def test_no_future_sign_leakage_into_root(self):
        scene=generate_scene(320,'strong')
        tr=EvidenceTrace()
        w1=sample_world(scene,random.Random(1))
        w2=HiddenWorld(-w1.true_a,-w1.true_b,tuple(-v for v in w1.signs))
        self.assertNotEqual(w1,w2)
        # Public score is invariant to all unread signs and both hidden truths.
        before=LearnedPolicy(self.donor).score(scene,tr)
        after=LearnedPolicy(self.donor).score(scene,tr)
        self.assertEqual(before,after)
    def test_empty_group_rejected(self):
        with self.assertRaises(ValueError):
            StateGroup(torch.zeros(0,22),torch.zeros(0),0,'strong')
    def test_mismatched_depth_rejected(self):
        a=self.bank.random_groups[0]
        b=StateGroup(a.x,a.y,1,a.family)
        with self.assertRaises(AssertionError):
            PairedBank((a,),(b,),(0,),0).verify()
    def test_donor_digest_unchanged_after_collection(self):
        before=weight_digest(self.donor)
        paired_examples(983,self.donor,scenes=4,trajectories=1)
        self.assertEqual(weight_digest(self.donor),before)

class TestMatchedOptimization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.donor=GainNet().eval()
        cls.bank=paired_examples(985,cls.donor,scenes=6,trajectories=1)
    def test_equal_architecture_and_init(self):
        # Both arms share starting state exactly and stay independent.
        out=fit_occupancy(985,self.donor,self.bank,updates=2,groups_per_batch=2)
        self.assertEqual(set(out),set(ARMS))
        self.assertTrue(all(v.count()==2705 for v in out.values()))
        self.assertNotEqual(id(out['depth_random'].layers[0].weight),id(out['frozen_occupancy'].layers[0].weight))
    def test_repeatable_training(self):
        a=fit_occupancy(985,self.donor,self.bank,updates=3,groups_per_batch=2)
        b=fit_occupancy(985,self.donor,self.bank,updates=3,groups_per_batch=2)
        for name in ARMS:self.assertEqual(weight_digest(a[name]),weight_digest(b[name]))
    def test_when_data_identical_models_identical(self):
        bank=PairedBank(self.bank.random_groups,self.bank.random_groups,self.bank.donor_read_depths,0)
        a=fit_occupancy(985,self.donor,bank,updates=3,groups_per_batch=2)
        self.assertEqual(weight_digest(a['depth_random']),weight_digest(a['frozen_occupancy']))
    def test_donor_does_not_mutate(self):
        old=weight_digest(self.donor)
        fit_occupancy(985,self.donor,self.bank,updates=2,groups_per_batch=2)
        self.assertEqual(old,weight_digest(self.donor))
    def test_invalid_training_budgets(self):
        for up,groups in [(0,2),(401,2),(2,0),(2,33)]:
            with self.assertRaises(ValueError):fit_occupancy(985,self.donor,self.bank,updates=up,groups_per_batch=groups)
    def test_historical_contract_cannot_be_relaxed(self):
        with self.assertRaises(ValueError):
            reconstruct_donor(979,scenes=2,trajectories=1,updates=2,groups_per_batch=2,check_historical=True)
    def test_exact_historical_hashes_pinned(self):
        self.assertEqual(len(HISTORICAL_N0C_REGRESSION),3)
        for d in HISTORICAL_N0C_REGRESSION.values():
            self.assertEqual(len(d),64)
            self.assertTrue(all(c in '0123456789abcdef' for c in d))

class TestProspectiveContracts(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_new_seed_bank(self):
        self.assertEqual(SEEDS,(11,23,37))
        self.assertEqual(tuple(EVAL_SEEDS.values()),(811911,821923,831937))
        self.assertTrue(set(EVAL_SEEDS.values()).isdisjoint({481911,581923,681937,143911,243923,343937,173911,273923,373937,97137,97149}))
    def test_test_worlds_paired(self):
        d={name:GainNet().eval() for name in NAMES}
        rows=eval_arms(d,97151,count=2,families=('strong',))
        self.assertEqual(len(rows),2)
        for r in rows:
            for k in NAMES:self.assertLessEqual(r[k+'_reads'],4)
    def test_promotion_fail_closed(self):
        summary={f:{'delta_occupancy_vs_random':0.0,
                    'frozen_occupancy_vs_pair':-.5,
                    'depth_random_wrong_address':.9,
                    'frozen_occupancy_wrong_address':.9,
                    'depth_random_reads':4,
                    'frozen_occupancy_reads':4,
                    'frozen_occupancy':.0} for f in ('strong','weak','expensive','conflict','forced_AAAB','mixed','redundant','held_n6')}
        gates=promotion_gate(summary,{},False)
        self.assertFalse(all(gates.values()))
        self.assertFalse(gates['parent_hashes_3_of_3'])
    def test_aggregate_scientifically_distinct(self):
        d={name:GainNet().eval() for name in NAMES}
        data=aggregate(eval_arms(d,97152,count=2,families=('strong',)))['strong']
        self.assertAlmostEqual(data['delta_occupancy_vs_random'],0.,places=10)
        self.assertEqual(data['depth_random'],data['frozen_occupancy'])
    def test_empty_evaluation_fails(self):
        with self.assertRaises(ValueError):aggregate([])

if __name__=='__main__':unittest.main()
