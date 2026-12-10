"""Independent adversarial tests for matched offline Q* / frozen Q^pi teachers."""
from __future__ import annotations
import math
import unittest
import torch
from src.n0e_frozen_target_learning import (
    ARMS,TeacherPair,TargetBank,construct_bank,teacher_pair,fit_targets,bank_meta,
    HISTORICAL_N0C_REGRESSION,MAX_TEACHER_NODES,
)
from src.n0d_occupancy_learning import StateGroup,reconstruct_donor
from src.matched_action_gain import GainNet,LearnedPolicy,generate_scene,features
from src.n0a_runner import weight_digest
from src.exact_policy_value import evaluate_frozen_policy
from src.voi_reference import PublicScene,PublicSource,PublicState,expected_terminal,ExactVOI
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.rollout_audit import Scores,sample_world
import random


def fresh_model(seed=71):
    torch.manual_seed(seed)
    return GainNet().eval()


class NeverRead:
    def score(self,scene,trace):
        state=trace.bayesian_state(scene)
        term,act=expected_terminal(scene,state)
        read={i for i,_ in trace.events}
        return Scores(tuple((i,-1000.) for i in range(len(scene.sources)) if i not in read),term,act)


class TargetSeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.donor=fresh_model()

    def test_architecture_count_exact(self):
        self.assertEqual(self.donor.count(),2705)
        self.assertEqual(ARMS,('optimal_target','donor_policy_target'))

    def test_both_labels_same_public_feature(self):
        scene=generate_scene(7213,'strong')
        p,n=teacher_pair(scene,EvidenceTrace(),LearnedPolicy(self.donor),'strong')
        self.assertIsNotNone(p)
        self.assertTrue(torch.equal(p.optimal.x,p.policy.x))
        self.assertEqual(n>0,True)
        self.assertTrue(bool((p.optimal.y+2e-6>=p.policy.y).all()))

    def test_perfect_complementary_degraded_donor(self):
        scene=PublicScene((PublicSource('A',1.,.045),PublicSource('B',1.,.045)),4)
        pair,_=teacher_pair(scene,EvidenceTrace(),NeverRead(),'strong')
        self.assertAlmostEqual(max(pair.optimal.y).item(),.61,places=5)
        self.assertLess(max(pair.policy.y).item(),0)
        self.assertLess(pair.label_pmax,pair.label_omax)

    def test_probability_unread_sign_invariance(self):
        scene=generate_scene(8831,'conflict')
        world1=sample_world(scene,random.Random(2))
        world2=sample_world(scene,random.Random(888))
        # The training teacher accepts neither hidden world: only public scene + trace.
        a,_=teacher_pair(scene,EvidenceTrace(),LearnedPolicy(self.donor),'conflict')
        b,_=teacher_pair(scene,EvidenceTrace(),LearnedPolicy(self.donor),'conflict')
        self.assertNotEqual((world1.true_a,world1.true_b,world1.signs),
                            (world2.true_a,world2.true_b,world2.signs))
        self.assertTrue(torch.equal(a.policy.y,b.policy.y))
        self.assertTrue(torch.equal(a.optimal.y,b.optimal.y))

    def test_trace_replays_chronologically(self):
        scene=generate_scene(777,'mixed')
        t=EvidenceTrace().append(scene,3,-1).append(scene,0,+1)
        self.assertEqual(t.events,((3,-1),(0,1)))
        p,_=teacher_pair(scene,t,LearnedPolicy(self.donor),'mixed')
        if p is not None:self.assertEqual(p.optimal.depth,2)

    def test_no_read_case_skipped(self):
        scene=PublicScene((PublicSource('A',.95,.045),)*4,max_reads=4)
        out,n=teacher_pair(scene,EvidenceTrace(),LearnedPolicy(self.donor),'redundant')
        self.assertIsNone(out)
        self.assertEqual(n,0)

    def test_no_teacher_at_exhausted_budget(self):
        scene=PublicScene((PublicSource('A',.9,.045),PublicSource('B',.9,.045)),max_reads=2)
        t=EvidenceTrace(((1,1),(0,1)))
        p,n=teacher_pair(scene,t,LearnedPolicy(self.donor),'strong')
        self.assertIsNone(p)
        self.assertEqual(n,0)

    def test_missing_role_not_profitable(self):
        scene=PublicScene((PublicSource('A',.98,.01),PublicSource('A',.99,.01)))
        out,_=teacher_pair(scene,EvidenceTrace(),LearnedPolicy(self.donor),'redundant')
        self.assertIsNone(out)

    def test_candidate_indices_alignment(self):
        scene=generate_scene(9922,'strong')
        t=EvidenceTrace().append(scene,1,-1)
        p,n=teacher_pair(scene,t,LearnedPolicy(self.donor),'strong')
        self.assertGreater(n,0)
        self.assertEqual(len(p.policy.y),sum(1 for i in range(len(scene.sources))
                                           if features_or_none(scene,t,i)))

    def test_bad_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            StateGroup(torch.zeros((1,21)),torch.zeros((1,)),0,'strong')

    def test_different_features_rejected(self):
        a=StateGroup(torch.zeros(1,22),torch.tensor([.2]),0,'strong')
        b=StateGroup(torch.ones(1,22),torch.tensor([.1]),0,'strong')
        with self.assertRaises(ValueError):TeacherPair(a,b,.2,.1)

    def test_optimistic_policy_label_rejected(self):
        a=StateGroup(torch.zeros(1,22),torch.tensor([.1]),0,'strong')
        b=StateGroup(torch.zeros(1,22),torch.tensor([.2]),0,'strong')
        with self.assertRaises(AssertionError):TeacherPair(a,b,.1,.2)

    def test_empty_bank_rejected(self):
        with self.assertRaises(ValueError):TargetBank((),(),0).verify()

    def test_collection_budget_refused(self):
        with self.assertRaises(ValueError):construct_bank(1019,self.donor,scenes=401)
        with self.assertRaises(ValueError):construct_bank(1019,self.donor,trajectories=4)
        with self.assertRaises(ValueError):construct_bank(1019,self.donor,stream_offset=0)

    def test_disjoint_teacher_determinism_and_weights(self):
        digest=weight_digest(self.donor)
        a=construct_bank(1019,self.donor,scenes=4,trajectories=1)
        b=construct_bank(1019,self.donor,scenes=4,trajectories=1)
        self.assertEqual(bank_meta(a),bank_meta(b))
        self.assertEqual(len(a.pairs),len(b.pairs))
        self.assertTrue(all(torch.equal(x.policy.y,y.policy.y) for x,y in zip(a.pairs,b.pairs)))
        self.assertEqual(weight_digest(self.donor),digest)

    def test_equal_state_schedules(self):
        bank=construct_bank(1217,self.donor,scenes=6,trajectories=1)
        self.assertTrue(all(p.optimal.family==p.policy.family and p.optimal.depth==p.policy.depth
                            for p in bank.pairs))

    def test_train_starts_same_weights_and_both_change(self):
        donor=fresh_model(99)
        before=weight_digest(donor)
        bank=construct_bank(1019,donor,scenes=8,trajectories=1)
        students=fit_targets(1019,donor,bank,updates=3,groups_per_batch=3)
        self.assertEqual(set(students),set(ARMS))
        self.assertEqual(weight_digest(donor),before)
        self.assertNotEqual(weight_digest(students['optimal_target']),before)
        self.assertNotEqual(weight_digest(students['donor_policy_target']),before)

    def test_training_budget_validation(self):
        bank=construct_bank(1019,self.donor,scenes=3,trajectories=1)
        for kw in [{'updates':0},{'updates':401},{'groups_per_batch':33}]:
            with self.assertRaises(ValueError):fit_targets(1019,self.donor,bank,**kw)

    def test_labeled_mean_gap_nonnegative(self):
        bank=construct_bank(1019,self.donor,scenes=8,trajectories=1)
        m=bank_meta(bank)
        self.assertGreaterEqual(m['qstar_minus_qpi_mean'],-1e-6)
        self.assertGreaterEqual(m['qstar_minus_qpi_max'],-1e-6)
        self.assertLessEqual(m['positive_qpi_groups'],m['positive_qstar_groups'])

    def test_historical_parents_unchanged(self):
        self.assertEqual(set(HISTORICAL_N0C_REGRESSION),{11,23,37})
        self.assertTrue(all(len(x)==64 for x in HISTORICAL_N0C_REGRESSION.values()))

    def test_frozen_policy_inference_no_optimizer(self):
        model=fresh_model(49)
        before=weight_digest(model)
        scene=generate_scene(491,'strong')
        trace=EvidenceTrace()
        evalp=evaluate_frozen_policy(scene,trace,LearnedPolicy(model),mode='joint_mask',max_nodes=MAX_TEACHER_NODES)
        self.assertGreaterEqual(evalp.policy_value,-2.0)
        self.assertEqual(before,weight_digest(model))


def features_or_none(scene,t,index):
    from src.voi_reference import feasible_after
    return index not in {i for i,_ in t.events} and feasible_after(scene,t.bayesian_state(scene),index)

if __name__=='__main__':unittest.main()
