"""Independent tests of matched objective intervention mechanics (nonprospective)."""
from __future__ import annotations
import ast
import inspect
import math
import pathlib
import random
import unittest
import torch
from torch import nn
from src.n0c_component_objectives import (
    ARMS, Group, grouped_examples,verify_group_parity,head_losses,objective,
    fit_matched, RANK_WEIGHT,GATE_WEIGHT,LOGIT_TEMPERATURE,
)
from src.n0c_runner import (
    ALL_ARMS,SEEDS,EVAL_SEEDS, EPISODES_PER_FAMILY,
    aggregate,promotion_check,eval_learners,scenes_worlds,
)
from src.matched_action_gain import (
    GainNet,training_examples,generate_scene,features,LearnedPolicy,FAMILIES
)
from src.voi_reference import PublicScene,PublicSource
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.rollout_audit import choose,sample_world

class TestGroups(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_exact_group_parity_multiple_seeds(self):
        for seed in (11,23,37,977):
            rows,groups=verify_group_parity(seed,scenes=4,trajectories=2)
            self.assertGreater(rows,groups)
    def test_two_trajectories_training_parity(self):
        x,y,m,g=grouped_examples(201,scenes=8,trajectories=2)
        old=training_examples(201,scenes=8,trajectories=2)
        for a,b in zip((x,y,m),old):self.assertTrue(torch.equal(a,b))
        self.assertEqual(x.shape[1],22)
    def test_groups_coverage(self):
        x,y,m,g=grouped_examples(31,scenes=4,trajectories=1)
        self.assertEqual([i for z in g for i in range(z.start,z.end)],list(range(len(x))))
    def test_group_determinism(self):
        a=grouped_examples(9,scenes=3,trajectories=1)
        b=grouped_examples(9,scenes=3,trajectories=1)
        for i in range(3):self.assertTrue(torch.equal(a[i],b[i]))
        self.assertEqual(a[3],b[3])
    def test_bad_group_indices(self):
        for args in ((-1,1),(0,0),(3,2)):
            with self.assertRaises(ValueError):Group(*args)
    def test_scene_budget_guard(self):
        for bad in (0,1001):
            with self.assertRaises(ValueError):grouped_examples(1,scenes=bad)
        for bad in (0,5):
            with self.assertRaises(ValueError):grouped_examples(1,trajectories=bad)
    def test_no_private_training_feature(self):
        s=generate_scene(3,'held_n6');idx=0
        v=features(s,EvidenceTrace(),idx)
        self.assertEqual(v.shape,(22,))
        self.assertEqual(set(vars(s.sources[0])),{'role','reliability','cost'})
    def test_held_out_family_not_training(self):
        from src.matched_action_gain import TRAIN_FAMILIES
        self.assertNotIn('held_n6',TRAIN_FAMILIES)
    def test_target_finite(self):
        x,y,m,g=grouped_examples(74,scenes=7,trajectories=2)
        self.assertTrue(torch.isfinite(y).all().item())
        self.assertTrue(torch.isfinite(x).all().item())
    def test_group_matches_feasible_candidates(self):
        x,y,m,g=grouped_examples(51,scenes=6,trajectories=2)
        self.assertTrue(all(z.end-z.start in (1,2,3,4) for z in g))

class TestLosses(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_invariant_rank_to_constant(self):
        a=torch.tensor([.2,-.1,.4]);t=torch.tensor([.3,.0,.2])
        self.assertAlmostEqual(head_losses(a,t)[1].item(),head_losses(a+19,t)[1].item(),places=5)
    def test_gate_read_profitable_label(self):
        t=torch.tensor([.2,.4]);bad=torch.tensor([-.4,-.3]);good=torch.tensor([.2,.4])
        self.assertLess(head_losses(good,t)[2],head_losses(bad,t)[2])
    def test_gate_stop_unprofitable_label(self):
        t=torch.tensor([-.3,-.1]);bad=torch.tensor([.2,.3]);good=torch.tensor([-.3,-.1])
        self.assertLess(head_losses(good,t)[2],head_losses(bad,t)[2])
    def test_rank_reversal_penalty(self):
        target=torch.tensor([.2,.0,-.2]);good=target.clone();bad=-target
        self.assertLess(head_losses(good,target)[1],head_losses(bad,target)[1])
    def test_zero_rank_singleton(self):
        p=torch.tensor([.1],requires_grad=True);t=torch.tensor([.2])
        reg,rank,gate=head_losses(p,t)
        self.assertEqual(rank.item(),0.)
        (reg+gate).backward();self.assertTrue(torch.isfinite(p.grad).all())
    def test_strict_shape(self):
        with self.assertRaises(ValueError):head_losses(torch.ones(2),torch.ones(3))
        with self.assertRaises(ValueError):head_losses(torch.ones(1,2),torch.ones(1,2))
        with self.assertRaises(ValueError):head_losses(torch.ones(0),torch.ones(0))
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):head_losses(torch.tensor([float('nan')]),torch.tensor([.1]))
        with self.assertRaises(ValueError):head_losses(torch.tensor([1.]),torch.tensor([float('inf')]))
    def test_loss_weights_fixed_and_positive(self):
        self.assertEqual((RANK_WEIGHT,GATE_WEIGHT,LOGIT_TEMPERATURE),(.15,.15,.10))
    def test_objectives_exact_decomposition(self):
        p=torch.tensor([.2,-.1,.3]);t=torch.tensor([-.1,.0,.2])
        a,r,g=head_losses(p,t)
        self.assertTrue(torch.allclose(objective(p,t,'regression'),a))
        self.assertTrue(torch.allclose(objective(p,t,'address'),a+RANK_WEIGHT*r))
        self.assertTrue(torch.allclose(objective(p,t,'gate'),a+GATE_WEIGHT*g))
        self.assertTrue(torch.allclose(objective(p,t,'joint'),a+RANK_WEIGHT*r+GATE_WEIGHT*g))
    def test_unknown_arm_fails(self):
        with self.assertRaisesRegex(ValueError,'unknown training arm'):
            objective(torch.tensor([.1]),torch.tensor([.2]),'oops')
    def test_all_objectives_have_gradient(self):
        t=torch.tensor([.4,-.2,.1]);p=torch.tensor([-.1,.2,.0],requires_grad=True)
        for arm in ARMS:
            if p.grad is not None:p.grad.zero_()
            objective(p,t,arm).backward()
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(),0)
    def test_gates_diverge_under_equal_overread(self):
        t=torch.tensor([-0.2,-0.1]);p=torch.tensor([.4,.4])
        self.assertGreater(objective(p,t,'gate').item(),objective(p,t,'regression').item())

class TestTraining(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_train_four_equal_sized_arms(self):
        models,meta=fit_matched(931,scenes=5,trajectories=1,updates=3,groups_per_batch=2)
        self.assertEqual(set(models),set(ARMS))
        self.assertTrue(all(m.count()==2705 for m in models.values()))
        self.assertEqual(meta['updates'],3)
    def test_train_repeatability(self):
        a,_=fit_matched(932,scenes=4,trajectories=1,updates=2,groups_per_batch=2)
        b,_=fit_matched(932,scenes=4,trajectories=1,updates=2,groups_per_batch=2)
        for k in ARMS:
            for name,v in a[k].state_dict().items():
                self.assertTrue(torch.equal(v,b[k].state_dict()[name]))
    def test_bad_training_budgets(self):
        for up,grp in ((0,16),(1001,16),(10,0),(10,33)):
            with self.assertRaises(ValueError):fit_matched(1,scenes=2,trajectories=1,updates=up,groups_per_batch=grp)
    def test_trained_inference_immutable(self):
        models,_=fit_matched(934,scenes=4,trajectories=1,updates=2,groups_per_batch=2)
        scene=generate_scene(93,'strong');world=sample_world(scene,random.Random(3))
        for m in models.values():
            before={k:v.detach().clone() for k,v in m.state_dict().items()}
            execute_ordered(scene,world,EvidenceTrace(),LearnedPolicy(m),selection_mode='joint_mask')
            self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in before.items()))
    def test_model_constructor_unmodified(self):
        self.assertEqual(GainNet().count(),2705)

class TestProspectiveContract(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_prospective_seeds_are_new(self):
        self.assertEqual(SEEDS,(11,23,37))
        self.assertEqual(tuple(EVAL_SEEDS.values()),(481911,581923,681937))
        self.assertTrue(set(EVAL_SEEDS.values()).isdisjoint({143911,243923,343937,173911,273923,373937,97137}))
    def test_new_generator_not_N0B(self):
        from src.n0b_action_interventions import scenes_worlds as old
        newer=next(scenes_worlds(481911,count=2,families=('strong',)))
        older=next(old(173911,count=2,families=('strong',)))
        self.assertNotEqual((newer[2],newer[3]),(older[2],older[3]))
    def test_invalid_eval_counts(self):
        for count in (0,1,129):
            with self.assertRaises(ValueError):list(scenes_worlds(9,count=count,families=('strong',)))
    def test_invalid_eval_family(self):
        with self.assertRaises(ValueError):list(scenes_worlds(9,count=2,families=('unreal',)))
    def test_paired_worlds_deterministic(self):
        a=list(scenes_worlds(99183,count=2,families=('strong',)))
        b=list(scenes_worlds(99183,count=2,families=('strong',)))
        self.assertEqual(a,b)
    def test_eval_all_arms_no_hidden_policy_input(self):
        models={k:GainNet().eval() for k in ALL_ARMS}
        rows=eval_learners(models,seed=97139,count=2,families=('strong','weak'))
        self.assertEqual(len(rows),4)
        for row in rows:
            for k in ALL_ARMS:self.assertLessEqual(row[k+'_reads'],4)
    def test_eval_aggregate_produces_interaction(self):
        models={k:GainNet().eval() for k in ALL_ARMS}
        rows=eval_learners(models,seed=97142,count=2,families=('strong',))
        summary=aggregate(rows)['strong']
        self.assertAlmostEqual(summary['joint_interaction'],
          summary['joint']-summary['address']-summary['gate']+summary['regression'])
    def test_aggregate_empty_rejected(self):
        with self.assertRaises(ValueError):aggregate([])
    def test_gate_assessment_fail_closed(self):
        s={f:{'joint_vs_regression':0.,'joint_vs_pair':-.1,'joint':.2,'joint_reads':4.,'regression_reads':0.} for f in FAMILIES}
        g=promotion_check(s,{11:0.,23:0.,37:0.},False)
        self.assertFalse(all(g.values()))
        self.assertFalse(g['weak_reward_ge_0.275'])
        self.assertFalse(g['historical_parent_parity'])
    def test_gate_requirements_explicit(self):
        s={f:{'joint_vs_regression':.04,'joint_vs_pair':-.01,'joint':.32,'joint_reads':2.,'regression_reads':2.} for f in FAMILIES}
        g=promotion_check(s,{11:.01,23:.02,37:.03},True)
        self.assertTrue(all(g.values()))
    def test_production_execution_path_contains_no_exact_teacher(self):
        from src import matched_action_gain
        src=inspect.getsource(matched_action_gain.LearnedPolicy.score)
        self.assertNotIn('ExactVOI',src)
        self.assertNotIn('sample_world',src)
    def test_three_training_arms_are_independent(self):
        m,_=fit_matched(935,scenes=4,trajectories=1,updates=2,groups_per_batch=2)
        keys=[id(m[k].layers[0].weight) for k in ARMS]
        self.assertEqual(len(set(keys)),len(ARMS))

if __name__=='__main__':unittest.main()
