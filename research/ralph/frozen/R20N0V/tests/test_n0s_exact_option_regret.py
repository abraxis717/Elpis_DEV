"""R20N0S frozen counterfactual decision-ceiling mechanics and boundaries."""
from __future__ import annotations
import math,random,unittest
import torch
from src.matched_action_gain import GainNet
from src.n0o_selective_admission import policies
from src.n0q_learned_option_admission import FAMILIES_Q,TARGETS,CONTROLS,scene_q
from src.n0s_exact_option_regret_ceiling import (
  SEEDS_S,COUNT_S,HEADS,EPS,CEILING_MEAN_MATERIAL,
  exact_option_counterfactual,fresh_public_scenes,choice_row,paired_offline_panel,
  summarize_panel,per_seed_ceiling,frozen_checks,
)

class ConstantHead(torch.nn.Module):
 def __init__(self,x):super().__init__();self.x=x
 def forward(self,z):return torch.as_tensor(self.x,dtype=torch.float32)

class FrozenSMechanics(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);torch.manual_seed(13);cls.m=GainNet().eval()
  cls.p=policies(cls.m);cls.heads={n:ConstantHead(.1) for n in HEADS}
 def test_scene_count(self):self.assertEqual(COUNT_S,64)
 def test_seeds_new_and_distinct(self):
  self.assertEqual(len(set(SEEDS_S.values())),3)
  self.assertTrue(min(SEEDS_S.values())>14319337)
 def test_no_hidden_world_sampled(self):
  import inspect
  from src import n0s_exact_option_regret_ceiling as s
  source=inspect.getsource(s.fresh_public_scenes)
  self.assertNotIn('sample_world(',source)
  self.assertNotIn('HiddenWorld(',source)
 def test_fresh_determinism(self):
  a=list(fresh_public_scenes(11,'n8_informative',count=3))
  b=list(fresh_public_scenes(11,'n8_informative',count=3))
  self.assertEqual(a,b)
 def test_disjoint_streams(self):
  a=list(fresh_public_scenes(11,'n8_informative',count=3))
  b=list(fresh_public_scenes(23,'n8_informative',count=3))
  self.assertNotEqual(a,b)
 def test_no_invalid_seed(self):
  with self.assertRaises(ValueError):list(fresh_public_scenes(19,'n8_informative'))
 def test_no_unknown_family(self):
  with self.assertRaises(ValueError):list(fresh_public_scenes(11,'injected'))
 def test_no_unbounded_count(self):
  with self.assertRaises(ValueError):list(fresh_public_scenes(11,'n8_informative',count=COUNT_S+1))
 def test_no_boolean_count(self):
  with self.assertRaises(ValueError):list(fresh_public_scenes(11,'n8_informative',count=True))
 def test_control_not_eligible(self):
  scene=scene_q(2020,'n6_iid_alias')
  cf=exact_option_counterfactual(scene,self.p['learned_guard'],self.p['always_option'])
  self.assertFalse(cf.eligible)
  self.assertFalse(cf.oracle_accept)
 def test_bounded_exact_nodes(self):
  scene=scene_q(2020,'n8_informative')
  cf=exact_option_counterfactual(scene,self.p['learned_guard'],self.p['always_option'])
  self.assertGreaterEqual(cf.visited_nodes,2)
  self.assertLessEqual(cf.visited_nodes,256)
 def test_positive_and_negative_expected_reward_values_finite(self):
  for fam in ('n8_informative','n10_expensive','weak_negative'):
   scene=scene_q(93938,fam)
   q=exact_option_counterfactual(scene,self.p['learned_guard'],self.p['always_option'])
   self.assertTrue(math.isfinite(q.advantage))
   self.assertAlmostEqual(q.expected_option-q.expected_base,q.advantage,places=10)
 def test_no_runtime_head_training(self):
  scene=scene_q(2021,'n8_informative')
  a=choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  self.assertEqual(set(n+'_score' for n in HEADS).issubset(a),True)
 def test_head_set_rejected(self):
  scene=scene_q(2021,'n8_informative')
  with self.assertRaises(ValueError):choice_row(scene,self.p['learned_guard'],self.p['always_option'],{})
 def test_gate_nonintervention_controls(self):
  scene=scene_q(2021,'n6_iid_alias')
  a=choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  self.assertEqual(a['fixed_accept'],0)
  self.assertEqual(a['oracle_accept'],0)
  self.assertTrue(all(a[n+'_accept']==0 for n in HEADS))
 def test_expected_ceiling_nonnega(self):
  scene=scene_q(2021,'n8_informative')
  a=choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  self.assertGreaterEqual(a['oracle_ceiling_vs_fixed'],-1e-8)
 def test_per_scene_regret_accounting(self):
  scene=scene_q(2021,'n8_informative')
  a=choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  self.assertAlmostEqual(a['oracle_gain']-a['fixed_gain'],a['oracle_ceiling_vs_fixed'],places=8)
  for h in HEADS:
   self.assertAlmostEqual(a['oracle_ceiling_vs_fixed'],a[h+'_expected_vs_fixed']+a[h+'_regret_to_oracle'],places=8)
 def test_empty_rejected(self):
  with self.assertRaises(ValueError):summarize_panel([])
 def test_incomplete_family_rejected(self):
  row={'family':'n8_informative','eligible':1,'oracle_accept':1,'advantage':1,'fixed_gain':1,
       'oracle_gain':1,'oracle_ceiling_vs_fixed':0,'exact_nodes':2}
  for h in HEADS:
   row.update({h+'_accept':1,h+'_expected_vs_fixed':0,h+'_regret_to_oracle':0,h+'_false_reject_cost':0,h+'_avoided_negative_cost':0,h+'_score':1})
  with self.assertRaises(ValueError):summarize_panel([row])
 def test_three_seeds_required(self):
  with self.assertRaises(ValueError):per_seed_ceiling([{'trained_seed':11,'family':'n8_informative','oracle_ceiling_vs_fixed':0,'fixed_gain':0,'oracle_gain':0}])
 def test_coverage_families(self):
  self.assertEqual(len(FAMILIES_Q),14)
  self.assertEqual(len(TARGETS),7)
  self.assertEqual(len(CONTROLS),7)
 def test_frozen_threshold_positive(self):self.assertGreater(CEILING_MEAN_MATERIAL,0)
 def test_seed_specific_same_public_policy(self):
  scene=scene_q(123321,'n8_informative')
  a=choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  b=choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  self.assertEqual(a,b)
 def test_finite_expected_gain(self):
  scene=scene_q(2021,'n16_informative')
  a=choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  self.assertTrue(math.isfinite(a['oracle_gain']))
 def test_counterfactual_conserves_base_when_ineligible(self):
  scene=scene_q(1,'weak_negative')
  row=choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  self.assertEqual(row['fixed_gain'],0)
  self.assertEqual(row['oracle_gain'],0)
 def test_heads_unchanged(self):
  scene=scene_q(2021,'n8_informative')
  before={name:float(head.x) for name,head in self.heads.items()}
  choice_row(scene,self.p['learned_guard'],self.p['always_option'],self.heads)
  after={name:float(head.x) for name,head in self.heads.items()}
  self.assertEqual(before,after)

if __name__=='__main__':unittest.main()
