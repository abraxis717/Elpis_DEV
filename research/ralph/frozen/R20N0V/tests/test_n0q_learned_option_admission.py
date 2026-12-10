"""R20N0Q support, causality, arithmetic and source lineage regression tests."""
from __future__ import annotations
import inspect,math,unittest,torch
from src.matched_action_gain import GainNet
from src.trace_bridge import EvidenceTrace
from src.rollout_audit import sample_world
from src.n0a_runner import weight_digest
from src.n0m_two_read_option import PublicOption
from src.n0o_selective_admission import eligible
from src.n0q_learned_option_admission import (
 F,TRAIN_FAMILIES,TRAIN_SCENES_PER_FAMILY,TRAIN_WORLDS_PER_SCENE,
 TRAIN_SEED_OFFSET,TRAIN_UPDATES,TRAIN_BATCH,CONSERVATIVE_MARGIN,
 EVAL_SEEDS,EVAL_COUNT,TARGETS,CONTROLS,FAMILIES_Q,ARMS,
 scene_q,features,OptionValueNet,LearnedOptionGate,policies_q,
 offline_training_bank,train_selector,fresh_worlds_q,evaluate_panel_q,
 summarize_q,frozen_gates_q)

class Foundation(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1)
  torch.manual_seed(989);cls.model=GainNet().eval();cls.head=OptionValueNet().eval()
 def test_14_features(self):
  s=scene_q(2001,'n16_informative')
  x=features(s,policies_q(self.model,self.head)['learned_guard'])
  self.assertEqual(tuple(x.shape),(F,));self.assertTrue(torch.isfinite(x).all())
 def test_head_257_params(self):
  self.assertEqual(self.head.count(),257)
 def test_head_input_reject(self):
  with self.assertRaises(ValueError):self.head(torch.zeros(11))
 def test_frozen_train_budget(self):
  self.assertEqual((TRAIN_SCENES_PER_FAMILY,TRAIN_WORLDS_PER_SCENE,TRAIN_UPDATES,TRAIN_BATCH),(24,12,160,48))
 def test_unique_eval_seeds(self):
  self.assertEqual(len(set(EVAL_SEEDS.values())),3);self.assertTrue(all(s>10_000_000 for s in EVAL_SEEDS.values()))
 def test_training_seed_offset_is_separate(self):
  self.assertEqual(len(TRAIN_FAMILIES),10)
  self.assertTrue(all(TRAIN_SEED_OFFSET+s*198491317 not in EVAL_SEEDS.values() for s in EVAL_SEEDS))
 def test_target_set(self):
  self.assertEqual(len(TARGETS),7);self.assertEqual(len(CONTROLS),7)
  self.assertEqual(len(set(FAMILIES_Q)),14)
 def test_cardinality_11_13(self):
  for n in (11,13):
   s=scene_q(12345,f'n{n}_informative')
   self.assertEqual(len(s.sources),n)
   self.assertEqual(sum(x.role=='A' for x in s.sources),n//2)
   self.assertEqual(sum(x.role=='B' for x in s.sources),n-n//2)
 def test_same_seed_is_same_scene(self):
  for fam in FAMILIES_Q:
   self.assertEqual(scene_q(7234,fam),scene_q(7234,fam))
 def test_training_guard_n6_n7(self):
  for fam in ('n6_iid_alias','n7_informative'):
   s=scene_q(22,fam)
   self.assertFalse(eligible(s,'info'))
 def test_all_source_families_bounded(self):
  for fam in FAMILIES_Q:
   s=scene_q(73173,fam)
   self.assertLessEqual(len(s.sources),16);self.assertLessEqual(s.max_reads,4)
 def test_reject_unknown_family(self):
  with self.assertRaises(ValueError):scene_q(8,'n14_informative')
 def test_reject_bad_seed(self):
  with self.assertRaises(ValueError):scene_q(-1,'n11_informative')
 def test_policy_arms(self):
  self.assertEqual(set(policies_q(self.model,self.head)),set(ARMS[:-1]))
 def test_raw_and_conservative_thresholds(self):
  p=policies_q(self.model,self.head)
  self.assertEqual(p['student_raw'].threshold,0.)
  self.assertEqual(p['student_conservative'].threshold,CONSERVATIVE_MARGIN)
 def test_bad_threshold(self):
  p=policies_q(self.model,self.head)['student_raw']
  for x in (-.1,.06,float('nan')):
   with self.assertRaises(ValueError):LearnedOptionGate(p.base,p.option,self.head,x)
 def test_positive_head_admitted_only_under_support(self):
  net=OptionValueNet()
  with torch.no_grad():
   for p in net.parameters():p.zero_()
   net.net[-1].bias.fill_(0.5)
  pol=policies_q(self.model,net)
  for f in ('n6_iid_alias','n7_informative','n8_neutral_four','n16_neutral_twelve'):
   self.assertFalse(pol['student_conservative'].admitted(scene_q(8243,f)))
  self.assertTrue(pol['student_conservative'].admitted(scene_q(8243,'n16_informative')))
 def test_negative_head_denied(self):
  net=OptionValueNet()
  with torch.no_grad():
   for p in net.parameters():p.zero_()
   net.net[-1].bias.fill_(-.5)
  pol=policies_q(self.model,net)
  self.assertFalse(pol['student_raw'].admitted(scene_q(8243,'n16_informative')))
 def test_feature_permutation_invariance(self):
  from src.voi_reference import PublicScene
  s=scene_q(491,'n13_informative')
  rev=PublicScene(tuple(reversed(s.sources)),max_reads=s.max_reads)
  p=policies_q(self.model,self.head)['learned_guard']
  self.assertTrue(torch.allclose(features(s,p),features(rev,p),atol=1e-6,rtol=0))
 def test_frozen_model_immutable_features(self):
  before=weight_digest(self.model)
  for f in ('n6_iid_alias','n16_informative','n16_neutral_twelve'):
   features(scene_q(101,f),policies_q(self.model,self.head)['learned_guard'])
  self.assertEqual(weight_digest(self.model),before)
 def test_public_only_feature_source(self):
  src=inspect.getsource(features)
  self.assertNotIn('sample_world(',src)
  self.assertNotIn('ExactVOI',src)
 def test_policy_model_is_readonly(self):
  before=(weight_digest(self.model),weight_digest(self.head))
  p=policies_q(self.model,self.head)['student_conservative']
  p.score(scene_q(7317,'n16_informative'),EvidenceTrace())
  self.assertEqual((weight_digest(self.model),weight_digest(self.head)),before)

class OfflineTraining(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);torch.manual_seed(801);cls.model=GainNet().eval()
  cls.x,cls.y,cls.m=offline_training_bank(cls.model,11,scenes_per_family=2,worlds_per_scene=2)
 def test_bank_coverage(self):
  self.assertEqual(tuple(self.x.shape),(20,F))
  self.assertEqual(tuple(self.y.shape),(20,))
  self.assertEqual(len(self.m),20)
 def test_target_finite(self):
  self.assertTrue(bool(torch.isfinite(self.y).all()))
 def test_offline_bank_deterministic(self):
  x,y,m=offline_training_bank(self.model,11,scenes_per_family=2,worlds_per_scene=2)
  self.assertTrue(torch.equal(self.x,x));self.assertTrue(torch.equal(self.y,y));self.assertEqual(self.m,m)
 def test_validation_budget(self):
  for kw in ({'scenes_per_family':25},{'worlds_per_scene':13},{'scenes_per_family':1},{'worlds_per_scene':1}):
   with self.assertRaises(ValueError):offline_training_bank(self.model,11,**kw)
 def test_training_model_hash(self):
  before=weight_digest(self.model)
  offline_training_bank(self.model,11,scenes_per_family=2,worlds_per_scene=2)
  self.assertEqual(weight_digest(self.model),before)
 def test_training_bounded(self):
  net,info=train_selector(11,self.x,self.y,updates=3,batch=4)
  self.assertEqual(info['rows'],20);self.assertEqual(info['updates'],3)
  self.assertEqual(net.count(),257)
 def test_repeatable_train(self):
  a,ma=train_selector(11,self.x,self.y,updates=4,batch=4)
  b,mb=train_selector(11,self.x,self.y,updates=4,batch=4)
  self.assertEqual(weight_digest(a),weight_digest(b));self.assertEqual(ma,mb)
 def test_training_targets_not_mutated(self):
  x=self.x.clone();y=self.y.clone()
  train_selector(11,self.x,self.y,updates=3,batch=4)
  self.assertTrue(torch.equal(x,self.x));self.assertTrue(torch.equal(y,self.y))
 def test_training_bad_shape(self):
  with self.assertRaises(ValueError):train_selector(11,torch.zeros(10,9),torch.zeros(10),updates=2,batch=3)
 def test_training_budget_rejected(self):
  for kw in ({'updates':161},{'batch':49},{'updates':0},{'batch':1}):
   with self.assertRaises(ValueError):train_selector(11,self.x,self.y,**kw)
 def test_invalid_historical_seed(self):
  with self.assertRaises(ValueError):train_selector(777,self.x,self.y)
 def test_train_finite(self):
  _,meta=train_selector(11,self.x,self.y,updates=3,batch=4)
  self.assertTrue(all(math.isfinite(v) for v in meta.values()))

class ProspectiveContract(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);torch.manual_seed(101);cls.model=GainNet().eval();cls.head=OptionValueNet().eval()
 def test_unique_panel_key(self):
  self.assertNotEqual(next(fresh_worlds_q(11,'n8_informative',count=2))[1],next(fresh_worlds_q(11,'n11_informative',count=2))[1])
 def test_panel_world_count(self):
  self.assertEqual(len(list(fresh_worlds_q(11,'n13_informative',count=2))),2)
 def test_panel_bad_seed(self):
  with self.assertRaises(ValueError):list(fresh_worlds_q(99,'n8_informative',count=2))
 def test_panel_bad_family(self):
  with self.assertRaises(ValueError):list(fresh_worlds_q(11,'n14_informative',count=2))
 def test_panel_bad_count(self):
  for c in (0,1,97):
   with self.assertRaises(ValueError):list(fresh_worlds_q(11,'n8_informative',count=c))
 def test_control_n6_n7_exact(self):
  for f in ('n6_iid_alias','n7_informative'):
   row=evaluate_panel_q(self.model,self.head,11,f,count=2)
   for r in row:
    self.assertEqual(r['student_conservative'],r['learned_guard'])
    self.assertEqual(r['student_raw'],r['learned_guard'])
 def test_zero_source_invariant(self):
  row=evaluate_panel_q(self.model,self.head,11,'n16_neutral_twelve',count=2)
  self.assertTrue(all(r['student_conservative']==r['learned_guard'] for r in row))
 def test_expensive_eval(self):
  row=evaluate_panel_q(self.model,self.head,11,'n10_expensive',count=2)
  self.assertEqual(len(row),2)
  self.assertTrue(all(math.isfinite(r['student_conservative']) for r in row))
 def test_new_cardinalities(self):
  for fam in ('n11_informative','n13_informative'):
   row=evaluate_panel_q(self.model,self.head,11,fam,count=2)
   self.assertEqual(len(row),2)
 def test_immutable_evaluation(self):
  before=(weight_digest(self.model),weight_digest(self.head))
  evaluate_panel_q(self.model,self.head,11,'n9_informative',count=2)
  self.assertEqual(before,(weight_digest(self.model),weight_digest(self.head)))
 def test_aggregate(self):
  s=summarize_q(evaluate_panel_q(self.model,self.head,11,'n8_informative',count=2))
  self.assertEqual(s['n8_informative']['n'],2)
  self.assertAlmostEqual(s['n8_informative']['gain_vs_fixed'],s['n8_informative']['student_conservative']-s['n8_informative']['info_gate'])

class Promotion(unittest.TestCase):
 @staticmethod
 def good():
  s={f:{'learned_guard':.3,'info_gate':.4,'student_raw':.45,'student_conservative':.45,
           'gain_vs_baseline':.10,'gain_vs_fixed':.05,'pair_gap':-.03} for f in FAMILIES_Q}
  for f in ('n6_iid_alias','n7_informative','n16_neutral_twelve','weak_negative','redundant_negative','n8_one_neutral'):
   s[f]={'learned_guard':.3,'info_gate':.3,'student_raw':.3,'student_conservative':.3,
         'gain_vs_baseline':0.,'gain_vs_fixed':0.,'pair_gap':0.}
  return s
 def test_all_true(self):
  self.assertTrue(all(frozen_gates_q(self.good(),{11:.05,23:.03,37:.02},True,True,selector_difference=.10).values()))
 def test_nontrivial_gate(self):
  g=frozen_gates_q(self.good(),{11:.05,23:.03,37:.02},True,True,selector_difference=.0)
  self.assertFalse(g['selector_nontrivial_vs_fixed_ge_0_025'])
 def test_reject_n6_mutation(self):
  s=self.good();s['n6_iid_alias']['student_raw']+=.001
  self.assertFalse(frozen_gates_q(s,{11:.05,23:.03,37:.02},True,True,selector_difference=.10)['n6_n7_exact_nonintervention'])
 def test_reject_n16_pair_gap(self):
  s=self.good();s['n16_informative']['pair_gap']=-.13
  self.assertFalse(frozen_gates_q(s,{11:.05,23:.03,37:.02},True,True,selector_difference=.10)['n16_gap_vs_pair_ge_minus_0_12'])
 def test_reject_historical(self):
  self.assertFalse(frozen_gates_q(self.good(),{11:.05,23:.03,37:.02},False,True,selector_difference=.10)['historical_n0i_weights_3of3'])
 def test_reject_mutation(self):
  self.assertFalse(frozen_gates_q(self.good(),{11:.05,23:.03,37:.02},True,False,selector_difference=.10)['both_model_weights_immutable'])
 def test_reject_missing(self):
  s=self.good();s.pop('n8_informative')
  with self.assertRaises(ValueError):frozen_gates_q(s,{11:.05,23:.03,37:.02},True,True,selector_difference=.10)
 def test_negative_target(self):
  s=self.good();s['n12_informative']['gain_vs_fixed']=-.04
  self.assertFalse(frozen_gates_q(s,{11:.05,23:.03,37:.02},True,True,selector_difference=.10)['worst_target_regression_vs_fixed_ge_minus_0_025'])

if __name__=='__main__':unittest.main()
