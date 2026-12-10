"""R20N0R regression: exact expectation and matched teacher/support ablation."""
from __future__ import annotations
import inspect,itertools,math,random,unittest
import torch
from src.n0a_runner import weight_digest
from src.matched_action_gain import GainNet
from src.voi_reference import PublicSource,PublicScene
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.rollout_audit import HiddenWorld,sample_world
from unittest.mock import patch
from src.n0o_selective_admission import policies,eligible
from src.n0q_learned_option_admission import (
    OptionValueNet,scene_q,train_selector,TRAIN_FAMILIES,TARGETS,FAMILIES_Q)
from src.n0r_exact_option_teacher import exact_policy_root_return,MAX_EXACT_NODES
from src.n0r_exact_teacher_factorial import (
 EVAL_SEEDS_R,EVAL_COUNT_R,STUDENT_ARMS,ARMS_R,EXPECTED_Q_HEAD,
 MatchedBank,matched_training_bank,bank_diagnostics,train_factorial,policy_arms,
 fresh_worlds_r,paired_eval_r,summarize_r,frozen_gates_r)


def brute_expected(scene,policy):
 total=0.
 for a,b in itertools.product((-1,1),repeat=2):
  for signs in itertools.product((-1,1),repeat=len(scene.sources)):
   p=.25
   for src,sign in zip(scene.sources,signs):
    if src.role=='N':p*=.5
    else:
     latent=a if src.role=='A' else b
     p*=src.reliability if sign==latent else 1-src.reliability
   if p==0:continue
   reward,_=execute_ordered(scene,HiddenWorld(a,b,tuple(signs)),EvidenceTrace(),policy,selection_mode='joint_mask')
   total+=p*reward
 return total

class ExactOracle(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);torch.manual_seed(31);cls.model=GainNet().eval()
  cls.policies=policies(cls.model)
 def test_two_read_product_return(self):
  s=PublicScene((PublicSource('A',.9,.045),PublicSource('B',.9,.045)))
  self.assertAlmostEqual(exact_policy_root_return(s,self.policies['always_option']).value,.55,places=7)
 def test_uses_public_probabilities(self):
  s=PublicScene((PublicSource('A',.9,.045),PublicSource('B',.8,.045),PublicSource('N',.5,.045)))
  for name in ('always_option','learned_guard'):
   e=exact_policy_root_return(s,self.policies[name])
   self.assertAlmostEqual(e.value,brute_expected(s,self.policies[name]),places=9)
 def test_four_source_enumeration(self):
  s=PublicScene((PublicSource('A',.7,.045),PublicSource('B',.86,.045),
                 PublicSource('B',.97,.16),PublicSource('A',.89,.045)))
  for name in ('always_option','learned_guard'):
   self.assertAlmostEqual(exact_policy_root_return(s,self.policies[name]).value,
                           brute_expected(s,self.policies[name]),places=8)
 def test_perfect_sources_no_impossible_branch(self):
  s=PublicScene((PublicSource('A',1.,.045),PublicSource('B',1.,.045)))
  self.assertAlmostEqual(exact_policy_root_return(s,self.policies['always_option']).value,.91,places=8)
 def test_abstain_weak(self):
  s=scene_q(9939,'weak_negative')
  x=exact_policy_root_return(s,self.policies['learned_guard'])
  self.assertTrue(math.isfinite(x.value))
  self.assertAlmostEqual(x.value,brute_expected(s,self.policies['learned_guard']),places=8)
 def test_read_budget_zero(self):
  s=PublicScene((PublicSource('A',.9,.045),PublicSource('B',.9,.045)),max_reads=0)
  self.assertAlmostEqual(exact_policy_root_return(s,self.policies['always_option']).value,.3)
 def test_node_bound_rejection(self):
  s=PublicScene((PublicSource('A',.9,.045),PublicSource('B',.9,.045)))
  with self.assertRaises(RuntimeError):exact_policy_root_return(s,self.policies['always_option'],max_nodes=1)
  for limit in (0,MAX_EXACT_NODES+1,1.1):
   with self.assertRaises(ValueError):exact_policy_root_return(s,self.policies['always_option'],max_nodes=limit)
 def test_no_hidden_world_in_exact(self):
  src=inspect.getsource(exact_policy_root_return)
  for text in ('HiddenWorld','sample_world','terminal_reward','ExactVOI','true_a','true_b'):
   self.assertNotIn(text,src)
 def test_exact_does_not_mutate_model(self):
  before=weight_digest(self.model)
  s=scene_q(7213,'n16_informative')
  exact_policy_root_return(s,self.policies['always_option'])
  self.assertEqual(weight_digest(self.model),before)
 def test_bounded_source_count(self):
  for n in (8,10,12,16):
   s=scene_q(5115,f'n{n}_informative')
   r=exact_policy_root_return(s,self.policies['always_option'])
   self.assertLessEqual(r.visited_nodes,31)

class MatchedFactorial(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);torch.manual_seed(311);cls.model=GainNet().eval()
  cls.bank=matched_training_bank(cls.model,11,scenes_per_family=2,worlds_per_scene=2)
 def test_training_bank_shapes(self):
  b=self.bank
  self.assertEqual(b.x.shape,(20,14));self.assertEqual(b.mc.shape,(20,));self.assertEqual(b.exact.shape,(20,))
  self.assertEqual(b.eligible.shape,(20,));self.assertEqual(len(b.families),20)
 def test_supported_and_unsupported(self):
  self.assertTrue(bool(self.bank.eligible.any()));self.assertTrue(bool((~self.bank.eligible).any()))
 def test_stable_bank(self):
  b=matched_training_bank(self.model,11,scenes_per_family=2,worlds_per_scene=2)
  self.assertTrue(torch.equal(b.x,self.bank.x));self.assertTrue(torch.equal(b.mc,self.bank.mc))
  self.assertTrue(torch.equal(b.exact,self.bank.exact));self.assertTrue(torch.equal(b.eligible,self.bank.eligible))
 def test_exact_independent_of_world_samples(self):
  more=matched_training_bank(self.model,11,scenes_per_family=2,worlds_per_scene=3)
  self.assertTrue(torch.equal(more.exact,self.bank.exact))
  self.assertTrue(torch.equal(more.x,self.bank.x))
 def test_teacher_contrast(self):
  d=bank_diagnostics(self.bank)
  self.assertEqual((d['scenes'],d['eligible_scenes']+d['ineligible_scenes']),(20,20))
  self.assertGreater(d['exact_nodes'],0)
  for key,value in d.items():
   self.assertTrue(math.isfinite(value),key)
 def test_reproduce_mc_original(self):
  heads,_=train_factorial(11,self.bank,updates=4,batch=4)
  ref,_=train_selector(11,self.bank.x,self.bank.mc,updates=4,batch=4)
  self.assertEqual(weight_digest(heads['mc_all']),weight_digest(ref))
 def test_all_four_same_initial_architecture(self):
  heads,meta=train_factorial(11,self.bank,updates=3,batch=4)
  self.assertEqual(set(heads),set(STUDENT_ARMS));self.assertTrue(all(h.count()==257 for h in heads.values()))
  self.assertTrue(all(info['updates']==3 for info in meta.values()))
 def test_support_trains_only_masked(self):
  _,meta=train_factorial(11,self.bank,updates=3,batch=4)
  self.assertEqual(meta['exact_support']['rows'],int(self.bank.eligible.sum()))
  self.assertEqual(meta['mc_support']['rows'],int(self.bank.eligible.sum()))
  self.assertEqual(meta['exact_all']['rows'],20)
 def test_training_deterministic(self):
  a,_=train_factorial(11,self.bank,updates=3,batch=4)
  b,_=train_factorial(11,self.bank,updates=3,batch=4)
  self.assertEqual({k:weight_digest(v) for k,v in a.items()},
                   {k:weight_digest(v) for k,v in b.items()})
 def test_train_does_not_mutate_parent(self):
  before=weight_digest(self.model)
  train_factorial(11,self.bank,updates=3,batch=4)
  self.assertEqual(before,weight_digest(self.model))
 def test_policy_wrapper_public_only(self):
  heads,_=train_factorial(11,self.bank,updates=3,batch=4)
  arms=policy_arms(self.model,heads)
  self.assertEqual(set(arms),set(ARMS_R)-{'pair'})
  self.assertTrue(all(arms[x].threshold==.015 for x in STUDENT_ARMS))
  for name in STUDENT_ARMS:
   self.assertFalse(arms[name].admitted(scene_q(23311,'n7_informative')))
 def test_matched_rollout_synthetic_disjoint_world(self):
  heads,_=train_factorial(11,self.bank,updates=3,batch=4)
  scene=scene_q(9911191,'n16_informative')
  world=sample_world(scene,random.Random(199116))
  before={n:weight_digest(h) for n,h in heads.items()}
  with patch('src.n0r_exact_teacher_factorial.fresh_worlds_r',return_value=iter(((0,scene,world),))):
   rows=paired_eval_r(self.model,heads,11,'n16_informative',count=2)
  self.assertEqual(len(rows),1)
  self.assertEqual(set(STUDENT_ARMS),set(n for n in heads))
  self.assertTrue(all(math.isfinite(rows[0][n]) for n in (*STUDENT_ARMS,'info_gate','learned_guard','pair')))
  self.assertEqual(before,{n:weight_digest(h) for n,h in heads.items()})
 def test_synthetic_n6_support_policy_exact_nonintervention(self):
  heads,_=train_factorial(11,self.bank,updates=3,batch=4)
  scene=scene_q(9911192,'n6_iid_alias')
  world=sample_world(scene,random.Random(199117))
  with patch('src.n0r_exact_teacher_factorial.fresh_worlds_r',return_value=iter(((0,scene,world),))):
   row=paired_eval_r(self.model,heads,11,'n6_iid_alias',count=2)[0]
  self.assertEqual(row['eligible'],0)
  self.assertTrue(all(row[n]==row['learned_guard'] for n in STUDENT_ARMS))
 def test_synthetic_family_summary_factorial(self):
  heads,_=train_factorial(11,self.bank,updates=3,batch=4)
  scene=scene_q(9911193,'n10_informative')
  world=sample_world(scene,random.Random(199118))
  with patch('src.n0r_exact_teacher_factorial.fresh_worlds_r',return_value=iter(((0,scene,world),))):
   row=paired_eval_r(self.model,heads,11,'n10_informative',count=2)
  z=summarize_r(row)['n10_informative']
  self.assertAlmostEqual(z['exact_vs_mc'],z['exact_support']-z['mc_all'])
  self.assertAlmostEqual(z['exact_vs_fixed'],z['exact_support']-z['info_gate'])
 def test_training_invalid_seed(self):
  with self.assertRaises(ValueError):matched_training_bank(self.model,999,scenes_per_family=2,worlds_per_scene=2)
 def test_training_invalid_budgets(self):
  for kw in ({'scenes_per_family':1},{'scenes_per_family':25},{'worlds_per_scene':1},{'worlds_per_scene':13}):
   with self.assertRaises(ValueError):matched_training_bank(self.model,11,**kw)
 def test_wrong_factorial_arm(self):
  with self.assertRaises(ValueError):policy_arms(self.model,{'mc_all':OptionValueNet()})
 def test_original_head_digests(self):
  self.assertEqual(len(EXPECTED_Q_HEAD),3)
  self.assertTrue(all(len(v)==64 for v in EXPECTED_Q_HEAD.values()))
 def test_no_out_of_support_inference(self):
  source=inspect.getsource(policy_arms)
  self.assertNotIn('exact_policy_root_return',source)
  self.assertNotIn('sample_world',source)
 def test_phase_training_scene_names(self):
  self.assertEqual(len(TRAIN_FAMILIES),10)
  self.assertEqual(len(TARGETS),7)

class ProspectAndGate(unittest.TestCase):
 def test_fresh_seeds_unique(self):
  self.assertEqual(len(EVAL_SEEDS_R),3)
  self.assertEqual(len(set(EVAL_SEEDS_R.values())),3)
  self.assertTrue(all(s>14000000 for s in EVAL_SEEDS_R.values()))
 def test_r20n0q_bank_not_reused(self):
  from src.n0q_learned_option_admission import EVAL_SEEDS
  self.assertTrue(set(EVAL_SEEDS_R.values()).isdisjoint(EVAL_SEEDS.values()))
 def test_frozen_eval_count(self):
  self.assertEqual(EVAL_COUNT_R,96)
 def test_reject_invalid_eval_seed_without_generating_scene(self):
  with self.assertRaises(ValueError):next(fresh_worlds_r(333,'n8_informative',count=2))
 def test_reject_invalid_eval_family_without_generating_scene(self):
  with self.assertRaises(ValueError):next(fresh_worlds_r(11,'invalid',count=2))
 def test_reject_invalid_eval_count_without_generating_scene(self):
  with self.assertRaises(ValueError):next(fresh_worlds_r(11,'n8_informative',count=97))
 def test_no_fresh_eval_in_tests(self):
  source=inspect.getsource(ProspectAndGate)
  self.assertNotIn('next(fresh_worlds_r(11,\'n8_informative\',count=2))',source)
 def test_gate_reject_missing_family(self):
  s=self.good();s.pop('n8_informative')
  with self.assertRaises(ValueError):self.eval_gates(s)
 def test_gate_reject_missing_seed(self):
  with self.assertRaises(ValueError):self.eval_gates(self.good(),{11:0.1,23:0.1})
 def test_promotion_fixture_all_green(self):
  self.assertTrue(all(self.eval_gates(self.good()).values()))
 def test_bad_teacher_contrast(self):
  self.assertFalse(self.eval_gates(self.good(),teacher_mae=0.0)['genuine_mc_exact_label_contrast_mae_gt_0_002'])
 def test_bad_differences(self):
  self.assertFalse(self.eval_gates(self.good(),difference=0.)['genuine_exact_support_vs_mc_admission_difference_ge_0_025'])
 def test_bad_historical(self):
  self.assertFalse(self.eval_gates(self.good(),historical=False)['historical_r20n0i_hashes_3of3'])
 def test_bad_mc_head_parity(self):
  self.assertFalse(self.eval_gates(self.good(),mc_parity=False)['historical_r20n0q_mc_head_hashes_3of3'])
 def test_bad_weights(self):
  self.assertFalse(self.eval_gates(self.good(),immutable=False)['inference_immutable_all_heads'])
 def test_bad_seed_gain(self):
  self.assertFalse(self.eval_gates(self.good(),per={11:.1,23:-.02,37:-.01})['exact_support_seed_gains_vs_fixed_positive_2of3'])
 def test_bad_target_gain(self):
  s=self.good();s['n10_informative']['exact_vs_fixed']=-.04
  self.assertFalse(self.eval_gates(s)['exact_support_worst_family_regression_vs_fixed_ge_minus_0_025'])
 def test_bad_control(self):
  s=self.good();s['n6_iid_alias']['exact_support']+=.01
  self.assertFalse(self.eval_gates(s)['n6_n7_exact_nonintervention'])
 def test_bad_n16(self):
  s=self.good();s['n16_informative']['exact_pair_gap']=-.15
  self.assertFalse(self.eval_gates(s)['exact_support_n16_pair_gap_ge_minus_0_12'])
 @staticmethod
 def good():
  s={fam:{'learned_guard':.3,'info_gate':.35,'mc_all':.31,'mc_support':.32,
            'exact_all':.34,'exact_support':.40,'exact_vs_fixed':.05,'exact_vs_mc':.09,
            'exact_vs_baseline':.10,'exact_pair_gap':-.03} for fam in FAMILIES_Q}
  for fam in ('n6_iid_alias','n7_informative','n16_neutral_twelve','weak_negative','redundant_negative','n8_one_neutral'):
   s[fam].update({'learned_guard':.3,'info_gate':.3,'mc_all':.3,'mc_support':.3,
                  'exact_all':.3,'exact_support':.3,'exact_vs_fixed':0.,'exact_vs_mc':0.,
                  'exact_vs_baseline':0.,'exact_pair_gap':0.})
  return s
 @classmethod
 def eval_gates(cls,s,per=None,**kw):
  return frozen_gates_r(s,{11:.05,23:.05,37:.05} if per is None else per,
                        historical=kw.get('historical',True),mc_parity=kw.get('mc_parity',True),
                        immutable=kw.get('immutable',True),difference=kw.get('difference',.1),
                        teacher_mae=kw.get('teacher_mae',.1))

if __name__=='__main__':unittest.main()
