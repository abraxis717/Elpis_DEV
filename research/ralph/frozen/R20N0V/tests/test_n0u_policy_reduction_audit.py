"""R20N0U tests use NONPROSPECTIVE sources only. Fresh bank never opened."""
from __future__ import annotations
import inspect,random,unittest,math
import torch
from src.matched_action_gain import GainNet
from src.n0q_learned_option_admission import scene_q,TARGETS,CONTROLS,FAMILIES_Q
from src.n0o_selective_admission import eligible
from src.n0t_option_execution_factorial import execution_policies
from src.n0m_two_read_option import public_pair_indices
from src.rollout_audit import choose,sample_world
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.n0u_policy_reduction_audit import (
 SEEDS_U,REPLICATES_U,SCENES_PER_REPLICATE,WORLDS_PER_SCENE,SCENE_LIMIT,WORLD_LIMIT,
 IndependentGatedPublicPair,independent_pair_actions,branch_equivalence,
 audit_given_scene_u,new_scene_u,new_world_u,report_summary_u,safety_gates_u,
)

class TestR20N0UPolicyReduction(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.manual_seed(7341);torch.set_num_threads(1)
  cls.model=GainNet().eval();cls.ps=execution_policies(cls.model)
  cls.ref=IndependentGatedPublicPair(cls.ps['base'])
 @staticmethod
 def pick(scene,pol,trace):
  return choose(scene,trace.bayesian_state(scene),pol.score(scene,trace),mode='joint_mask')
 def test_seed_disjoint_from_n0t(self):
  from src.n0t_option_execution_factorial import SEEDS_T
  self.assertFalse(set(SEEDS_U.values())&set(SEEDS_T.values()))
 def test_exact_scene_limit(self):self.assertEqual(SCENE_LIMIT,3*14*4*16)
 def test_world_limit(self):self.assertEqual(WORLD_LIMIT,SCENE_LIMIT*2)
 def test_targets_and_controls(self):self.assertEqual(len(TARGETS)+len(CONTROLS),len(FAMILIES_Q))
 def test_prospective_generation_isolated_from_mechanics(self):
  source=inspect.getsource(audit_given_scene_u)
  self.assertNotIn('new_scene_u(',source)
 def test_public_only_score_seam(self):
  code=inspect.getsource(IndependentGatedPublicPair.score)
  for prohibited in ('sample_world(', 'exact_policy_root_return(', 'true_a', 'true_b', 'torch.load('):
   self.assertNotIn(prohibited,code)
 def test_only_public_pair_and_base_imports(self):
  source=inspect.getsource(IndependentGatedPublicPair)
  self.assertNotIn('OptionValueNet',source)
 def test_n6_exact_ineligible(self):
  sc=scene_q(71702,'n6_iid_alias')
  self.assertFalse(eligible(sc,'info'))
  self.assertEqual(self.pick(sc,self.ref,EvidenceTrace()),self.pick(sc,self.ps['base'],EvidenceTrace()))
 def test_n7_ineligible(self):
  self.assertFalse(eligible(scene_q(7117,'n7_informative'),'info'))
 def test_negative_controls_ineligible(self):
  for f in ('weak_negative','redundant_negative','n16_neutral_twelve','n8_one_neutral'):
   self.assertFalse(eligible(scene_q(71702,f),'info'))
 def test_a_read_at_root(self):
  sc=scene_q(736,'n12_informative');self.assertTrue(eligible(sc,'info'))
  a,b,_=public_pair_indices(sc)
  self.assertEqual(self.pick(sc,self.ref,EvidenceTrace()),f'READ({a})')
 def test_b_read_after_a_both_signs(self):
  sc=scene_q(736,'n12_informative');a,b,_=public_pair_indices(sc)
  for sign in (-1,1):
   self.assertEqual(self.pick(sc,self.ref,EvidenceTrace().append(sc,a,sign)),f'READ({b})')
 def test_terminal_after_pair_all_signs(self):
  sc=scene_q(736,'n12_informative');a,b,_=public_pair_indices(sc)
  for sa in (-1,1):
   for sb in (-1,1):
    trace=EvidenceTrace(((a,sa),(b,sb)))
    self.assertTrue(self.pick(sc,self.ref,trace).startswith('EXIT('))
 def test_wrong_first_read_fails_closed(self):
  sc=scene_q(736,'n12_informative');a,b,_=public_pair_indices(sc)
  with self.assertRaises(ValueError):self.ref.score(sc,EvidenceTrace(((b,1),)))
 def test_wrong_second_read_fails_closed(self):
  sc=scene_q(736,'n12_informative');a,b,_=public_pair_indices(sc)
  extra=next(i for i in range(len(sc.sources)) if i not in (a,b))
  with self.assertRaises(ValueError):self.ref.score(sc,EvidenceTrace(((a,1),(extra,1))))
 def test_third_read_fails_closed(self):
  sc=scene_q(736,'n12_informative');a,b,_=public_pair_indices(sc)
  extra=next(i for i in range(len(sc.sources)) if i not in (a,b))
  with self.assertRaises(ValueError):self.ref.score(sc,EvidenceTrace(((a,1),(b,1),(extra,1))))
 def test_all_four_observation_paths(self):
  for f in ('n8_informative','n12_informative','n16_informative','n10_expensive'):
   sc=scene_q(736,f)
   if eligible(sc,'info'):
    n,k=branch_equivalence(sc,self.ps['public_first_terminal'],self.ref)
    self.assertEqual(n,7)
    self.assertEqual(k,0)
 def test_ineligible_no_branch_audit(self):
  self.assertIsNone(branch_equivalence(scene_q(736,'n6_iid_alias'),self.ps['public_first_terminal'],self.ref))
 def test_independent_pair_abstains_weak(self):
  sc=scene_q(736,'weak_negative');w=sample_world(sc,random.Random(2))
  self.assertEqual(independent_pair_actions(sc,w),(.3,('EXIT(UNKNOWN)',)))
 def test_public_pair_action_equivalence(self):
  for f in ('n8_informative','n12_informative','n16_informative','n10_expensive'):
   sc=scene_q(736,f)
   if not eligible(sc,'info'):continue
   w=sample_world(sc,random.Random(2107))
   reward,acts=execute_ordered(sc,w,EvidenceTrace(),self.ref,selection_mode='joint_mask')
   r,a=independent_pair_actions(sc,w)
   self.assertAlmostEqual(reward,r,places=12);self.assertEqual(acts,a)
 def test_given_scene_prospective_not_called(self):
  s=inspect.getsource(audit_given_scene_u)
  self.assertNotIn('new_scene_u(',s)
  self.assertNotIn('new_world_u(',s)
 def test_world_count_zero_rejected(self):
  with self.assertRaises(ValueError):audit_given_scene_u(self.model,scene_q(736,'n8_informative'),[],seed=11,family='n8_informative',rep=0,index=0)
 def test_world_count_too_large_rejected(self):
  sc=scene_q(736,'n8_informative');w=sample_world(sc,random.Random(2))
  with self.assertRaises(ValueError):audit_given_scene_u(self.model,sc,[w]*3,seed=11,family='n8_informative',rep=0,index=0)
 def test_single_scene_exact_and_realized(self):
  sc=scene_q(736,'n12_informative');w=sample_world(sc,random.Random(2))
  row=audit_given_scene_u(self.model,sc,[w],seed=11,family='n12_informative',rep=0,index=0)
  self.assertEqual(row['branch_mismatch'],0)
  self.assertAlmostEqual(row['joint_exact'],row['gated_pair_exact'],places=10)
  self.assertAlmostEqual(row['joint_exact'],row['analytic_pair'],places=10)
  self.assertAlmostEqual(row['joint_realized'],row['pair_realized'],places=12)
 def test_no_model_mutation(self):
  sc=scene_q(736,'n12_informative');w=sample_world(sc,random.Random(2))
  prior=[p.detach().clone() for p in self.model.parameters()]
  audit_given_scene_u(self.model,sc,[w],seed=11,family='n12_informative',rep=0,index=0)
  self.assertTrue(all(torch.equal(a,b) for a,b in zip(prior,self.model.parameters())))
 def test_ineligible_exact_invariance(self):
  sc=scene_q(736,'n6_iid_alias');w=sample_world(sc,random.Random(2))
  r=audit_given_scene_u(self.model,sc,[w],seed=11,family='n6_iid_alias',rep=0,index=0)
  self.assertEqual(r['eligible'],0)
  self.assertAlmostEqual(r['joint_exact'],r['legacy_exact'],places=12)
  self.assertAlmostEqual(r['joint_exact'],r['gated_pair_exact'],places=12)
 def test_small_exact_values_are_finite(self):
  sc=scene_q(736,'n10_expensive');w=sample_world(sc,random.Random(2))
  r=audit_given_scene_u(self.model,sc,[w],seed=11,family='n10_expensive',rep=0,index=0)
  self.assertTrue(all(math.isfinite(r[k]) for k in ('joint_exact','gated_pair_exact','legacy_exact')))
 def test_reject_partial_summary(self):
  with self.assertRaises(ValueError):report_summary_u([])
 def test_invalid_seed_rejected_before_generation(self):
  with self.assertRaises(ValueError):new_scene_u(999,'n8_informative',0,0)
 def test_invalid_family_rejected(self):
  with self.assertRaises(ValueError):new_scene_u(11,'not-a-family',0,0)
 def test_out_of_bounds_replicate_rejected(self):
  with self.assertRaises(ValueError):new_scene_u(11,'n8_informative',REPLICATES_U,0)
 def test_out_of_bounds_episode_rejected(self):
  with self.assertRaises(ValueError):new_scene_u(11,'n8_informative',0,SCENES_PER_REPLICATE)
 def test_bool_episode_rejected(self):
  with self.assertRaises(ValueError):new_scene_u(11,'n8_informative',0,True)
 def test_world_bound_rejected(self):
  with self.assertRaises(ValueError):new_world_u(None,11,'n8_informative',0,0,WORLDS_PER_SCENE)
 def test_gates_fail_on_missing_bank(self):
  with self.assertRaises(Exception):safety_gates_u([],{})
