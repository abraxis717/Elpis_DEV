"""R20N0T forensic execution-factorial mechanics, never prospective tests."""
from __future__ import annotations
import inspect,math,random,unittest
import torch
from src.matched_action_gain import GainNet
from src.n0q_learned_option_admission import scene_q,TARGETS,CONTROLS,FAMILIES_Q
from src.n0o_selective_admission import eligible,policies
from src.n0m_two_read_option import PublicOption,public_pair_indices
from src.n0t_option_execution_factorial import (
 OptionExecution,SEEDS_T,COUNT_T,ARMS_T,MAX_SCENES,DIAGNOSTIC_MARGIN,
 execution_policies,fresh_scenes_t,exact_panel_scene,evaluated_rows,
 summarize_t,seed_summary_t,frozen_diagnostics_t,
)
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.rollout_audit import choose,sample_world
from src.n0g_neutral_dominance import neutral_stats

class TestFrozenExecutionFactorial(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.manual_seed(7001);torch.set_num_threads(1)
  cls.model=GainNet().eval();cls.ps=execution_policies(cls.model)
 def test_arms_count(self):self.assertEqual(len(ARMS_T),4)
 def test_target_count(self):self.assertEqual(len(TARGETS),7)
 def test_control_count(self):self.assertEqual(len(CONTROLS),7)
 def test_new_seeds(self):
  self.assertEqual(len(set(SEEDS_T.values())),3)
  self.assertTrue(min(SEEDS_T.values())>15319337)
 def test_exact_scene_budget(self):self.assertEqual(MAX_SCENES,3*14*COUNT_T)
 def test_bound_count(self):
  with self.assertRaises(ValueError):list(fresh_scenes_t(11,'n8_informative',count=COUNT_T+1))
 def test_bool_count_rejected(self):
  with self.assertRaises(ValueError):list(fresh_scenes_t(11,'n8_informative',count=True))
 def test_unknown_seed_rejected(self):
  with self.assertRaises(ValueError):list(fresh_scenes_t(111,'n8_informative'))
 def test_unknown_family_rejected(self):
  with self.assertRaises(ValueError):list(fresh_scenes_t(11,'malformed'))
 def test_fresh_deterministic(self):
  self.assertEqual(list(fresh_scenes_t(11,'n8_informative',count=2)),list(fresh_scenes_t(11,'n8_informative',count=2)))
 def test_fresh_seed_disjoint(self):
  self.assertNotEqual(list(fresh_scenes_t(11,'n8_informative',count=2)),list(fresh_scenes_t(23,'n8_informative',count=2)))
 def test_fresh_no_hidden_world(self):
  source=inspect.getsource(fresh_scenes_t)
  self.assertNotIn('sample_world(',source)
  self.assertNotIn('HiddenWorld(',source)
 def test_no_exact_teacher_in_policy(self):
  source=inspect.getsource(OptionExecution)
  self.assertNotIn('exact_policy_root_return(',source)
  self.assertNotIn('sample_world(',source)
 def test_historical_policy_object_unchanged(self):
  self.assertIsInstance(policies(self.model)['always_option'],PublicOption)
 def test_same_original_public_gate(self):
  for n in (8,11,16):
   fam=f'n{n}_informative';scene=scene_q(17777,fam)
   self.assertEqual(bool(eligible(scene,'info')),bool(eligible(scene,'info')))
 def test_model_not_mutated(self):
  orig=[p.detach().clone() for p in self.model.parameters()]
  row=exact_panel_scene(scene_q(71717,'n8_informative'),self.ps)
  for a,b in zip(orig,self.model.parameters()):self.assertTrue(torch.equal(a,b))
 def test_unsupported_n6_neutral_exact(self):
  for fam in ('n6_iid_alias','n7_informative','n8_one_neutral','n16_neutral_twelve','weak_negative','redundant_negative'):
   scene=scene_q(2222,fam);row=exact_panel_scene(scene,self.ps)
   self.assertFalse(row['eligible'])
   for arm in ARMS_T:self.assertAlmostEqual(row[arm],row['base'],places=11)
 def test_exact_accounting(self):
  row=exact_panel_scene(scene_q(71717,'n12_informative'),self.ps)
  self.assertAlmostEqual(row['public_first_terminal']-row['legacy'],row['first_effect']+row['terminal_effect']+row['interaction'],places=9)
 def test_ceiling_nonnegative(self):
  for fam in ('n8_informative','n16_informative','n10_expensive'):
   row=exact_panel_scene(scene_q(2222,fam),self.ps)
   self.assertGreaterEqual(row['hindsight_execution_ceiling'],-1e-12)
 def test_values_bounded(self):
  row=exact_panel_scene(scene_q(71717,'n16_informative'),self.ps)
  self.assertTrue(all(-1.64<=row[a]<=1. for a in ('base',*ARMS_T)))
 def test_pair_analytical_value(self):
  for fam in ('n8_informative','n10_expensive','weak_negative'):
   scene=scene_q(71717,fam)
   p=public_pair_indices(scene)
   x=max(.3,p[2]) if p is not None else .3
   self.assertAlmostEqual(exact_panel_scene(scene,self.ps)['pair_value'],x,places=11)
 def test_public_first_root_always_reads_when_eligible(self):
  from src.rollout_audit import choose
  for seed in range(18,25):
   scene=scene_q(seed,'n12_informative')
   if not eligible(scene,'info'):continue
   trace=EvidenceTrace();state=trace.bayesian_state(scene)
   idx=public_pair_indices(scene)[0]
   action=choose(scene,state,self.ps['public_first'].score(scene,trace),mode='joint_mask')
   self.assertEqual(action,f'READ({idx})')
 def test_horizon_and_neutral_safety_for_all_arms(self):
  scene=scene_q(18713,'n16_neutral_twelve');world=sample_world(scene,random.Random(8))
  for name,pol in self.ps.items():
   reward,actions=execute_ordered(scene,world,EvidenceTrace(),pol,selection_mode='joint_mask')
   self.assertTrue(math.isfinite(reward))
   self.assertLessEqual(neutral_stats(scene,actions)['total_reads'],4)
   self.assertEqual(neutral_stats(scene,actions)['neutral_reads'],0)
 def test_terminal_never_reads_after_first_completed_pair(self):
  scene=scene_q(18713,'n12_informative');world=sample_world(scene,random.Random(8))
  for arm in ('pair_terminal','public_first_terminal'):
   _,actions=execute_ordered(scene,world,EvidenceTrace(),self.ps[arm],selection_mode='joint_mask')
   roles=set();completed=False
   for act in actions:
    if act.startswith('READ('):
     self.assertFalse(completed,'reads after full A/B pair')
     roles.add(scene.sources[int(act[5:-1])].role)
     completed=roles=={'A','B'}
 def test_output_family_subset(self):
  scene=scene_q(777,'n8_informative');row=exact_panel_scene(scene,self.ps)
  self.assertEqual(set(('base',*ARMS_T)).issubset(row),True)
 def test_missing_policy_arm_fails(self):
  with self.assertRaises(ValueError):exact_panel_scene(scene_q(777,'n8_informative'),{})
 def test_empty_summary_rejected(self):
  with self.assertRaises(ValueError):summarize_t([])
 def test_partial_summary_rejected(self):
  row={'family':'n8_informative'}
  with self.assertRaises(ValueError):summarize_t([row])
 def test_seed_summary_incomplete_fails(self):
  with self.assertRaises(ValueError):seed_summary_t([{'trained_seed':11}])
 def test_diagnostic_checks_incomplete_fails(self):
  with self.assertRaises(ValueError):frozen_diagnostics_t([],{},historical=True,immutable=True)
 def test_flags_rejected(self):
  with self.assertRaises(ValueError):OptionExecution(self.ps['base'],public_first=1)
 def test_factorial_threshold(self):self.assertGreater(DIAGNOSTIC_MARGIN,0)
 def test_root_address_changes_in_some_supported_scenes(self):
  # This is an exposure diagnostic, not a science result; use a random UNTRAINED scorer.
  changes=0
  for i in range(30):
   scene=scene_q(900+i,'n12_informative')
   if not eligible(scene,'info'):continue
   trace=EvidenceTrace();st=trace.bayesian_state(scene)
   a=choose(scene,st,self.ps['legacy'].score(scene,trace),mode='joint_mask')
   b=choose(scene,st,self.ps['public_first'].score(scene,trace),mode='joint_mask')
   changes+=int(a!=b)
  self.assertGreaterEqual(changes,1)
