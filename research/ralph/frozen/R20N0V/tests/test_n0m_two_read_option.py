"""R20N0M bounded public option controls and immutable frozen-model regression."""
import unittest,random,math,inspect,torch
from src.voi_reference import PublicSource,PublicScene,expected_terminal
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.rollout_audit import Scores,choose,sample_world
from src.matched_action_gain import GainNet,LearnedPolicy,public_pair_policy
from src.n0g_neutral_dominance import NoNeutralReads
from src.n0m_two_read_option import (public_pair_indices,complement_candidate,PublicOption,
   paired_eval,aggregate,arms,gates,ARMS,FAMILIES_M)
from src.n0a_runner import weight_digest
from src.n0k_informative_address import FAMILIES_K,TARGETS
from src.n0m_runner import EVAL_SEEDS,COUNT


def scene(p=.95,c=.045,*,roles=('A','B','N'),budget=4):
 return PublicScene(tuple(PublicSource(r,p,c) for r in roles),max_reads=budget)

class ExitPolicy:
 def score(self,s,t):
  v,act=expected_terminal(s,t.bayesian_state(s))
  return Scores(tuple((i,-1.) for i in range(len(s.sources)) if i not in {j for j,_ in t.events}),v,act)

class ReadAFirst:
 def score(self,s,t):
  v,act=expected_terminal(s,t.bayesian_state(s))
  return Scores(tuple((i,1. if s.sources[i].role=='A' else -1.) for i in range(len(s.sources)) if i not in {j for j,_ in t.events}),v,act)

class PairIndexTests(unittest.TestCase):
 def test_pair_good(self):self.assertEqual(public_pair_indices(scene())[:2],(0,1))
 def test_reject_missing_role(self):self.assertIsNone(public_pair_indices(scene(roles=('A','A','N'))))
 def test_reject_budget(self):self.assertIsNone(public_pair_indices(scene(budget=1)))
 def test_cost_aware(self):
  s=PublicScene((PublicSource('A',.99,.16),PublicSource('A',.95,.015),PublicSource('B',.95,.015)))
  self.assertEqual(public_pair_indices(s)[:2],(1,2))
 def test_pair_deterministic(self):self.assertEqual(public_pair_indices(scene()),public_pair_indices(scene()))
 def test_pair_nonpositive_return(self):self.assertLess(public_pair_indices(scene(.60))[2],.3)
 def test_pair_public_order(self):
  s=scene(roles=('B','N','A','B'))
  self.assertEqual(public_pair_indices(s)[:2],(2,0))
 def test_pair_contract(self):
  self.assertEqual(tuple(inspect.signature(public_pair_indices).parameters),('scene',))

class CompletionTests(unittest.TestCase):
 def test_root_none(self):self.assertIsNone(complement_candidate(scene(),EvidenceTrace()))
 def test_sign_condition(self):
  t=EvidenceTrace(((0,1),));u=EvidenceTrace(((0,-1),))
  self.assertEqual(complement_candidate(scene(),t),complement_candidate(scene(),u))
 def test_complement_A(self):self.assertEqual(complement_candidate(scene(),EvidenceTrace(((0,1),)))[0],1)
 def test_complement_B(self):self.assertEqual(complement_candidate(scene(roles=('B','N','A')),EvidenceTrace(((0,1),)))[0],2)
 def test_negative_weak(self):self.assertIsNone(complement_candidate(scene(.55),EvidenceTrace(((0,1),))))
 def test_negative_costly(self):self.assertIsNone(complement_candidate(scene(.75,.16),EvidenceTrace(((0,1),))))
 def test_one_read_only(self):self.assertIsNone(complement_candidate(scene(),EvidenceTrace(((0,1),(1,-1)))))
 def test_neutral_first(self):self.assertIsNone(complement_candidate(scene(),EvidenceTrace(((2,1),))))
 def test_missing_other_role(self):
  s=scene(roles=('A','A','N'))
  self.assertIsNone(complement_candidate(s,EvidenceTrace(((0,1),))))
 def test_one_step_value(self):
  i,g=complement_candidate(scene(),EvidenceTrace(((0,1),)))
  self.assertEqual(i,1);self.assertGreater(g,.1)
 def test_budget_1_no_completion(self):
  s=scene(budget=1)
  self.assertIsNone(complement_candidate(s,EvidenceTrace(((0,1),))))

class OptionTests(unittest.TestCase):
 def setUp(self):
  self.s=scene();self.t=EvidenceTrace();self.base=NoNeutralReads(ExitPolicy())
 def act(self,p,t=None):
  t=self.t if t is None else t
  return choose(self.s,t.bayesian_state(self.s),p.score(self.s,t),mode='joint_mask')
 def test_root_forces(self):
  self.assertEqual(self.act(self.base),'EXIT(UNKNOWN)')
  self.assertTrue(self.act(PublicOption(self.base,root=True)).startswith('READ('))
 def test_root_pair_first(self):self.assertEqual(self.act(PublicOption(self.base,root=True,pair_start=True)),'READ(0)')
 def test_root_insufficient(self):
  s=scene(.6);p=PublicOption(NoNeutralReads(ExitPolicy()),root=True,pair_start=True)
  self.assertTrue(choose(s,EvidenceTrace().bayesian_state(s),p.score(s,EvidenceTrace()),mode='joint_mask').startswith('EXIT('))
 def test_completion_forces(self):
  self.assertEqual(self.act(PublicOption(self.base,completion=True),EvidenceTrace(((0,1),))),'READ(1)')
 def test_continuation_unmodified_when_disabled(self):
  t=EvidenceTrace(((0,1),))
  self.assertEqual(PublicOption(self.base,root=True).score(self.s,t),self.base.score(self.s,t))
 def test_terminal_at_pair(self):
  t=EvidenceTrace(((0,1),(1,1)))
  p=PublicOption(self.base,root=True,completion=True,pair_start=True,exit_after_pair=True)
  self.assertEqual(p.score(self.s,t).read_values,())
 def test_nonterminal_after_pair(self):
  t=EvidenceTrace(((0,1),(1,1)))
  p=PublicOption(self.base,root=True,completion=True,pair_start=True)
  self.assertEqual(p.score(self.s,t),self.base.score(self.s,t))
 def test_root_pair_finish_two(self):
  world=sample_world(self.s,random.Random(41))
  p=PublicOption(self.base,root=True,completion=True,pair_start=True,exit_after_pair=True)
  _,actions=execute_ordered(self.s,world,self.t,p,selection_mode='joint_mask')
  self.assertEqual(actions,('READ(0)','READ(1)',actions[-1]));self.assertEqual(len(actions),3)
 def test_no_forced_neutral(self):
  for p in arms(GainNet()):
   world=sample_world(self.s,random.Random(47))
   _,actions=execute_ordered(self.s,world,self.t,arms(GainNet())[p],selection_mode='joint_mask')
   self.assertNotIn('READ(2)',actions)
 def test_parameter_validation(self):
  with self.assertRaises(ValueError):PublicOption(self.base,pair_start=True)
  with self.assertRaises(ValueError):PublicOption(self.base,exit_after_pair=True)
 def test_inference_signature(self):
  self.assertEqual(tuple(inspect.signature(PublicOption.score).parameters),('self','scene','trace'))
 def test_no_hidden_source(self):
  from src import n0m_two_read_option as mod
  text=inspect.getsource(mod)
  self.assertNotIn('ExactVOI',text.replace('No ExactVOI',''))
  self.assertNotIn('.true_a',text)
  self.assertNotIn('.true_b',text)
 def test_different_root_address_if_score_bad(self):
  s=scene(roles=('A','B','A','N'));p=PublicOption(NoNeutralReads(ExitPolicy()),root=True,pair_start=True)
  self.assertEqual(choose(s,EvidenceTrace().bayesian_state(s),p.score(s,EvidenceTrace()),mode='joint_mask'),'READ(0)')

class EvaluationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.manual_seed(91981);cls.model=GainNet().eval()
 def test_params(self):self.assertEqual(self.model.count(),2705)
 def test_arms(self):self.assertEqual(tuple(arms(self.model)),ARMS[:-1])
 def test_fresh_seeds(self):
  self.assertEqual(COUNT,96);self.assertEqual(len(set(EVAL_SEEDS.values())),3)
  self.assertFalse(set(EVAL_SEEDS.values())&{6159111,6259123,6359137})
 def test_length(self):self.assertEqual(len(paired_eval(self.model,19,count=2,families=('n16_informative',))),2)
 def test_determinism(self):
  a=paired_eval(self.model,19,count=2,families=('n16_informative',))
  self.assertEqual(a,paired_eval(self.model,19,count=2,families=('n16_informative',)))
 def test_no_neutral(self):
  r=paired_eval(self.model,18,count=2,families=('n16_neutral_twelve',))
  for row in r:
   for a in ARMS[:-1]:self.assertEqual(row[a+'_neutral_reads'],0)
 def test_aggregate(self):
  agg=aggregate(paired_eval(self.model,19,count=2,families=FAMILIES_M))
  self.assertEqual(len(agg),16);self.assertEqual(len(TARGETS),13)
  self.assertIn('joint_interaction',agg['n16_informative'])
 def test_empty(self):
  with self.assertRaises(ValueError):aggregate([])
 def test_gates(self):
  agg=aggregate(paired_eval(self.model,19,count=2,families=FAMILIES_M))
  g=gates(agg,{11:{'pair_start_completion':.1},23:{'pair_start_completion':.2},37:{'pair_start_completion':.1}},True)
  self.assertTrue(g['historical_n0i_hashes_3of3'])
  self.assertIn('pair_start_n16_gap_ge_minus_0_10',g)
 def test_immutable(self):
  before=weight_digest(self.model)
  paired_eval(self.model,19,count=2,families=('n16_informative',))
  self.assertEqual(before,weight_digest(self.model))
 def test_negative_controls(self):
  rows=paired_eval(self.model,19,count=2,families=('weak_negative','redundant_negative'))
  self.assertEqual(len(rows),4)
  self.assertTrue(all(row['root_pair_forced']==0 for row in rows))
 def test_reward_finite(self):
  for row in paired_eval(self.model,19,count=2,families=('n16_informative',)):
   for a in ARMS:self.assertTrue(math.isfinite(row[a]))

if __name__=='__main__':unittest.main()
