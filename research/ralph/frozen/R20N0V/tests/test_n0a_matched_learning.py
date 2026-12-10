from __future__ import annotations
import unittest,random,math,inspect,torch
from src.matched_action_gain import *
from src.n0a_runner import adjudicate,weight_digest
from src.rollout_audit import choose,sample_world

class MatchedLearning(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_public_sample_shapes(self):
  for fam in FAMILIES:
   s=generate_scene(25,fam)
   self.assertEqual(len(s.sources),6 if fam=='held_n6' else 4)
   self.assertEqual(s.max_reads,4)
 def test_bad_family(self):
  with self.assertRaises(ValueError):generate_scene(1,'not-family')
 def test_invalid_cardinality(self):
  with self.assertRaises(ValueError):generate_scene(1,'weak',n=5)
 def test_repro_scene(self):self.assertEqual(generate_scene(44,'strong'),generate_scene(44,'strong'))
 def test_training_no_held_cardinality(self):self.assertNotIn('held_n6',TRAIN_FAMILIES)
 def test_feature_count_finite(self):
  scene=generate_scene(33,'strong')
  x=features(scene,EvidenceTrace(),0)
  self.assertEqual(x.shape,(22,));self.assertTrue(bool(torch.isfinite(x).all()))
 def test_feature_refuses_observed_candidate(self):
  scene=generate_scene(12,'strong');trace=EvidenceTrace(((0,1),))
  with self.assertRaises(ValueError):features(scene,trace,0)
 def test_public_source_independence(self):
  scene=generate_scene(3,'strong')
  x=features(scene,EvidenceTrace(),0)
  w1=HiddenWorld(1,1,(1,1,1,1));w2=HiddenWorld(-1,-1,(-1,-1,-1,-1))
  self.assertNotEqual(w1,w2);self.assertTrue(torch.equal(x,features(scene,EvidenceTrace(),0)))
 def test_same_evidence_different_order_public_summary(self):
  scene=generate_scene(3,'conflict')
  a=features(scene,EvidenceTrace(((0,1),(1,-1))),2)
  b=features(scene,EvidenceTrace(((1,-1),(0,1))),2)
  self.assertTrue(torch.equal(a,b)) # Nonrecurrent pilot; chronological native replay separately qualified
 def test_candidate_permutation_root(self):
  scene=generate_scene(123,'strong')
  perm=(2,0,3,1)
  pscene=PublicScene(tuple(scene.sources[i] for i in perm))
  for j,original in enumerate(perm):
   self.assertTrue(torch.equal(features(pscene,EvidenceTrace(),j),features(scene,EvidenceTrace(),original)))
 def test_teacher_full_horizon_more_than_myopic_strong(self):
  scene=PublicScene((PublicSource('A',.99,.015),PublicSource('B',.99,.015)),max_reads=4)
  rows=teacher_row(scene,EvidenceTrace())
  self.assertTrue(all(yfull>ymyopic+.1 for _,yfull,ymyopic in rows))
 def test_myopic_root_not_profitable(self):
  scene=generate_scene(100,'strong')
  for _,_,myo in teacher_row(scene,EvidenceTrace()):self.assertLess(myo,0)
 def test_weak_reference_abstains(self):
  scene=generate_scene(2,'weak')
  self.assertEqual(ExactVOI(scene).solve().choice,'EXIT(UNKNOWN)')
 def test_redundancy_all_feasible_false(self):
  s=generate_scene(4,'redundant')
  self.assertFalse(any(feasible_after(s,PublicState(),i) for i in range(4)))
 def test_nets_equal_parameter_count(self):
  a,b=GainNet(),GainNet();self.assertEqual(a.count(),b.count());self.assertEqual(a.count(),2705)
 def test_malformed_features_refused(self):
  with self.assertRaises(ValueError):GainNet()(torch.zeros(12))
 def test_budget_guard(self):
  for kw in ({'updates':0},{'batch_size':129}):
   with self.assertRaises(ValueError):fit(1,scenes=1,**kw)
 def test_small_deterministic_training(self):
  a,_=fit(11,scenes=6,trajectories=1,updates=3,batch_size=8)
  b,_=fit(11,scenes=6,trajectories=1,updates=3,batch_size=8)
  self.assertEqual({x:weight_digest(v) for x,v in a.items()},
                   {x:weight_digest(v) for x,v in b.items()})
 def test_eval_weights_immutable(self):
  arms,_=fit(12,scenes=4,trajectories=1,updates=2,batch_size=8)
  h={k:weight_digest(v) for k,v in arms.items()}
  extended_evaluate(arms,seed=77,count=2,families=('strong',))
  self.assertEqual(h,{k:weight_digest(v) for k,v in arms.items()})
 def test_no_private_world_in_policy_api(self):
  self.assertEqual(tuple(inspect.signature(LearnedPolicy.score).parameters),('self','scene','trace'))
 def test_pair_weak(self):
  s=generate_scene(90,'weak');w=sample_world(s,random.Random(7))
  self.assertEqual(public_pair_policy(s,w),(.3,0))
 def test_exact_oracle_bounded_and_terminal(self):
  s=generate_scene(90,'strong');w=sample_world(s,random.Random(7))
  v,n,nodes=exact_oracle_rollout(s,w)
  self.assertTrue(math.isfinite(v));self.assertLessEqual(n,4);self.assertLessEqual(nodes,12000*5)
 def test_depth_regret_nonnegative(self):
  s=generate_scene(4,'mixed');w=sample_world(s,random.Random(9))
  p=LearnedPolicy(GainNet())
  ds=executed_depth_regret(s,w,p)
  self.assertTrue(all(d['regret']>=0 for d in ds));self.assertEqual(ds[-1]['action'][:5],'EXIT(')
 def test_pilot_summary(self):
  arms,_=fit(11,scenes=5,trajectories=1,updates=3,batch_size=8)
  r=inspected_evaluate(arms,seed=90,count=2,families=('strong','weak'))
  self.assertEqual(len(r),4)
  self.assertEqual(set(summary_extended(r)),{'strong','weak'})
 def test_no_false_qualification(self):
  fake={f:{'delta_vs_myopic':0,'delta_vs_pair':-.5,'full_horizon':.10} for f in FAMILIES}
  self.assertEqual(adjudicate(fake)[0],'SCIENTIFIC_NONQUAL')
 def test_gate_requires_all_families(self):
  with self.assertRaises(ValueError):adjudicate({'strong':{}})

if __name__=='__main__':unittest.main()
