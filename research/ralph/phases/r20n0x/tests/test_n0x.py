"""R20N0X focused inference, teacher, and safety tests (no prospective seeds)."""
import hashlib,math,unittest
from src.voi_reference import (PublicState,ExactVOI,posterior,expected_terminal,PublicSource,PublicScene)
from src.n0v_independent_reference import best_pair
from n0w_residual_ceiling import scene_for as w_scene
from n0x_public_residual_policy import (_context,_features,choose,terminal_action,FEATURES)
from n0x_residual_training import (make_training_rows,fit,train,evaluate_scene,scene_for,_last_q,FAMILIES,TARGETS,CONTROLS)

class N0XTests(unittest.TestCase):
 def _pair_state(self,seed=3131,family='n8_informative',a=1,b=-1):
  scene=scene_for(seed,family);p=best_pair(scene)
  self.assertIsNotNone(p)
  return scene,PublicState().append(scene,p.a,a).append(scene,p.b,b)
 def test_no_oracle_inference_imports(self):
  import n0x_public_residual_policy as policy
  for forbidden in ('ExactVOI','expected_terminal','predictive_sign_probability','random','numpy'):
   self.assertFalse(hasattr(policy,forbidden),forbidden)
 def test_zero_model_stops(self):
  scene,state=self._pair_state()
  self.assertIsNone(choose(scene,state,(0.,)*FEATURES,(0.,)*FEATURES))
 def test_budget_and_action_index(self):
  scene,state=self._pair_state()
  hot=(1.,)+(0.,)*(FEATURES-1)
  first=choose(scene,state,hot,hot)
  self.assertIsInstance(first,int)
  self.assertNotIn(first,{i for i,_ in state.observations})
  nxt=state.append(scene,first,+1)
  second=choose(scene,nxt,hot,hot)
  self.assertNotIn(second,{i for i,_ in nxt.observations})
  last=nxt.append(scene,second,-1)
  self.assertIsNone(choose(scene,last,hot,hot))
 def test_posterior_and_terminal_agreement(self):
  for family in ('n8_informative','n12_cheap_repeat','n8_asymmetric','n8_perfect'):
   for seed in (211,333):
    scene=scene_for(seed,family);p=best_pair(scene)
    for a in (-1,1):
     for b in (-1,1):
      st=PublicState().append(scene,p.a,a).append(scene,p.b,b)
      ma,mb,_=posterior(scene,st)
      o=_context(scene,st)
      self.assertAlmostEqual(o[0],ma,places=10)
      self.assertAlmostEqual(o[1],mb,places=10)
      self.assertEqual(terminal_action(scene,st),expected_terminal(scene,st)[1])
 def test_high_cost_terminal_and_perfect_control(self):
  for family in ('n8_perfect','n8_max2'):
   scene,state=self._pair_state(family=family)
   a=(0.,)*FEATURES
   result=evaluate_scene(scene,(a,a))
   self.assertEqual(result['learned_gain'],0.)
 def test_out_of_support_zero(self):
  a=(0.,)*FEATURES
  for family in CONTROLS:
   result=evaluate_scene(scene_for(7172,family),(a,a))
   self.assertEqual(result['learned_gain'],0.)
   self.assertEqual(result['oracle_gain'],0.)
 def test_synthetic_ood_scene(self):
  for family in ('n9_ood','n13_ood'):
   scene=scene_for(711,family)
   self.assertEqual(len(scene.sources),int(family[1:family.index('_')]))
   self.assertTrue(all(s.role in ('A','B') for s in scene.sources))
 def test_one_extra_q_is_exact_one_step(self):
  scene,state=self._pair_state()
  i=next(i for i,s in enumerate(scene.sources) if s.role=='A' and i not in {k for k,_ in state.observations})
  nxt=state.append(scene,i,+1)
  d=ExactVOI(scene).solve(nxt)
  for j,q in d.read_q:
   self.assertAlmostEqual(q,_last_q(scene,nxt,j),places=11)
 def test_feature_dimensions_and_bounds(self):
  scene,state=self._pair_state()
  for i,s in enumerate(scene.sources):
   if i in {k for k,_ in state.observations}:continue
   f=_features(scene,state,i)
   self.assertEqual(len(f),FEATURES)
   self.assertTrue(all(math.isfinite(t) for t in f))
 def test_perfect_contradiction_rejected(self):
  s=PublicScene(tuple(PublicSource('A',1.,0.) for _ in range(4)) + tuple(PublicSource('B',.9,.01) for _ in range(4)))
  st=PublicState().append(s,0,+1).append(s,1,-1)
  with self.assertRaises(ValueError):_context(s,st)
 def test_training_determinism_no_eval_bank(self):
  x1,meta1=train(31072001,per_family=2)
  x2,meta2=train(31072001,per_family=2)
  self.assertEqual(meta1['weights_sha256'],meta2['weights_sha256'])
  self.assertEqual(meta1['parameters'],2*FEATURES)
  self.assertTrue(all(not w.flags.writeable for w in x1))
 def test_learned_head_below_exact_ceiling(self):
  heads,meta=train(31072023,per_family=2)
  for i,f in enumerate(FAMILIES):
   r=evaluate_scene(scene_for(11390+i,f),heads)
   self.assertLessEqual(r['learned_gain'],r['oracle_gain']+1e-8)
   self.assertLessEqual(r['extra_reads'],2+1e-8)
 def test_training_rows_bounded(self):
  roots,after,c=make_training_rows(31072037,per_family=1)
  self.assertGreater(len(roots),0)
  self.assertGreater(len(after),0)
  self.assertLessEqual(len(roots),160000)
  self.assertLessEqual(len(after),160000)
 def test_tie_determinism(self):
  s,st=self._pair_state()
  weights=(1.,)+(0.,)*(FEATURES-1)
  first=choose(s,st,weights,weights)
  self.assertEqual(first,min(i for i,x in enumerate(s.sources) if i not in {j for j,_ in st.observations} and x.role in ('A','B')))

if __name__=='__main__':unittest.main()
