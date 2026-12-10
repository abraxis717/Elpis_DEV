"""Focused R20N0W mechanical and independent reference checks."""
import math, random, unittest
from src.voi_reference import PublicSource,PublicScene,PublicState,ExactVOI,expected_terminal,predictive_sign_probability
from src.n0v_independent_reference import best_pair,guard
from n0w_residual_ceiling import audit,scene_for,one_step_value,FAMILIES,TARGETS,CONTROLS

class Tests(unittest.TestCase):
 def test_max_two_read_zero(self):
  for seed in (1,17,97):
   s=scene_for(seed,'n8_max2');r=audit(s)
   self.assertEqual(r['two_gain'],0.)
 def test_guard_controls(self):
  for f in ('n7_nonintervention','n8_neutral_guard'):
   for seed in (1,17,97):
    r=audit(scene_for(seed,f));self.assertEqual(r['eligible'],0);self.assertEqual(r['two_gain'],0.)
 def test_perfect_zero(self):
  for seed in (1,17,97):
   s=scene_for(seed,'n8_perfect');r=audit(s)
   self.assertEqual(r['two_gain'],0.)
 def test_budget_and_posterior_single_read(self):
  s=scene_for(331,'n8_informative');p=best_pair(s);self.assertIsNotNone(p)
  for sa in (-1,1):
   for sb in (-1,1):
    st=PublicState().append(s,p.a,sa).append(s,p.b,sb)
    stop,_=expected_terminal(s,st)
    one,_=one_step_value(s,st)
    self.assertGreaterEqual(one+1e-10,stop)
    v=ExactVOI(s).solve(st).value
    self.assertGreaterEqual(v+1e-10,one)
 def test_predictive_sign_independent_latent_enumeration(self):
  s=scene_for(721,'n8_informative');p=best_pair(s)
  st=PublicState().append(s,p.a,1).append(s,p.b,-1)
  # Derive posterior predictive mass explicitly from 4 latent states.
  for i,src in enumerate(s.sources):
   if i in (p.a,p.b):continue
   weights={}
   for a in (-1,1):
    for b in (-1,1):
     w=.25
     for idx,sign in st.observations:
      obs=s.sources[idx];lat=a if obs.role=='A' else b
      w*=obs.reliability if sign==lat else 1-obs.reliability
     weights[a,b]=w
   denom=sum(weights.values());num=0.
   for (a,b),w in weights.items():
    latent=a if src.role=='A' else b
    num+=w*(src.reliability if latent==1 else 1-src.reliability)
   self.assertAlmostEqual(predictive_sign_probability(s,st,i),num/denom,places=12)
 def test_stratified_scene_contract(self):
  for f in FAMILIES:
   for j in range(3):
    s=scene_for(100+j,f)
    self.assertLessEqual(len(s.sources),16)
    self.assertGreaterEqual(len(s.sources),1)
    self.assertEqual(all(x.role in ('A','B','N') for x in s.sources),True)
    if f in ('n7_nonintervention','n8_neutral_guard'): self.assertFalse(guard(s))
 def test_residual_bounds(self):
  for f in ('n8_informative','n8_cheap_repeat','n12_informative','n10_expensive'):
   for seed in (29,317):
    r=audit(scene_for(seed,f));self.assertGreaterEqual(r['two_gain']+1e-11,r['one_gain']);self.assertGreaterEqual(r['one_gain'],-1e-11)

if __name__=='__main__':unittest.main()
