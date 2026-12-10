"""R20N0P: source-level, paired-action, replication/statistics and gate tests."""
import inspect, math, random, statistics, unittest, torch
from src.n0p_iid_option_replication import (
 MODEL_SEEDS,REPLICATES,EPISODES_PER_REPLICATE,CONTROL_EPISODES,EVAL_SEEDS,
 REPLICATED_FAMILIES,TARGETS,CONTROLS,FAMILIES_P,ARMS,T95_DF2,
 fresh_seed,evaluate_panel,aggregate,replication_statistics,frozen_gates)
from src.n0o_selective_admission import paired_eval,policies,fresh_worlds,eligible
from src.matched_action_gain import GainNet
from src.n0a_runner import weight_digest
from src.n0p_runner import study,report
from src.n0j_runner import HISTORICAL_N0I

class ReplicationProtocol(unittest.TestCase):
 def test_historical_models(self):self.assertEqual(MODEL_SEEDS,(11,23,37))
 def test_replicates(self):self.assertEqual(REPLICATES,8)
 def test_target_episode_budget(self):self.assertEqual(EPISODES_PER_REPLICATE,64)
 def test_control_budget(self):self.assertEqual(CONTROL_EPISODES,96)
 def test_target_families(self):self.assertEqual(TARGETS,('n8_informative','n9_informative','n10_informative','n12_informative','n16_informative'))
 def test_iid_alias(self):self.assertIn('n6_iid_alias',REPLICATED_FAMILIES)
 def test_n7_negative(self):self.assertIn('n7_informative',CONTROLS)
 def test_expensive_negative(self):self.assertIn('n10_expensive',CONTROLS)
 def test_neutral_negative(self):self.assertIn('n16_neutral_twelve',CONTROLS)
 def test_weak_redundant(self):self.assertTrue({'weak_negative','redundant_negative'}<=set(CONTROLS))
 def test_disjoint_replicate_seeds(self):
  vals=[fresh_seed(s,r) for s in MODEL_SEEDS for r in range(REPLICATES)]
  self.assertEqual(len(vals),len(set(vals)))
  self.assertTrue(set(vals).isdisjoint({9259731,9359743,9459757,8159241,8259253,8359267}))
 def test_control_seeds_distinct(self):
  a=[fresh_seed(s,None) for s in MODEL_SEEDS]
  b=[fresh_seed(s,r) for s in MODEL_SEEDS for r in range(REPLICATES)]
  self.assertEqual(len(set(a+b)),len(a+b))
 def test_invalid_trained_seed(self):
  with self.assertRaises(ValueError):fresh_seed(97,0)
 def test_invalid_rep_index(self):
  for r in (-1,8,100,1.5):
   with self.subTest(r=r),self.assertRaises(ValueError):fresh_seed(11,r)
 def test_paired_eval_seeds_generate_distinct_public_worlds(self):
  def pub(r):return tuple((s.role,s.reliability,s.cost) for s in r[2].sources)
  a=pub(next(fresh_worlds(fresh_seed(11,0),count=2,families=('n8_informative',))))
  b=pub(next(fresh_worlds(fresh_seed(11,1),count=2,families=('n8_informative',))))
  self.assertNotEqual(a,b)
 def test_no_oracle_used_in_policy(self):
  from src import n0p_iid_option_replication
  s=inspect.getsource(n0p_iid_option_replication)
  self.assertNotIn('ExactVOI(',s)
  self.assertNotIn('true_a',s)
  self.assertNotIn('true_b',s)
 def test_no_policy_rewrite(self):
  self.assertEqual(set(policies(GainNet())),{'learned_guard','always_option','info_gate','total_gate','info_terminal'})
 def test_three_historical_hash_pins(self):self.assertEqual(set(HISTORICAL_N0I),set(MODEL_SEEDS))
 def test_no_prospective_method_called_from_tests(self):
  self.assertTrue(callable(study) and callable(report))

class PairedEvaluation(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.manual_seed(881199)
  cls.net=GainNet().eval()
 def test_positive_model_dimension(self):self.assertEqual(self.net.count(),2705)
 def test_pilot_determinism(self):
  a=evaluate_panel(self.net,11,0,'n8_informative',count=2)
  b=evaluate_panel(self.net,11,0,'n8_informative',count=2)
  self.assertEqual(a,b)
 def test_identical_parent_eval(self):
  seed=fresh_seed(11,0)
  local=evaluate_panel(self.net,11,0,'n8_informative',count=2)
  original=paired_eval(self.net,seed,count=2,families=('n8_informative',))
  for a,b in zip(local,original):
   for name in ARMS:
    self.assertAlmostEqual(a[name],b[name])
   self.assertAlmostEqual(a['delta_info'],b['delta_info'])
 def test_exact_n6_nonintervention(self):
  x=evaluate_panel(self.net,11,0,'n6_iid_alias',count=2)
  self.assertTrue(all(r['info_gate']==r['learned_guard'] for r in x))
 def test_n7_nonintervention(self):
  x=evaluate_panel(self.net,11,None,'n7_informative',count=2)
  self.assertTrue(all(r['info_gate_root']==r['learned_guard_root'] for r in x))
 def test_neutral_exclusion(self):
  x=evaluate_panel(self.net,11,None,'n16_neutral_twelve',count=2)
  self.assertTrue(all(0<=r[k+'_reads']<=4 for r in x for k in ARMS if k!='pair'))
 def test_weak_negative_equal(self):
  x=evaluate_panel(self.net,11,None,'weak_negative',count=2)
  self.assertTrue(all(r['info_gate']==r['learned_guard'] for r in x))
 def test_control_requires_none_replicate(self):
  with self.assertRaises(ValueError):evaluate_panel(self.net,11,0,'n7_informative',count=2)
 def test_target_requires_integer_replicate(self):
  with self.assertRaises(ValueError):evaluate_panel(self.net,11,None,'n8_informative',count=2)
 def test_bounded_counts(self):
  for count in (0,1,65):
   with self.assertRaises(ValueError):evaluate_panel(self.net,11,0,'n8_informative',count=count)
 def test_bad_family(self):
  with self.assertRaises(ValueError):evaluate_panel(self.net,11,None,'not_a_family',count=2)
 def test_weight_immutability(self):
  before=weight_digest(self.net)
  evaluate_panel(self.net,11,None,'n16_neutral_twelve',count=2)
  self.assertEqual(weight_digest(self.net),before)
 def test_aggregation(self):
  a=aggregate(evaluate_panel(self.net,11,0,'n8_informative',count=2))
  self.assertEqual(a['n8_informative']['n'],2)
  self.assertAlmostEqual(a['n8_informative']['gain_info'],a['n8_informative']['info_gate']-a['n8_informative']['learned_guard'])
 def test_aggregate_empty(self):
  with self.assertRaises(ValueError):aggregate([])

class FrozenStats(unittest.TestCase):
 @staticmethod
 def fixture(seed_gains=None):
  gain={11:.04,23:.02,37:.03} if seed_gains is None else seed_gains
  rows=[]
  for seed in MODEL_SEEDS:
   for rep in range(REPLICATES):
    for f in TARGETS:
     for ep in range(EPISODES_PER_REPLICATE):
      rows.append(dict(trained_seed=seed,replicate=rep,family=f,delta_info=gain[seed]))
  return rows
 @staticmethod
 def good():
  s={f:dict(info_gate=.5,learned_guard=.4,pair=.51,gain_info=.04,gap_info_vs_pair=-.01) for f in FAMILIES_P}
  s['n6_iid_alias']['gain_info']=0
  s['n7_informative']['gain_info']=0
  s['n16_neutral_twelve']['gain_info']=0
  s['n16_informative']['gain_info']=.12
  s['weak_negative']['info_gate']=.3
  s['redundant_negative']['info_gate']=.3
  return s
 def test_complete_replication(self):
  r=replication_statistics(self.fixture())
  self.assertEqual(r['target_episodes'],3*8*5*64)
  self.assertEqual(r['replicate_positive_count'],24)
  self.assertAlmostEqual(r['mean_gain'],.03)
 def test_conditional_interval(self):
  s=replication_statistics(self.fixture())
  self.assertAlmostEqual(s['fixed_models_conditional_95ci'][0],.03)
  self.assertLess(s['seed_level_t95_ci'][0],.03)
 def test_bad_coverage_rejected(self):
  with self.assertRaises(ValueError):replication_statistics(self.fixture()[:-1])
 def test_empty_rejected(self):
  with self.assertRaises(ValueError):replication_statistics([])
 def test_all_gate_positive_fixture(self):
  a=frozen_gates(self.good(),replication_statistics(self.fixture()),True,True)
  self.assertTrue(all(a.values()),a)
 def test_bad_historical_rejected(self):
  a=frozen_gates(self.good(),replication_statistics(self.fixture()),False,True)
  self.assertFalse(a['historical_r20n0i_weights_3of3'])
 def test_bad_seed_gain_rejected(self):
  r=replication_statistics(self.fixture({11:.20,23:-.08,37:.01}))
  a=frozen_gates(self.good(),r,True,True)
  self.assertFalse(a['worst_trained_seed_gain_ge_minus_0_015'])
 def test_bad_pair_gap_rejected(self):
  s=self.good();s['n16_informative']['gap_info_vs_pair']=-.14
  a=frozen_gates(s,replication_statistics(self.fixture()),True,True)
  self.assertFalse(a['n16_informative_pair_gap_ge_minus_0_12'])
 def test_bad_n6_nonintervention_rejected(self):
  s=self.good();s['n6_iid_alias']['gain_info']=-.001
  a=frozen_gates(s,replication_statistics(self.fixture()),True,True)
  self.assertFalse(a['n6_exact_policy_nonintervention'])
 def test_missing_family_rejected(self):
  s=self.good();s.pop('n10_informative')
  with self.assertRaises(ValueError):frozen_gates(s,replication_statistics(self.fixture()),True,True)
 def test_no_zero_neutral_fails(self):
  a=frozen_gates(self.good(),replication_statistics(self.fixture()),True,False)
  self.assertFalse(a['source_neutral_exclusion_all_arms'])

if __name__=='__main__':unittest.main()
