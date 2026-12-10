"""R20N0V mechanics: no historical/prospective evaluation seeds permitted."""
from __future__ import annotations
import hashlib,inspect,math,random,unittest
from pathlib import Path
from src.voi_reference import PublicScene,PublicSource
from src.n0v_independent_reference import (best_pair,pair_return,guard,terminal,
   fixtures,scene_digest,scene_receipt)
from src.n0v_mutation_oracle import (MUTANTS,SOURCES,SRC_ROOT,run_campaign,
   verify_meta_controls,witness_valid,match_pair,match_admission,match_execution,
   load_virtual_module)
from src.n0m_two_read_option import public_pair_indices
from src.n0o_selective_admission import eligible
from src.n0u_policy_reduction_audit import IndependentGatedPublicPair
from src.n0v_mutation_oracle import AbstainOnly
from src import n0v_independent_reference as ref

class IndependentPairReferenceTests(unittest.TestCase):
 def sc(self,roles,p=.95,c=.045,max_reads=4):
  return PublicScene(tuple(PublicSource(r,p,c) for r in roles),max_reads)
 def test_fixture_bounds(self):self.assertEqual(len(fixtures()),397)
 def test_fixture_digest_stable(self):
  f=fixtures()[0]
  self.assertEqual(scene_digest(f),scene_digest(fixtures()[0]));self.assertEqual(len(scene_digest(f)),64)
 def test_fixture_metadata_keeps_relation_identity(self):
  r=scene_receipt(fixtures()[0]);self.assertEqual([s['index'] for s in r['sources']],list(range(8)))
  self.assertEqual(r['sources'][0]['role'],'A')
 def test_exact_public_product_value(self):
  scene=self.sc('AAAABBBB'); self.assertAlmostEqual(pair_return(scene,0,4),.72,places=12)
 def test_pure_unknown_when_weak(self):self.assertIsNone(best_pair(self.sc('AAAABBBB',.56)))
 def test_pure_unknown_when_expensive(self):self.assertIsNone(best_pair(self.sc('AAAABBBB',.95,.6)))
 def test_max_reads_zero(self):self.assertIsNone(best_pair(self.sc('AAAABBBB',max_reads=0)))
 def test_max_reads_one(self):self.assertIsNone(best_pair(self.sc('AAAABBBB',max_reads=1)))
 def test_missing_complement(self):self.assertIsNone(best_pair(self.sc('AAAAAAAA')))
 def test_all_neutral(self):self.assertIsNone(best_pair(self.sc('NNNNNNNN')))
 def test_tie_first_pair(self):
  p=best_pair(self.sc('AAAABBBB'));self.assertEqual((p.a,p.b),(0,4))
 def test_cost_can_override_reliability(self):
  scene=fixtures()[7];p=best_pair(scene)
  self.assertEqual((p.a,p.b),(1,4))
 def test_does_not_count_neutral_as_info(self):self.assertFalse(guard(fixtures()[9]))
 def test_count7_ineligible(self):self.assertFalse(guard(fixtures()[6]))
 def test_count8_profitable(self):self.assertTrue(guard(fixtures()[0]))
 def test_support_negative_when_budget_lt2(self):self.assertFalse(guard(fixtures()[1]))
 def test_reference_terminal_all_four_signs(self):
  scene=self.sc('AAAABBBB')
  for a in (-1,1):
   for b in (-1,1):self.assertEqual(terminal(scene,0,4,a,b),'EXIT(+1)' if a*b==1 else 'EXIT(-1)')
 def test_unknown_terminal_when_weak(self):self.assertEqual(terminal(self.sc('AAAABBBB',.56),0,4,1,1),'EXIT(UNKNOWN)')
 def test_no_shared_planner_or_production_stop(self):
  s=inspect.getsource(ref)
  for prohibited in ('public_pair_indices(', 'expected_terminal(', 'ExactVOI(', 'eligible(', 'sample_world('):self.assertNotIn(prohibited,s)
 def test_all_fixture_pairs_agree_production(self):
  for s in fixtures():self.assertTrue(match_pair(public_pair_indices,s)[0])
 def test_all_fixture_guard_agrees_production(self):
  for s in fixtures():self.assertTrue(match_admission(eligible,s)[0])
 def test_all_fixture_execution_agrees_production(self):
  for s in fixtures():self.assertTrue(match_execution(IndependentGatedPublicPair,s)[0])
 def test_fixture_invalid_role_rejected(self):
  with self.assertRaises(ValueError):PublicSource('C',.9,.045)
 def test_fixture_invalid_read_limit_rejected(self):
  with self.assertRaises(ValueError):PublicScene((PublicSource('A',.9,.1),),5)

class MutationQualificationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.result=run_campaign()
 def test_exact_mutant_count(self):self.assertEqual(len(MUTANTS),16)
 def test_mutant_ids_unique(self):self.assertEqual(len({m.name for m in MUTANTS}),16)
 def test_parent_sources_exist(self):
  for p in SOURCES.values():self.assertTrue((SRC_ROOT/p).is_file())
 def test_all_origins_have_unique_anchors(self):
  for m in MUTANTS:self.assertEqual((SRC_ROOT/SOURCES[m.module]).read_text().count(m.old),1)
 def test_complete_campaign_pass(self):self.assertEqual(self.result['status'],'PASS')
 def test_all_16_killed(self):self.assertEqual(self.result['killed'],16)
 def test_no_inconclusive(self):self.assertEqual(self.result['inconclusive'],0)
 def test_no_survivors(self):self.assertEqual(self.result['survived'],0)
 def test_same_source_path(self):
  for x in self.result['cases']:self.assertEqual(x['baseline_path'],x['mutant_path'])
 def test_witness_has_frozen_relation_and_source(self):
  for case,x in zip(MUTANTS,self.result['cases']):
   self.assertEqual(x['contract'],case.contract)
   self.assertEqual(x['source'],SOURCES[case.module])
   self.assertTrue(witness_valid(case.module,x['witness'],fixtures()))
 def test_baseline_all_green_before_mutation(self):self.assertEqual(self.result['baseline_controls'],'PASS_ALL_16')
 def test_red_baseline_harness_failure(self):
  r=run_campaign(invoker=lambda kind,src,scenes:{'unexpected':'baseline red'})
  self.assertEqual(r['status'],'HARNESS_FAILURE');self.assertEqual(r['cases'][0]['status'],'HARNESS_FAILURE')
 def test_always_green_cannot_kill(self):
  r=run_campaign(invoker=lambda kind,src,scenes:None)
  self.assertEqual(r['status'],'NONQUAL');self.assertEqual(r['killed'],0)
 def test_unprovenanced_mismatch_rejected(self):self.assertFalse(witness_valid('pair',{'index':0,'detail':{'expected':1,'actual':0}},fixtures()))
 def test_corrupted_witness_index_rejected(self):
  x=self.result['cases'][0]['witness'].copy();x['index']=9999
  self.assertFalse(witness_valid('pair',x,fixtures()))
 def test_external_baseline_has_no_persistent_mutation(self):
  for m in MUTANTS:
   d=(SRC_ROOT/SOURCES[m.module]).read_text()
   self.assertNotEqual(hashlib.sha256(d.encode()).hexdigest(),hashlib.sha256(d.replace(m.old,m.new,1).encode()).hexdigest())

if __name__=='__main__':unittest.main()
