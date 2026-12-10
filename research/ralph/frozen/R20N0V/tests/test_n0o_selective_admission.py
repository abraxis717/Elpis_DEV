"""R20N0O first-principles public gating, bounded rollout, and scientific contract."""
import unittest,inspect,torch,math,random
from src.n0o_selective_admission import (
  scene_for,eligible,SceneConditionalOption,policies,paired_eval,summary,gates,
  fresh_worlds,FAMILIES_O,TARGETS,ARMS,COUNT_THRESHOLD)
from src.matched_action_gain import GainNet
from src.n0k_informative_address import scene_for as scene_k
from src.voi_reference import PublicScene,PublicSource
from src.trace_bridge import EvidenceTrace
from src.n0a_runner import weight_digest
from src.n0o_runner import EVAL_SEEDS,COUNT

class PublicGate(unittest.TestCase):
    def test_info_threshold(self):self.assertEqual(COUNT_THRESHOLD,8)
    def test_odd_count(self):
        for n in (7,9):
            s=scene_for(113,'n%d_informative'%n)
            self.assertEqual(len(s.sources),n)
            self.assertEqual(sum(x.role=='A' for x in s.sources),n//2)
            self.assertEqual(sum(x.role=='B' for x in s.sources),n-n//2)
    def test_new_reliability_contract(self):
        for f in ('n7_informative','n9_informative','n10_informative'):
            self.assertTrue(all(.55<=s.reliability<=.99 for s in scene_for(111,f).sources))
    def test_high_cost(self):
        self.assertTrue(all(s.cost==.16 for s in scene_for(111,'n10_expensive').sources))
    def test_original_n6_alias(self):
        for seed in (0,1,7,37,999):
            self.assertEqual(scene_for(seed,'n6_iid_alias'),scene_k(seed,'n6_informative'))
    def test_n6_unconditional_rejection(self):
        self.assertFalse(eligible(scene_for(113,'n6_iid_alias'),'info'))
    def test_n7_boundary_rejection(self):
        self.assertFalse(eligible(scene_for(113,'n7_informative'),'info'))
    def test_total_vs_informative_divergence(self):
        s=PublicScene(tuple([PublicSource('A',.99,.015),PublicSource('B',.99,.015)]
                            +[PublicSource('N',.5,.015) for _ in range(10)]),max_reads=4)
        self.assertTrue(eligible(s,'total'))
        self.assertFalse(eligible(s,'info'))
    def test_viability_critical(self):
        s=PublicScene(tuple(PublicSource('A' if i%2 else 'B',.51,.16) for i in range(16)),max_reads=4)
        self.assertFalse(eligible(s,'total'))
        self.assertFalse(eligible(s,'info'))
    def test_never_force_one_read_budget(self):
        s=PublicScene(tuple(PublicSource('A' if i%2 else 'B',.99,.015) for i in range(8)),max_reads=1)
        self.assertFalse(eligible(s,'info'))
    def test_source_permutation_equivalence_of_eligibility(self):
        s=scene_for(91,'n12_informative')
        p=PublicScene(tuple(reversed(s.sources)),max_reads=s.max_reads)
        self.assertEqual(eligible(s,'info'),eligible(p,'info'))
    def test_invalid_mode(self):
        with self.assertRaises(ValueError):eligible(scene_for(1,'n8_informative'),'oracle')
        with self.assertRaises(ValueError):SceneConditionalOption(None,None,'oracle')
    def test_bad_seed_family(self):
        for bad in ('fake','n99_informative'):
            with self.assertRaises(ValueError):scene_for(1,bad)
        with self.assertRaises(ValueError):scene_for(-1,'n8_informative')
    def test_all_panels_have_four_or_fewer_reads(self):
        for f in FAMILIES_O:
            s=scene_for(91,f)
            self.assertTrue(4<=len(s.sources)<=16)
            self.assertEqual(s.max_reads,4)

class ControlledRollouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(9911);cls.model=GainNet().eval()
    def test_shared_parameter_count(self):self.assertEqual(self.model.count(),2705)
    def test_frozen_model_not_mutated(self):
        old=weight_digest(self.model)
        paired_eval(self.model,191,count=2,families=('n6_iid_alias','n8_informative'))
        self.assertEqual(old,weight_digest(self.model))
    def test_arms_present(self):self.assertEqual(set(policies(self.model))|{'pair'},set(ARMS))
    def test_unqualified_n6_never_intervenes(self):
        x=paired_eval(self.model,191,count=3,families=('n6_iid_alias',))
        self.assertTrue(all(r['info_gate']==r['learned_guard'] and r['info_terminal']==r['learned_guard'] for r in x))
    def test_neutral_source_invariant(self):
        x=paired_eval(self.model,191,count=2,families=('n16_neutral_twelve',))
        self.assertEqual(len(x),2)
        self.assertTrue(all(0<=r[a+'_reads']<=4 for r in x for a in ARMS if a!='pair'))
    def test_weak_redundant_guards(self):
        for r in paired_eval(self.model,191,count=2,families=('weak_negative','redundant_negative')):
            self.assertEqual(r['info_gate'],r['learned_guard'])
    def test_deterministic_pilot(self):
        a=paired_eval(self.model,29,count=2,families=('n7_informative',))
        self.assertEqual(a,paired_eval(self.model,29,count=2,families=('n7_informative',)))
    def test_paired_deltas(self):
        for r in paired_eval(self.model,29,count=2,families=('n12_informative',)):
            self.assertAlmostEqual(r['delta_info'],r['info_gate']-r['learned_guard'])
    def test_complete_family_generator_count(self):
        self.assertEqual(len(list(fresh_worlds(4,count=2))),2*len(FAMILIES_O))
    def test_missing_duplicate_family(self):
        for fams in (('fake',),('n6_iid_alias','n6_iid_alias'),()):
            with self.assertRaises(ValueError):list(fresh_worlds(3,count=2,families=fams))
    def test_count_boundaries(self):
        for n in (0,1,129):
            with self.assertRaises(ValueError):list(fresh_worlds(3,count=n))
    def test_summary(self):
        s=summary(paired_eval(self.model,191,count=2,families=('n6_iid_alias',)))
        self.assertEqual(s['n6_iid_alias']['gain_info'],0.)
    def test_summary_empty(self):
        with self.assertRaises(ValueError):summary([])

class FrozenScience(unittest.TestCase):
    def test_three_new_seeds(self):
        self.assertEqual(len(set(EVAL_SEEDS.values())),3)
        self.assertFalse(set(EVAL_SEEDS.values())&set((8159241,8259253,8359267,7159111,7259123,7359137)))
    def test_all_frozen_families(self):self.assertEqual(len(FAMILIES_O),15)
    def test_target_panel(self):self.assertEqual(len(TARGETS),6)
    def test_eval_budget(self):self.assertEqual(COUNT,96)
    def test_no_offline_oracle_in_public_policy(self):
        from src import n0o_selective_admission
        s=inspect.getsource(n0o_selective_admission)
        self.assertNotIn('ExactVOI(',s)
        self.assertNotIn('true_a',s)
        self.assertNotIn('true_b',s)
    def test_frozen_promotion_gates(self):
        fake={f:dict(learned_guard=.3,info_gate=.4,gain_info=.04,gap_info_vs_pair=-.04,eligible_info=.6) for f in FAMILIES_O}
        fake['n6_iid_alias']['gain_info']=0
        fake['n7_informative']['gain_info']=0
        fake['n16_neutral_twelve']['gain_info']=0
        fake['n16_informative']['gain_info']=.15
        fake['n16_informative']['gap_info_vs_pair']=-.09
        fake['weak_negative']['info_gate']=.3
        fake['redundant_negative']['info_gate']=.3
        out=gates(fake,{11:.03,23:.04,37:.05},True)
        self.assertTrue(all(out.values()),out)
        self.assertFalse(gates(fake,{11:.03,23:.04,37:.05},False)['historical_n0i_weights_3of3'])
        fake['n6_iid_alias']['gain_info']=-.01
        self.assertFalse(gates(fake,{11:.03,23:.04,37:.05},True)['n6_exact_policy_nonintervention'])
        fake['n6_iid_alias']['gain_info']=0.
        fake['n10_expensive']['gain_info']=-.021
        self.assertFalse(gates(fake,{11:.03,23:.04,37:.05},True)['n10_expensive_regression_ge_minus_0_02'])
    def test_no_excessive_multiple_role_confusion(self):
        x=scene_for(18,'n16_neutral_twelve')
        self.assertEqual(sum(s.role in ('A','B') for s in x.sources),4)

if __name__=='__main__':unittest.main()
