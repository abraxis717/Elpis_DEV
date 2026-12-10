"""New R20N0N methodological, safety and paired-evaluation regression tests."""
import unittest,random,math,torch,inspect
from src.n0n_iid_alias_replication import (
    same_distribution_scene,alias_proof,fresh_worlds_n,paired_eval,summary,n6_replication,
    gates,REPLICATES,EPISODES_PER_REPLICATE,IID_FAMILIES,REFERENCE_FAMILIES,
    NEGATIVE_FAMILIES,FAMILIES_N,ARMS_N)
from src.n0j_cardinality_transfer import scene_for as j_scene_for
from src.n0k_informative_address import scene_for as k_scene_for
from src.rollout_audit import sample_world
from src.matched_action_gain import GainNet
from src.n0a_runner import weight_digest
from src.n0n_runner import EVAL_SEEDS,COUNT

class AliasIdentity(unittest.TestCase):
    def test_scene_exact_seed(self):
        for seed in (0,1,2,11,23,37,99999999):
            self.assertEqual(j_scene_for(seed,'n6_no_neutral_control'),k_scene_for(seed,'n6_informative'))
    def test_source_alias_coverage(self):self.assertEqual(alias_proof(17)['source_scenes_equal'],17)
    def test_alias_invalid_count(self):
        for count in (0,10001,-2):
            with self.assertRaises(ValueError):alias_proof(count)
    def test_exact_role_count(self):
        s=same_distribution_scene(88)
        self.assertEqual((len(s.sources),sum(x.role=='A' for x in s.sources),sum(x.role=='B' for x in s.sources)),(6,3,3))
    def test_no_neutral_and_frozen_cost(self):
        for x in same_distribution_scene(88).sources:
            self.assertIn(x.role,('A','B'));self.assertEqual(x.cost,.045)
    def test_identical_hidden_world_same_seed(self):
        a=j_scene_for(44,'n6_no_neutral_control');b=k_scene_for(44,'n6_informative')
        self.assertEqual(sample_world(a,random.Random(45)),sample_world(b,random.Random(45)))
    def test_same_probability_contract(self):
        for n in (1,2,31):
            s=same_distribution_scene(n)
            self.assertTrue(all(.55<=x.reliability<=.99 for x in s.sources))

class FreshSampling(unittest.TestCase):
    def test_count(self):self.assertEqual(len(list(fresh_worlds_n(51,count=2))),2*len(FAMILIES_N))
    def test_unique_families(self):self.assertEqual(len(FAMILIES_N),len(set(FAMILIES_N)))
    def test_eight_replicates(self):self.assertEqual(len(IID_FAMILIES),8)
    def test_replicate_identical_distribution(self):
        scenes=[(f,s) for f,_,s,_ in fresh_worlds_n(55,count=2,families=IID_FAMILIES)]
        self.assertTrue(all(len(s.sources)==6 and set(x.role for x in s.sources)=={'A','B'} for f,s in scenes))
    def test_replicate_independent_realizations(self):
        scenes=[s for _,ep,s,_ in fresh_worlds_n(55,count=2,families=IID_FAMILIES) if ep==0]
        self.assertEqual(len({tuple(s.sources) for s in scenes}),8)
    def test_replicate_reproducible(self):
        self.assertEqual(list(fresh_worlds_n(55,count=2,families=IID_FAMILIES[:2])),list(fresh_worlds_n(55,count=2,families=IID_FAMILIES[:2])))
    def test_bad_families(self):
        with self.assertRaises(ValueError):list(fresh_worlds_n(55,count=2,families=('bad_family',)))
    def test_duplicate_families(self):
        with self.assertRaises(ValueError):list(fresh_worlds_n(55,count=2,families=IID_FAMILIES[:1]*2))
    def test_limit(self):
        for n in (0,1,129,1299):
            with self.assertRaises(ValueError):list(fresh_worlds_n(55,count=n))
    def test_negative_seed(self):
        with self.assertRaises(ValueError):list(fresh_worlds_n(-3,count=2))
    def test_reference_family_cardinality(self):
        for f,_,s,_ in fresh_worlds_n(55,count=2,families=REFERENCE_FAMILIES):
            self.assertEqual(len(s.sources),int(f.split('_')[0][1:]))
    def test_negative_family_contract(self):
        for f,_,s,_ in fresh_worlds_n(55,count=2,families=NEGATIVE_FAMILIES):
            self.assertEqual(len(s.sources),4)

class PairedEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(393929);cls.model=GainNet().eval()
    def test_architecture(self):self.assertEqual(self.model.count(),2705)
    def test_arms(self):self.assertEqual(len(ARMS_N),4)
    def test_counts_and_determinism(self):
        a=paired_eval(self.model,44,count=2,families=IID_FAMILIES[:1])
        self.assertEqual(len(a),2)
        self.assertEqual(a,paired_eval(self.model,44,count=2,families=IID_FAMILIES[:1]))
    def test_bounds_and_finite_reward(self):
        for row in paired_eval(self.model,44,count=2,families=('iid_n6_rep_00','n16_informative')):
            self.assertTrue(all(math.isfinite(row[a]) for a in ARMS_N))
            self.assertTrue(all(0<=row[a+'_reads']<=4 for a in ARMS_N[:-1]))
    def test_no_neutral_reads(self):
        for row in paired_eval(self.model,44,count=2,families=('iid_n6_rep_00','n16_informative')):
            for a in ARMS_N[:-1]:self.assertEqual(row[a+'_neutral_reads'],0)
    def test_paired_delta_identity(self):
        for row in paired_eval(self.model,44,count=2,families=IID_FAMILIES[:1]):
            self.assertAlmostEqual(row['delta_option'],row['pair_start_completion']-row['learned_guard'])
    def test_summary(self):
        agg=summary(paired_eval(self.model,44,count=2,families=IID_FAMILIES[:1]))
        self.assertEqual(agg[IID_FAMILIES[0]]['n'],2)
        self.assertIn('option_pair_gap',agg[IID_FAMILIES[0]])
    def test_summary_empty(self):
        with self.assertRaises(ValueError):summary([])
    def test_immutable(self):
        before=weight_digest(self.model)
        paired_eval(self.model,44,count=2,families=('iid_n6_rep_00',))
        self.assertEqual(before,weight_digest(self.model))
    def test_new_evaluation_seeds_disjoint(self):
        self.assertEqual(len(set(EVAL_SEEDS.values())),3)
        self.assertFalse(set(EVAL_SEEDS.values())&{7159111,7259123,7359137,6159111,6259123,6359137})
    def test_declared_replicate_budget(self):
        self.assertEqual((REPLICATES,COUNT,EPISODES_PER_REPLICATE),(8,96,96))
    def test_gates_explicit(self):
        fake={f:dict(n=288,delta_option=.04,option_pair_gap=-.02,pair_start_completion=.4) for f in FAMILIES_N}
        fake['n16_informative']['delta_option']=.11
        repl=dict(mean_option_gain=.04,fixed_models_conditional_95ci=(.02,.06),seed_summaries={11:{'gain':.04},23:{'gain':.04},37:{'gain':.04}})
        self.assertTrue(all(gates(fake,repl,True,True).values()))
        self.assertFalse(gates(fake,repl,True,False)['identical_public_generators_on_same_seed'])
    def test_no_oracle_in_policy_source(self):
        from src import n0n_iid_alias_replication
        source=inspect.getsource(n0n_iid_alias_replication)
        self.assertNotIn('ExactVOI(',source)
        self.assertNotIn('true_a',source)
        self.assertNotIn('true_b',source)

if __name__=='__main__':unittest.main()
