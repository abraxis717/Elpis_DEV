from __future__ import annotations
import math,random,unittest
import torch
from src.matched_action_gain import GainNet, LearnedPolicy
from src.n0g_neutral_dominance import NoNeutralReads
from src.n0j_cardinality_transfer import (FAMILIES_J,TARGETS,scene_for,
    fresh_worlds,paired_eval,aggregate,gates)
from src.n0j_runner import HISTORICAL_N0I,EVAL_SEEDS,SEEDS,reconstruct_historical
from src.rollout_audit import sample_world,choose
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.voi_reference import PublicScene,PublicSource,PublicState

class SceneContractTests(unittest.TestCase):
    def test_family_count(self):self.assertEqual(len(FAMILIES_J),10)
    def test_target_count(self):self.assertEqual(len(TARGETS),9)
    def test_every_family_valid(self):
        for f in FAMILIES_J:
            with self.subTest(f=f):
                s=scene_for(114,f)
                self.assertLessEqual(len(s.sources),16)
                self.assertGreaterEqual(sum(x.role=='A' for x in s.sources),2)
                self.assertGreaterEqual(sum(x.role=='B' for x in s.sources),2)
                self.assertTrue(all(x.cost>=0 for x in s.sources))
    def test_neutral_n16(self):
        s=scene_for(55,'n16_neutral_twelve')
        self.assertEqual(len(s.sources),16)
        self.assertEqual(sum(x.role=='N' for x in s.sources),12)
    def test_neutral_n12(self):
        s=scene_for(44,'n12_neutral_eight')
        self.assertEqual((len(s.sources),sum(x.role=='N' for x in s.sources)),(12,8))
    def test_single_neutral_n8(self):
        s=scene_for(44,'n8_one_neutral')
        self.assertEqual((len(s.sources),sum(x.role=='N' for x in s.sources)),(8,1))
    def test_neutral_front(self):
        s=scene_for(45,'n6_neutral_front')
        self.assertEqual([x.role for x in s.sources[:2]],['N','N'])
    def test_neutral_back(self):
        s=scene_for(45,'n6_neutral_back')
        self.assertEqual([x.role for x in s.sources[-2:]],['N','N'])
    def test_no_neutral_control(self):
        s=scene_for(45,'n6_no_neutral_control')
        self.assertTrue(all(x.role in ('A','B') for x in s.sources))
    def test_cost_low_high(self):
        costs=[{s.cost for s in scene_for(18,f).sources if s.role=='N'} for f in (
            'n8_neutral_four_lowcost','n8_neutral_four_highcost','n6_neutral_microcost')]
        self.assertEqual(costs,[{.015},{.16},{.001}])
    def test_invalid_family_rejected(self):
        with self.assertRaises(ValueError):scene_for(4,'unrecognized')
    def test_reproducible_public_source_contract(self):
        self.assertEqual(scene_for(36,'n8_neutral_four'),scene_for(36,'n8_neutral_four'))
    def test_no_private_world_in_public_scene(self):
        self.assertFalse(hasattr(scene_for(42,'n6_neutral_front'),'signs'))
    def test_paired_permutation_identical_multiset(self):
        a=scene_for(82,'n6_neutral_front')
        b=scene_for(82,'n6_neutral_back')
        self.assertCountEqual(a.sources,b.sources)
    def test_read_budget_four(self):
        self.assertEqual(scene_for(11,'n16_neutral_twelve').max_reads,4)
    def test_fresh_generator_bounded(self):
        xs=list(fresh_worlds(804,count=2,families=('n16_neutral_twelve',)))
        self.assertEqual(len(xs),2)
        for _,_,s,w in xs:w.validate(s)
    def test_duplicate_families_rejected(self):
        with self.assertRaises(ValueError):list(fresh_worlds(4,count=2,families=('n6_neutral_back','n6_neutral_back')))
    def test_wrong_family_rejected(self):
        with self.assertRaises(ValueError):list(fresh_worlds(4,count=2,families=('invalid',)))
    def test_invalid_count_rejected(self):
        with self.assertRaises(ValueError):list(fresh_worlds(4,count=129))
    def test_seeds_disjoint_from_n0i(self):
        self.assertEqual(set(EVAL_SEEDS.values()) & {3158111,3258123,3358137},set())
    def test_hash_admission_lengths(self):
        self.assertEqual(SEEDS,(11,23,37))
        self.assertEqual(set(HISTORICAL_N0I),set(SEEDS))
        for v in HISTORICAL_N0I.values():
            self.assertEqual(set(v),{'n_blind','n_rank_aux'})
            self.assertTrue(all(len(d)==64 for d in v.values()))

class PolicyContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(131)
        cls.net=GainNet().eval()
        cls.models={'donor':cls.net,'n_blind':cls.net,'n_rank_aux':cls.net}
    def test_2705_parameters(self):self.assertEqual(self.net.count(),2705)
    def test_new_n16_inference_no_exception(self):
        s=scene_for(54,'n16_neutral_twelve')
        scores=LearnedPolicy(self.net).score(s,EvidenceTrace())
        self.assertEqual(len(scores.read_values),16)
    def test_n_guard_removes_only_n(self):
        s=scene_for(26,'n8_neutral_four')
        raw=LearnedPolicy(self.net).score(s,EvidenceTrace())
        guard=NoNeutralReads(LearnedPolicy(self.net)).score(s,EvidenceTrace())
        allowed={i for i,_ in guard.read_values}
        self.assertTrue(all(s.sources[i].role!='N' for i in allowed))
        self.assertEqual(tuple((i,v) for i,v in raw.read_values if s.sources[i].role!='N'),guard.read_values)
        self.assertEqual(raw.exit_value,guard.exit_value)
    def test_source_order_score_equivariance_at_root(self):
        s=scene_for(44,'n6_neutral_front')
        permutation=(5,2,0,3,1,4)
        moved=PublicScene(tuple(s.sources[j] for j in permutation),max_reads=4)
        pol=LearnedPolicy(self.net)
        old=dict(pol.score(s,EvidenceTrace()).read_values)
        new=dict(pol.score(moved,EvidenceTrace()).read_values)
        for new_i,old_i in enumerate(permutation):
            self.assertAlmostEqual(old[old_i],new[new_i],places=6)
    def test_source_order_score_equivariance_with_evidence(self):
        s=scene_for(44,'n6_neutral_front')
        perm=(5,2,0,3,1,4)
        moved=PublicScene(tuple(s.sources[j] for j in perm),max_reads=4)
        trace=EvidenceTrace().append(s,2,+1).append(s,3,-1)
        inv={old_i:new_i for new_i,old_i in enumerate(perm)}
        trace2=EvidenceTrace().append(moved,inv[2],+1).append(moved,inv[3],-1)
        pol=LearnedPolicy(self.net)
        orig=dict(pol.score(s,trace).read_values)
        transformed=dict(pol.score(moved,trace2).read_values)
        for old_i,score in orig.items():
            self.assertAlmostEqual(score,transformed[inv[old_i]],places=6)
    def test_finite_horizon(self):
        s=scene_for(11,'n16_neutral_twelve')
        w=sample_world(s,random.Random(442))
        for policy in (LearnedPolicy(self.net),NoNeutralReads(LearnedPolicy(self.net))):
            reward,actions=execute_ordered(s,w,EvidenceTrace(),policy,selection_mode='joint_mask')
            self.assertTrue(math.isfinite(reward))
            self.assertLessEqual(len(actions),5)
            self.assertTrue(actions[-1].startswith('EXIT('))
    def test_guard_cannot_read_neutral(self):
        s=scene_for(11,'n16_neutral_twelve')
        w=sample_world(s,random.Random(442))
        _,actions=execute_ordered(s,w,EvidenceTrace(),NoNeutralReads(LearnedPolicy(self.net)),selection_mode='joint_mask')
        for act in actions:
            if act.startswith('READ('):self.assertNotEqual(s.sources[int(act[5:-1])].role,'N')
    def test_invalid_models_rejected(self):
        with self.assertRaises(ValueError):paired_eval({'donor':self.net},991,count=2,families=('n6_neutral_front',))
    def test_paired_rows(self):
        rows=paired_eval(self.models,811,count=2,families=('n8_neutral_four','n6_no_neutral_control'))
        self.assertEqual(len(rows),4)
        self.assertEqual(set(r['family'] for r in rows),{'n8_neutral_four','n6_no_neutral_control'})
        self.assertTrue(all(r['rank_guard_neutral_reads']==0 for r in rows))
    def test_no_neutral_exact_parity(self):
        rows=paired_eval(self.models,811,count=2,families=('n6_no_neutral_control',))
        self.assertTrue(all(r['rank_guard']==r['n_rank_aux'] and r['blind_guard']==r['n_blind'] for r in rows))
    def test_aggregate_and_gates(self):
        rows=paired_eval(self.models,812,count=2,families=FAMILIES_J)
        s=aggregate(rows)
        self.assertEqual(len(s),10)
        self.assertIn('guard_gain_vs_learned',s['n16_neutral_twelve'])
        verdict=gates(s,{11:0.,23:0.,37:0.},True)
        self.assertEqual(len(verdict),9)
        self.assertTrue(verdict['guard_zero_neutral_reads_all_families'])
    def test_no_weight_mutation(self):
        from src.n0a_runner import weight_digest
        initial=weight_digest(self.net)
        paired_eval(self.models,811,count=2,families=('n16_neutral_twelve',))
        self.assertEqual(weight_digest(self.net),initial)
    def test_no_oracle_required_by_scorer(self):
        import inspect
        import src.n0j_cardinality_transfer as mod
        self.assertNotIn('ExactVOI',inspect.getsource(mod))
        self.assertNotIn('root_attribution',inspect.getsource(mod))
    def test_no_new_training_parameters(self):
        import inspect
        import src.n0j_cardinality_transfer as mod
        self.assertNotIn('optim.',inspect.getsource(mod))
