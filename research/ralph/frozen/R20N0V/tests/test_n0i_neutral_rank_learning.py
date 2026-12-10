"""R20N0I treatment isolation and exact model/source integrity controls."""
import random
import unittest
from unittest.mock import patch
import torch
from src.matched_action_gain import GainNet,features
from src.n0i_neutral_rank_learning import (ARMS,MARGIN,AUX_WEIGHT,
    AuxiliaryGroup,synthetic_neutral_extension,aux_group,construct_aux_bank,
    rank_violation,audit_rank,fit_rank_aux)
from src.n0i_runner import make_scene,fresh_worlds,aggregate,gates,ALL_FAMILIES,NEW_FAMILIES
from src.n0e_frozen_target_learning import construct_bank
from src.n0a_runner import weight_digest
from src.voi_reference import PublicScene,PublicSource,PublicState,ExactVOI
from src.trace_bridge import EvidenceTrace


class TestNeutralRankAux(unittest.TestCase):
    def setUp(self):
        self.source=make_scene(42,'strong')
        torch.set_num_threads(1)
    def test_frozen_feature_count(self):
        self.assertEqual(GainNet().count(),2705)
    def test_two_arms_named(self):
        self.assertEqual(ARMS,('n_blind','n_rank_aux'))
    def test_extension_sources_count(self):
        s=synthetic_neutral_extension(self.source)
        self.assertEqual(len(s.sources),6)
        self.assertEqual(tuple(s.sources[:4]),self.source.sources)
        self.assertEqual([v.role for v in s.sources[4:]],['N','N'])
    def test_extension_source_cost_diversity(self):
        s=synthetic_neutral_extension(self.source)
        self.assertEqual([v.cost for v in s.sources[4:]],[.045,.16])
    def test_extension_bad_source_refused(self):
        from src.voi_reference import PublicSource
        bad=PublicScene((PublicSource('A',.9,.045),PublicSource('B',.9,.045),PublicSource('N',.5,.045)),4)
        with self.assertRaises(ValueError):synthetic_neutral_extension(bad)
    def test_extension_preserves_public_state(self):
        original=EvidenceTrace().append(self.source,0,+1)
        extended=synthetic_neutral_extension(self.source)
        self.assertEqual(original.bayesian_state(self.source),original.bayesian_state(extended))
    def test_candidate_rows_public_only(self):
        extended=synthetic_neutral_extension(self.source)
        g=aux_group(extended,EvidenceTrace())
        self.assertIsNotNone(g)
        self.assertEqual(g.neutral_x.shape,(2,22))
        self.assertTrue(bool((g.neutral_x[:,14]==1).all()))
        self.assertTrue(bool((g.informative_x[:,14]==0).all()))
    def test_neutral_candidate_may_be_unsupported_at_terminal(self):
        extended=synthetic_neutral_extension(self.source)
        tr=EvidenceTrace()
        for i in range(4):tr=tr.append(extended,i,1)
        self.assertIsNone(aux_group(extended,tr))
    def test_aux_group_rejects_nonfinite(self):
        with self.assertRaises(ValueError):AuxiliaryGroup(torch.full((1,22),float('nan')),torch.ones((1,22)))
    def test_rank_loss_positive_before_training(self):
        net=GainNet()
        ext=synthetic_neutral_extension(self.source)
        g=aux_group(ext,EvidenceTrace())
        self.assertGreaterEqual(float(rank_violation(net,g).detach()),0)
    def test_rank_loss_responds_to_neutral_bias(self):
        class Head(torch.nn.Module):
            def forward(self,x):return x[:,14]*2.0
        ext=synthetic_neutral_extension(self.source)
        g=aux_group(ext,EvidenceTrace())
        self.assertGreater(float(rank_violation(Head(),g)),1.0)
    def test_auxiliary_does_not_use_exact_oracle(self):
        ext=synthetic_neutral_extension(self.source)
        with patch.object(ExactVOI,'solve',side_effect=AssertionError('offline oracle forbidden')):
            g=aux_group(ext,EvidenceTrace())
            rank_violation(GainNet(),g)
    def test_training_state_groups_same_hash_and_labels(self):
        # Self-contained tiny smoke; no historical or prospective seed consumed.
        seed=101
        donor=GainNet();original=weight_digest(donor)
        bank=construct_bank(seed,donor,scenes=2,trajectories=1)
        aux,meta=construct_aux_bank(seed,bank,scenes=2,trajectories=1)
        self.assertEqual(len(bank.pairs),len(aux))
        self.assertGreater(meta['neutral_rows'],0)
        model,detail=fit_rank_aux(seed,donor,bank,aux,updates=3,groups_per_batch=2)
        self.assertEqual(weight_digest(donor),original)
        self.assertEqual(model['n_blind'].count(),model['n_rank_aux'].count())
        self.assertEqual(detail['start_hash'],original)
        self.assertNotEqual(detail['final_hashes']['n_blind'],detail['final_hashes']['n_rank_aux'])
    def test_lowcost_family_neutral_not_free(self):
        s=make_scene(12,'held_n6_neutral_lowcost')
        self.assertEqual({x.cost for x in s.sources if x.role=='N'},{.015})
    def test_highcost_family_neutral_still_independent(self):
        s=make_scene(12,'held_n6_neutral_highcost')
        self.assertEqual({x.cost for x in s.sources if x.role=='N'},{.16})
    def test_no_change_to_held_original_generator(self):
        from src.matched_action_gain import generate_scene
        self.assertEqual(make_scene(12,'held_n6'),generate_scene(12,'held_n6'))
    def test_fresh_bank_disjoint_n0h_n0g(self):
        from src.n0i_runner import EVAL_SEEDS
        from src.n0g_runner import EVAL_SEEDS as G
        from src.n0h_runner import EVAL_SEEDS as H
        self.assertFalse(set(EVAL_SEEDS.values()) & set(G.values()) & set(H.values()))
        self.assertTrue(set(EVAL_SEEDS.values()).isdisjoint(set(G.values())|set(H.values())))
    def test_fresh_scene_generator_works(self):
        obs=list(fresh_worlds(123,count=2,families=('held_n6_neutral_lowcost',)))
        self.assertEqual(len(obs),2)
        self.assertTrue(all(len(x[2].sources)==6 for x in obs))
    def test_refuse_duplicate_families(self):
        with self.assertRaises(ValueError):list(fresh_worlds(1,count=2,families=('strong','strong')))
    def test_refuse_oversized_bank(self):
        with self.assertRaises(ValueError):list(fresh_worlds(1,count=129,families=('strong',)))
    def test_unknown_family_refused(self):
        with self.assertRaises(ValueError):make_scene(1,'surprise')
    def test_no_guard_promotion_without_gain(self):
        sample={fam:{'rank_gain_vs_blind':0,'n_blind_neutral_reads':2,
            'n_rank_aux_neutral_reads':2,'n_rank_aux':.3,'rank_pair_gap':0} for fam in ALL_FAMILIES}
        gs=gates(sample,{11:0,23:0,37:0},True)
        self.assertFalse(gs['mean_target_gain_ge_0_04'])
        self.assertFalse(gs['rank_neutral_reads_reduction_ge_0_50'])
    def test_blackwell_global_pruning_has_counterexample(self):
        # Protection against a tempting but invalid source-selection rule:
        # higher reliability does not imply higher Q* for the FIRST read when
        # an adaptive controller can preserve the stronger channel for later.
        s=PublicScene((
            PublicSource('A',0.6293808650905071,.025),
            PublicSource('B',0.7514394547314377,.025),
            PublicSource('B',0.8475118082617483,.025),
            PublicSource('A',0.823171491983715,.025),
            PublicSource('B',0.7656297764650611,.025),
            PublicSource('A',0.6661663794541672,.025)),max_reads=4)
        q=dict(ExactVOI(s,max_nodes=32000).solve().read_q)
        self.assertLess(s.sources[0].reliability,s.sources[5].reliability)
        self.assertGreater(q[0],q[5]+0.0007)

if __name__=='__main__':unittest.main()
