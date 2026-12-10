from __future__ import annotations
import inspect,math,random,unittest
import torch
from src.rollout_audit import Scores,choose,sample_world
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.voi_reference import PublicScene,PublicSource,expected_terminal,feasible_after
from src.matched_action_gain import GainNet,LearnedPolicy
from src.n0g_neutral_dominance import NoNeutralReads
from src.n0k_informative_address import (MODES,NEW_FAMILIES,FAMILIES_K,TARGETS,
    RerankInformative,propose_index,scene_for,fresh_worlds,paired_eval,aggregate,gates)
from src.n0k_runner import EVAL_SEEDS,COUNT
from src.n0j_runner import HISTORICAL_N0I
from src.n0a_runner import weight_digest

class FixedScores:
    def score(self,scene,trace):
        state=trace.bayesian_state(scene)
        terminal,choice=expected_terminal(scene,state)
        ids=[i for i in range(len(scene.sources)) if i not in {j for j,_ in state.observations}]
        return Scores(tuple((i,terminal+10-i*.3) for i in ids),terminal,choice)


def test_scene():
    return PublicScene((PublicSource('A',.60,.045),PublicSource('B',.96,.045),
                       PublicSource('A',.89,.045),PublicSource('B',.85,.045),
                       PublicSource('N',.5,.045)),max_reads=4)

class FamilyTests(unittest.TestCase):
    def test_all_family_count(self):self.assertEqual(len(FAMILIES_K),14)
    def test_target_count(self):self.assertEqual(len(TARGETS),13)
    def test_informative_shapes(self):
        for fam,n in zip(NEW_FAMILIES,(6,8,12,16)):
            s=scene_for(55,fam)
            self.assertEqual(len(s.sources),n)
            self.assertEqual({q.role for q in s.sources},{'A','B'})
            self.assertEqual(sum(q.role=='A' for q in s.sources),n//2)
    def test_public_costs_are_positive(self):
        for fam in FAMILIES_K:
            s=scene_for(12,fam)
            self.assertTrue(all(x.cost>0 for x in s.sources))
            self.assertLessEqual(len(s.sources),16)
    def test_scene_repeatable(self):
        for fam in FAMILIES_K:self.assertEqual(scene_for(89,fam),scene_for(89,fam))
    def test_missing_family_rejected(self):
        with self.assertRaises(ValueError):scene_for(3,'invalid')
    def test_fresh_bounds(self):
        for n in (1,129):
            with self.assertRaises(ValueError):list(fresh_worlds(77,count=n))
    def test_duplicate_family_rejected(self):
        with self.assertRaises(ValueError):list(fresh_worlds(2,count=2,families=('n6_informative',)*2))
    def test_world_contract(self):
        for _,_,scene,world in fresh_worlds(13,count=2,families=NEW_FAMILIES):world.validate(scene)
    def test_fresh_seeds(self):
        previous={4158111,4258123,4358137,3158111,3258123,3358137,1749911,1849923,1949937}
        self.assertFalse(previous & set(EVAL_SEEDS.values()))
        self.assertEqual(COUNT,96)
    def test_historical_parents(self):
        self.assertEqual(set(HISTORICAL_N0I),{11,23,37})
        for m in HISTORICAL_N0I.values():self.assertEqual(set(m),{'n_blind','n_rank_aux'})

class AddressTests(unittest.TestCase):
    def setUp(self):
        self.scene=test_scene()
        self.base=NoNeutralReads(FixedScores())
        self.root=EvidenceTrace()
    def test_invalid_modes(self):
        with self.assertRaises(ValueError):RerankInformative(self.base,'bogus')
        with self.assertRaises(ValueError):propose_index(self.scene,self.root,(0,1),'bogus')
    def test_root_prefers_max_p(self):
        self.assertEqual(propose_index(self.scene,self.root,(0,1,2,3),'root_maxp'),1)
        self.assertEqual(propose_index(self.scene,self.root,(0,1,2,3),'all_maxp'),1)
        self.assertEqual(propose_index(self.scene,self.root,(0,1,2,3),'role_completion'),1)
    def test_root_only_no_intervention_later(self):
        t=self.root.append(self.scene,0,+1)
        self.assertIsNone(propose_index(self.scene,t,(1,2,3),'root_maxp'))
    def test_completion_B_after_A(self):
        t=self.root.append(self.scene,0,+1)
        self.assertEqual(propose_index(self.scene,t,(1,2,3),'role_completion'),1)
    def test_completion_A_after_B(self):
        t=self.root.append(self.scene,1,+1)
        self.assertEqual(propose_index(self.scene,t,(0,2,3),'role_completion'),2)
    def test_no_completion_after_AB(self):
        t=self.root.append(self.scene,0,+1).append(self.scene,1,-1)
        self.assertIsNone(propose_index(self.scene,t,(2,3),'role_completion'))
    def test_N_not_selected(self):
        self.assertEqual(propose_index(self.scene,self.root,(0,1,2,3,4),'all_maxp'),1)
    def test_read_gate_preserved_initial_state(self):
        orig=self.base.score(self.scene,self.root)
        action=choose(self.scene,self.root.bayesian_state(self.scene),orig,mode='joint_mask')
        self.assertEqual(action,'READ(0)')
        for mode in MODES:
            remap=RerankInformative(self.base,mode).score(self.scene,self.root)
            selected=choose(self.scene,self.root.bayesian_state(self.scene),remap,mode='joint_mask')
            self.assertEqual(selected,'READ(1)')
            self.assertEqual(remap.exit_value,orig.exit_value)
            self.assertEqual(max(v for _,v in remap.read_values),max(v for _,v in orig.read_values))
            self.assertEqual(sorted(v for _,v in remap.read_values),sorted(v for _,v in orig.read_values))
    def test_exit_gate_preserved(self):
        class ExitPolicy:
            def score(self,scene,trace):
                st=trace.bayesian_state(scene);value,choice=expected_terminal(scene,st)
                return Scores(tuple((i,value-1) for i in range(len(scene.sources))),value,choice)
        base=NoNeutralReads(ExitPolicy())
        for mode in MODES:
            original=base.score(self.scene,self.root)
            self.assertEqual(RerankInformative(base,mode).score(self.scene,self.root),original)
    def test_no_change_if_role_B_already_seen(self):
        trace=self.root.append(self.scene,1,+1)
        original=self.base.score(self.scene,trace)
        changed=RerankInformative(self.base,'role_completion').score(self.scene,trace)
        self.assertEqual(changed.exit_value,original.exit_value)
    def test_invalid_candidate_target_none(self):
        self.assertIsNone(propose_index(self.scene,self.root,(),'all_maxp'))
        self.assertIsNone(propose_index(self.scene,self.root,(4,),'all_maxp'))
    def test_no_private_teacher(self):
        import src.n0k_informative_address as mod
        src=inspect.getsource(mod)
        self.assertNotIn('ExactVOI',src)
        self.assertNotIn('root_attribution',src)
        self.assertNotIn('optim.',src)
    def test_valid_B_first_trajectory(self):
        world=sample_world(self.scene,random.Random(11))
        for mode in MODES:
            _,actions=execute_ordered(self.scene,world,EvidenceTrace(),RerankInformative(self.base,mode),selection_mode='joint_mask')
            self.assertLessEqual(len(actions),5)
            self.assertTrue(actions[-1].startswith('EXIT('))
            self.assertFalse(any(self.scene.sources[int(a[5:-1])].role=='N' for a in actions if a.startswith('READ(')))

class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(773);cls.model=GainNet().eval()
    def test_parameter_count(self):self.assertEqual(self.model.count(),2705)
    def test_paired_rows(self):
        r=paired_eval(self.model,881,count=2,families=('n16_neutral_twelve','n16_informative'))
        self.assertEqual(len(r),4)
        for row in r:
            self.assertTrue(all(row[arm+'_neutral_reads']==0 for arm in ('learned_guard',*MODES)))
    def test_aggregate(self):
        data=aggregate(paired_eval(self.model,23,count=2,families=FAMILIES_K))
        self.assertEqual(len(data),14)
        self.assertIn('delta_role_completion',data['n16_informative'])
    def test_empty_aggregate_rejected(self):
        with self.assertRaises(ValueError):aggregate([])
    def test_no_training_weight_mutation(self):
        before=weight_digest(self.model)
        paired_eval(self.model,23,count=2,families=('n16_informative',))
        self.assertEqual(before,weight_digest(self.model))
    def test_predeclared_gates(self):
        agg=aggregate(paired_eval(self.model,25,count=2,families=FAMILIES_K))
        seeds={s:{'root_maxp':0.,'all_maxp':0.,'role_completion':0.} for s in (11,23,37)}
        g=gates(agg,seeds,True)
        self.assertEqual(len(g),10)
        self.assertTrue(g['historical_n0i_model_hashes_3of3'])
    def test_disallow_unknown_family(self):
        with self.assertRaises(ValueError):list(fresh_worlds(12,count=2,families=('n17_informative',)))
    def test_untrained_pilot_finite(self):
        out=paired_eval(self.model,881,count=2,families=('n6_informative',))
        self.assertTrue(all(math.isfinite(x['all_maxp']) for x in out))

if __name__=='__main__':unittest.main()
