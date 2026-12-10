from __future__ import annotations
import inspect,math,random,unittest
import torch
from src.rollout_audit import Scores, choose, sample_world
from src.voi_reference import PublicScene, PublicSource, expected_terminal
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.matched_action_gain import GainNet, LearnedPolicy, public_pair_policy
from src.n0g_neutral_dominance import NoNeutralReads
from src.n0k_informative_address import FAMILIES_K, TARGETS
from src.n0l_root_gate import RootViabilityGate,viable_pair,arms,paired_eval,aggregate,gates
from src.n0l_runner import EVAL_SEEDS,COUNT
from src.n0a_runner import weight_digest

class ExitOnly:
    def score(self,scene,trace):
        st=trace.bayesian_state(scene)
        exit_value,exit_action=expected_terminal(scene,st)
        idx=[i for i in range(len(scene.sources)) if i not in {j for j,_ in st.observations}]
        return Scores(tuple((i,exit_value-1+i*.001) for i in idx),exit_value,exit_action)

class ReadFirst:
    def score(self,scene,trace):
        st=trace.bayesian_state(scene)
        exit_value,exit_action=expected_terminal(scene,st)
        idx=[i for i in range(len(scene.sources)) if i not in {j for j,_ in st.observations}]
        return Scores(tuple((i,exit_value+2-i*.1) for i in idx),exit_value,exit_action)

def scene(p=.99,c=.045):
    return PublicScene((PublicSource('A',p,c),PublicSource('B',p,c),PublicSource('N',.5,c)),max_reads=4)

class ViabilityTests(unittest.TestCase):
    def test_positive(self):self.assertTrue(viable_pair(scene())[0])
    def test_negative(self):self.assertFalse(viable_pair(scene(.6))[0])
    def test_not_only_reliability(self):self.assertFalse(viable_pair(scene(.85,.16))[0])
    def test_n_only(self):
        s=PublicScene((PublicSource('N',.5,.045),PublicSource('A',.99,.045)),4)
        self.assertFalse(viable_pair(s)[0])
    def test_budget_one(self):
        s=PublicScene((PublicSource('A',.99,.045),PublicSource('B',.99,.045)),max_reads=1)
        self.assertFalse(viable_pair(s)[0])
    def test_public_pairs_agree_with_heuristic(self):
        for s in (scene(),scene(.6),scene(.85,.16)):
            yes,_=viable_pair(s)
            world=sample_world(s,random.Random(17))
            _,cnt=public_pair_policy(s,world)
            self.assertEqual(yes,cnt==2)
    def test_permutations(self):
        s=scene()
        for inds in ((0,1,2),(1,0,2),(2,0,1),(2,1,0)):
            t=PublicScene(tuple(s.sources[j] for j in inds),max_reads=4)
            self.assertEqual(viable_pair(s),viable_pair(t))
    def test_no_unread_sign_dependency(self):
        self.assertEqual(viable_pair(scene()),viable_pair(scene()))

class RootInterventionTests(unittest.TestCase):
    def setUp(self):
        self.scene=scene()
        self.root=EvidenceTrace()
        self.base=NoNeutralReads(ExitOnly())
        self.gate=RootViabilityGate(self.base)
    def test_root_forces_read(self):
        st=self.root.bayesian_state(self.scene)
        orig=choose(self.scene,st,self.base.score(self.scene,self.root),mode='joint_mask')
        next=choose(self.scene,st,self.gate.score(self.scene,self.root),mode='joint_mask')
        self.assertEqual(orig,'EXIT(UNKNOWN)')
        self.assertTrue(next.startswith('READ('))
    def test_root_leave_exit_value(self):
        b=self.base.score(self.scene,self.root)
        g=self.gate.score(self.scene,self.root)
        self.assertEqual((b.exit_value,b.exit_action),(g.exit_value,g.exit_action))
    def test_root_only_one_score_changes(self):
        b=dict(self.base.score(self.scene,self.root).read_values)
        g=dict(self.gate.score(self.scene,self.root).read_values)
        self.assertEqual(sum(b[i]!=g[i] for i in b),1)
        self.assertTrue(set(b)==set(g))
        self.assertNotIn(2,b)
    def test_continuation_exact_unchanged(self):
        t=self.root.append(self.scene,0,+1)
        self.assertEqual(self.base.score(self.scene,t),self.gate.score(self.scene,t))
    def test_costly_pair_no_force(self):
        s=scene(.85,.16)
        t=EvidenceTrace()
        self.assertEqual(self.base.score(s,t),self.gate.score(s,t))
    def test_weak_pair_no_force(self):
        s=scene(.55,.045)
        self.assertEqual(self.base.score(s,self.root),self.gate.score(s,self.root))
    def test_existing_read_no_intervention(self):
        b=NoNeutralReads(ReadFirst());g=RootViabilityGate(b)
        self.assertEqual(b.score(self.scene,self.root),g.score(self.scene,self.root))
    def test_no_N_at_root(self):
        decision=choose(self.scene,self.root.bayesian_state(self.scene),self.gate.score(self.scene,self.root),mode='joint_mask')
        if decision.startswith('READ('):self.assertNotEqual(self.scene.sources[int(decision[5:-1])].role,'N')
    def test_joint_reorders_forced_read(self):
        from src.n0k_informative_address import RerankInformative
        pol=RerankInformative(self.gate,'role_completion')
        chosen=choose(self.scene,self.root.bayesian_state(self.scene),pol.score(self.scene,self.root),mode='joint_mask')
        self.assertTrue(chosen.startswith('READ('))
    def test_no_hidden_world_in_score(self):
        self.assertEqual(tuple(inspect.signature(self.gate.score).parameters),('scene','trace'))
    def test_immutable(self):
        model=GainNet().eval();before=weight_digest(model)
        RootViabilityGate(NoNeutralReads(LearnedPolicy(model))).score(self.scene,self.root)
        self.assertEqual(before,weight_digest(model))

class FreshEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(9981)
        cls.model=GainNet().eval()
    def test_parameter_count(self):self.assertEqual(self.model.count(),2705)
    def test_arms(self):self.assertEqual(set(arms(self.model)),{'learned_guard','root_gate','role_address','joint'})
    def test_fresh_seeds(self):
        self.assertEqual(COUNT,96)
        self.assertEqual(len(set(EVAL_SEEDS.values())),3)
        self.assertFalse(set(EVAL_SEEDS.values()) & {5159111,5259123,5359137,4158111,4258123,4358137})
    def test_four_arms_and_pair(self):
        rows=paired_eval(self.model,7,count=2,families=('n16_informative',))
        self.assertEqual(len(rows),2)
        for r in rows:
            for arm in ('learned_guard','root_gate','role_address','joint','pair'):
                self.assertTrue(math.isfinite(r[arm]))
    def test_no_neutral(self):
        rows=paired_eval(self.model,8,count=2,families=('n6_neutral_front',))
        for r in rows:
            self.assertEqual([r[a+'_neutral_reads'] for a in ('learned_guard','root_gate','role_address','joint')],[0]*4)
    def test_aligned_world_sample(self):
        rows=paired_eval(self.model,21,count=2,families=('n6_neutral_front',))
        self.assertEqual([r['episode'] for r in rows],[0,1])
    def test_eval_deterministic(self):
        r1=paired_eval(self.model,24,count=2,families=('n16_informative',))
        r2=paired_eval(self.model,24,count=2,families=('n16_informative',))
        self.assertEqual(r1,r2)
    def test_aggregation(self):
        a=aggregate(paired_eval(self.model,12,count=2,families=FAMILIES_K))
        self.assertEqual(len(a),14)
        self.assertIn('joint_interaction',a['n16_informative'])
        self.assertEqual(len(TARGETS),13)
    def test_empty_rejected(self):
        with self.assertRaises(ValueError):aggregate([])
    def test_frozen_gates(self):
        a=aggregate(paired_eval(self.model,12,count=2,families=FAMILIES_K))
        g=gates(a,{11:{'joint':0.1},23:{'joint':0.2},37:{'joint':0.2}},True)
        self.assertTrue(g['historical_n0i_hashes_3of3'])
        self.assertTrue(g['zero_neutral_reads_all_arms'])
        self.assertGreaterEqual(len(g),10)
    def test_inference_immutable(self):
        before=weight_digest(self.model)
        paired_eval(self.model,14,count=2,families=('n16_informative',))
        self.assertEqual(before,weight_digest(self.model))
    def test_no_oracle(self):
        import src.n0l_root_gate as mod
        s=inspect.getsource(mod)
        self.assertNotIn('ExactVOI',s)
        self.assertNotIn('true_a',s)
        self.assertNotIn('true_b',s)
    def test_root_viability_not_a_dominance_law(self):
        # Source order and continuation remain policy-dependent; merely public root heuristic.
        self.assertFalse(viable_pair(scene(.55))[0])

if __name__=='__main__':unittest.main()
