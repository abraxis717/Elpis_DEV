"""Independent decision-intervention contract tests; NO prospective split access."""
from __future__ import annotations
import inspect,math,random,unittest
import torch
from torch import nn
from src.n0b_action_interventions import *
from src.matched_action_gain import generate_scene,fit,GainNet,LearnedPolicy,FAMILIES
from src.rollout_audit import sample_world
from src.trace_bridge import execute_ordered,EvidenceTrace
from src.voi_reference import PublicSource,PublicScene

class Constant(nn.Module):
    def __init__(self,score:float):super().__init__();self.v=float(score)
    def forward(self,x):return torch.full((x.shape[0],),self.v)

class LowReliabilityFirst(nn.Module):
    def forward(self,x):return 1.0-x[:,15]

class TestInterventions(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_source_only_decision_api(self):
        self.assertEqual(list(inspect.signature(decide_public).parameters),['scene','trace','model','mode','ref_cache'])
        self.assertNotIn('world',inspect.signature(decide_public).parameters)
    def test_reject_unknown_mode(self):
        with self.assertRaises(ValueError):decide_public(generate_scene(1,'strong'),EvidenceTrace(),Constant(0),'new')
    def test_no_hidden_sign_in_public_scene(self):
        scene=generate_scene(1,'strong')
        self.assertEqual(set(vars(scene.sources[0])),{'role','reliability','cost'})
        left=decide_public(scene,EvidenceTrace(),Constant(-1),'both')
        right=decide_public(scene,EvidenceTrace(),Constant(+1),'both')
        self.assertEqual((left.decision,left.oracle_action,left.oracle_regret),(right.decision,right.oracle_action,right.oracle_regret))
    def test_perfect_pair_stop_repair(self):
        s=PublicScene((PublicSource('A',.99,.015),PublicSource('B',.99,.015)))
        trace=EvidenceTrace();m=Constant(-1)
        self.assertEqual(decide_public(s,trace,m,'baseline').decision,'EXIT(UNKNOWN)')
        self.assertEqual(decide_public(s,trace,m,'address_only').decision,'EXIT(UNKNOWN)')
        self.assertTrue(decide_public(s,trace,m,'gate_only').decision.startswith('READ('))
        self.assertTrue(decide_public(s,trace,m,'both').decision.startswith('READ('))
    def test_weak_gate_repair(self):
        s=PublicScene((PublicSource('A',.55,.16),PublicSource('B',.54,.16)))
        m=Constant(+1)
        self.assertTrue(decide_public(s,EvidenceTrace(),m,'baseline').decision.startswith('READ('))
        self.assertTrue(decide_public(s,EvidenceTrace(),m,'address_only').decision.startswith('READ('))
        self.assertEqual(decide_public(s,EvidenceTrace(),m,'gate_only').decision,'EXIT(UNKNOWN)')
        self.assertEqual(decide_public(s,EvidenceTrace(),m,'both').decision,'EXIT(UNKNOWN)')
    def test_structural_infeasibility_never_read(self):
        s=generate_scene(4,'redundant')
        for mode in MODES:
            self.assertEqual(decide_public(s,EvidenceTrace(),Constant(+9),mode).decision,'EXIT(UNKNOWN)')
    def test_address_only_preserves_read_decision(self):
        s=PublicScene((PublicSource('A',.55,.015),PublicSource('A',.99,.015),PublicSource('B',.99,.015)))
        m=LowReliabilityFirst()
        b=decide_public(s,EvidenceTrace(),m,'baseline')
        a=decide_public(s,EvidenceTrace(),m,'address_only')
        self.assertTrue(b.decision.startswith('READ('))
        self.assertTrue(a.decision.startswith('READ('))
        self.assertNotEqual(b.decision,a.decision)
    def test_gate_only_preserves_baseline_address_rank(self):
        s=PublicScene((PublicSource('A',.55,.015),PublicSource('A',.99,.015),PublicSource('B',.99,.015)))
        m=LowReliabilityFirst()
        b=decide_public(s,EvidenceTrace(),m,'baseline')
        g=decide_public(s,EvidenceTrace(),m,'gate_only')
        self.assertEqual(b.decision,g.decision)
    def test_gate_cannot_force_infeasible_read(self):
        s=PublicScene((PublicSource('A',.99,.0),PublicSource('B',.99,.0)),max_reads=0)
        for mode in MODES:
            self.assertEqual(decide_public(s,EvidenceTrace(),Constant(+2),mode).decision,'EXIT(UNKNOWN)')
    def test_hard_four_read_cap(self):
        s=generate_scene(12,'held_n6');w=sample_world(s,random.Random(9))
        for mode in MODES:
            v,n,steps=execute_mode(s,w,Constant(+10),mode)
            self.assertLessEqual(n,4);self.assertLessEqual(len(steps),5)
            self.assertTrue(steps[-1].decision.startswith('EXIT('))
            self.assertTrue(math.isfinite(v))
    def test_disjoint_seeded_worlds_deterministic(self):
        a=list(scenes_worlds(99101,2,('strong','weak')))
        b=list(scenes_worlds(99101,2,('strong','weak')))
        self.assertEqual(a,b)
    def test_count_guard(self):
        for n in (0,1,129):
            with self.assertRaises(ValueError):list(scenes_worlds(9,n,('strong',)))
    def test_family_guard(self):
        with self.assertRaises(ValueError):list(scenes_worlds(9,2,('nonfamily',)))
    def test_baseline_exact_native_synthetic_parity(self):
        s=generate_scene(44,'held_n6');w=sample_world(s,random.Random(1))
        m=GainNet().eval()
        v1,actions=execute_ordered(s,w,EvidenceTrace(),LearnedPolicy(m),selection_mode='joint_mask')
        v2,n,steps=execute_mode(s,w,m,'baseline')
        self.assertAlmostEqual(v1,v2,places=12)
        self.assertEqual(actions,tuple(t.decision for t in steps))
    def test_both_oracle_zero_expected_action_regret(self):
        s=generate_scene(4,'held_n6');w=sample_world(s,random.Random(23))
        _,_,steps=execute_mode(s,w,Constant(-1),'both')
        self.assertTrue(all(t.oracle_regret<1e-8 for t in steps))
    def test_weak_repair_realized(self):
        s=PublicScene((PublicSource('A',.55,.16),PublicSource('B',.54,.16)))
        w=sample_world(s,random.Random(1));m=Constant(+1)
        baseline=execute_mode(s,w,m,'baseline')[0]
        gate=execute_mode(s,w,m,'gate_only')[0]
        self.assertLess(baseline,.3);self.assertEqual(gate,.3)
    def test_perfect_repair_realized(self):
        s=PublicScene((PublicSource('A',1.,0.),PublicSource('B',1.,0.)))
        w=sample_world(s,random.Random(1));m=Constant(-1)
        self.assertEqual(execute_mode(s,w,m,'baseline')[0],.3)
        self.assertEqual(execute_mode(s,w,m,'gate_only')[0],1.0)
    def test_paired_episodes_and_summarize(self):
        m=GainNet().eval()
        rows=eval_modes(m,seed=99111,count=2,families=('strong','weak'))
        self.assertEqual(len(rows),4)
        stats=summarize(rows)
        self.assertEqual(set(stats),{'strong','weak'})
        self.assertAlmostEqual(stats['strong']['address_only_gain'],stats['strong']['address_only']-stats['strong']['baseline'])
    def test_summary_reject_empty(self):
        with self.assertRaises(ValueError):summarize([])
    def test_weights_immutable(self):
        s=generate_scene(77,'strong');w=sample_world(s,random.Random(9))
        m=GainNet().eval();before={k:v.detach().clone() for k,v in m.state_dict().items()}
        for mode in MODES:execute_mode(s,w,m,mode)
        self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in before.items()))
    def test_strict_exception_test_never_swallowed(self):
        with self.assertRaisesRegex(ValueError,'unknown intervention'):
            decide_public(generate_scene(1,'strong'),EvidenceTrace(),Constant(0),'bad')

if __name__=='__main__':unittest.main()
