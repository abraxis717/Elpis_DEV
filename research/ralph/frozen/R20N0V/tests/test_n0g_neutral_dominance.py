"""Adversarial controls for strictly public, toy-specific N-source suppression."""
from __future__ import annotations
import hashlib
import math
import random
import unittest
import torch
from src.matched_action_gain import GainNet,LearnedPolicy,TRAIN_FAMILIES,generate_scene
from src.voi_reference import PublicSource,PublicScene,PublicState,posterior,feasible_after,ExactVOI
from src.trace_bridge import EvidenceTrace,execute_ordered
from src.rollout_audit import HiddenWorld,Scores,choose
from src.n0g_neutral_dominance import NoNeutralReads,neutral_stats
from src.n0g_runner import (HISTORICAL_N0F_REFRESHED,SEEDS,EVAL_SEEDS,COUNT,
                          root_decision_diagnostic,evaluate_paired,aggregate,preregistered_gates)


class ContrivedNeutralOverread:
    def score(self,scene,trace):
        state=trace.bayesian_state(scene)
        seen={i for i,_ in state.observations}
        return Scores(tuple((i,10. if s.role=='N' else 0.) for i,s in enumerate(scene.sources) if i not in seen),.3,'EXIT(UNKNOWN)')

class NeutralDominanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(101)
        cls.model=GainNet().eval()
        cls.policy=LearnedPolicy(cls.model)
        cls.scene=generate_scene(1001,'held_n6')

    def test_training_support_excludes_neutral(self):
        for family in TRAIN_FAMILIES:
            for j in range(6):
                self.assertNotIn('N',tuple(s.role for s in generate_scene(1200+j,family).sources))
    def test_held_six_contains_two_neutrals(self):
        self.assertEqual([s.role for s in self.scene.sources].count('N'),2)
    def test_neutral_read_is_feasible_at_root(self):
        self.assertTrue(all(feasible_after(self.scene,PublicState(),i) for i,s in enumerate(self.scene.sources) if s.role=='N'))
    def test_neutral_observation_changes_no_posterior(self):
        st=PublicState()
        i=next(i for i,s in enumerate(self.scene.sources) if s.role=='N')
        self.assertEqual(posterior(self.scene,st),posterior(self.scene,st.append(self.scene,i,+1)))
        self.assertEqual(posterior(self.scene,st),posterior(self.scene,st.append(self.scene,i,-1)))
    def test_neutral_cost_strictly_positive_in_held(self):
        self.assertTrue(all(s.cost>0 for s in self.scene.sources if s.role=='N'))
    def test_guard_has_no_neutral_in_scoring(self):
        p=NoNeutralReads(self.policy)
        score=p.score(self.scene,EvidenceTrace())
        self.assertTrue(score.read_values)
        self.assertTrue(all(self.scene.sources[i].role!='N' for i,_ in score.read_values))
        score.validate(self.scene,PublicState())
    def test_guard_preserves_exit_and_non_neutral_scores_exactly(self):
        tr=EvidenceTrace()
        before=self.policy.score(self.scene,tr)
        after=NoNeutralReads(self.policy).score(self.scene,tr)
        self.assertEqual((before.exit_value,before.exit_action),(after.exit_value,after.exit_action))
        self.assertEqual(tuple((i,v) for i,v in before.read_values if self.scene.sources[i].role!='N'),after.read_values)
    def test_guard_no_difference_for_no_neutral_scene(self):
        scene=generate_scene(7,'strong')
        base=self.policy.score(scene,EvidenceTrace())
        self.assertEqual(base,NoNeutralReads(self.policy).score(scene,EvidenceTrace()))
    def test_contrived_policy_really_prefers_neutral_before_guard(self):
        scene=self.scene;tr=EvidenceTrace();over=ContrivedNeutralOverread()
        raw=choose(scene,PublicState(),over.score(scene,tr),mode='joint_mask')
        new=choose(scene,PublicState(),NoNeutralReads(over).score(scene,tr),mode='joint_mask')
        self.assertTrue(raw.startswith('READ('))
        self.assertEqual(scene.sources[int(raw[5:-1])].role,'N')
        self.assertEqual(new,'EXIT(UNKNOWN)')
    def test_no_private_sign_or_world_passed_to_guard(self):
        base=NoNeutralReads(ContrivedNeutralOverread())
        self.assertEqual(set(base.__dataclass_fields__),{'base'})
        self.assertEqual(len(base.score(self.scene,EvidenceTrace()).read_values),4)
    def test_guard_never_increases_neutral_reads(self):
        scene=self.scene
        world=HiddenWorld(1,1,tuple([1]*len(scene.sources)))
        a,acts=execute_ordered(scene,world,EvidenceTrace(),ContrivedNeutralOverread(),selection_mode='joint_mask')
        b,guarded=execute_ordered(scene,world,EvidenceTrace(),NoNeutralReads(ContrivedNeutralOverread()),selection_mode='joint_mask')
        self.assertGreater(neutral_stats(scene,acts)['neutral_reads'],0)
        self.assertEqual(neutral_stats(scene,guarded)['neutral_reads'],0)
        self.assertEqual(b,.3)
    def test_fixed_four_read_budget(self):
        world=HiddenWorld(1,1,tuple([1]*len(self.scene.sources)))
        _,acts=execute_ordered(self.scene,world,EvidenceTrace(),NoNeutralReads(ContrivedNeutralOverread()),selection_mode='joint_mask')
        self.assertLessEqual(neutral_stats(self.scene,acts)['total_reads'],4)
    def test_permutation_invariance_public_mask(self):
        for seed in (11,23,37):
            src=list(self.scene.sources)
            random.Random(seed).shuffle(src)
            scene=PublicScene(tuple(src),4)
            raw=NoNeutralReads(ContrivedNeutralOverread()).score(scene,EvidenceTrace())
            self.assertTrue(all(scene.sources[i].role!='N' for i,_ in raw.read_values))
    def test_neutral_stats_rejects_invalid(self):
        with self.assertRaises(ValueError):neutral_stats(self.scene,('UNKNOWN',))
        with self.assertRaises(AssertionError):neutral_stats(self.scene,('EXIT(UNKNOWN)','READ(0)'))
    def test_root_diagnostic_public_only(self):
        diagnostic=root_decision_diagnostic(self.scene,{'base':ContrivedNeutralOverread(),'guard':NoNeutralReads(ContrivedNeutralOverread())})
        self.assertEqual(diagnostic['base_root_neutral'],1)
        self.assertEqual(diagnostic['guard_root_neutral'],0)
        self.assertGreaterEqual(diagnostic['base_root_regret'],0)
    def test_paired_one_scene_smoke(self):
        torch.manual_seed(1003)
        models={'fixed_qpi':GainNet().eval(),'refreshed_qpi':GainNet().eval()}
        rows=evaluate_paired(models,6009911,count=2,families=('held_n6','strong'))
        self.assertEqual(len(rows),4)
        self.assertEqual(aggregate(rows)['strong']['refreshed_qpi_guard_gain'],0)
        for r in rows:self.assertEqual(r['refreshed_qpi_guard_neutral_reads'],0)
    def test_inference_does_not_mutate_model(self):
        before=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in self.model.parameters())).digest()
        _=NoNeutralReads(self.policy).score(self.scene,EvidenceTrace())
        after=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in self.model.parameters())).digest()
        self.assertEqual(before,after)
    def test_all_historical_weight_admissions_precede_eval_begin(self):
        import ast
        from pathlib import Path
        code=(Path(__file__).resolve().parents[1]/'src/n0g_runner.py').read_text()
        block=ast.get_source_segment(code,next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='run_study'))
        self.assertLess(block.index('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL'),block.index('EVAL_BEGIN seed='))
        self.assertLess(block.index('if not parity:'),block.index('EVAL_BEGIN seed='))
    def test_historical_hashes_and_fresh_seeds(self):
        self.assertEqual(set(HISTORICAL_N0F_REFRESHED),set(SEEDS))
        self.assertTrue(all(len(v)==64 for v in HISTORICAL_N0F_REFRESHED.values()))
        self.assertEqual(COUNT,96)
        self.assertEqual(len(set(EVAL_SEEDS.values())),3)
        self.assertTrue(all(v>1000000 and v not in (1147911,1247923,1347937) for v in EVAL_SEEDS.values()))
    def test_frozen_gates_require_actual_improvement(self):
        x={f:{'refreshed_qpi_guard_gain':0.,'refreshed_qpi_guard_pair_gap':0.,'refreshed_qpi_guard_neutral_reads':0.,'refreshed_qpi_base_total_reads':0.,'refreshed_qpi_guard_total_reads':0.,'refreshed_qpi_guard':.3} for f in ('strong','weak','expensive','conflict','forced_AAAB','mixed','redundant','held_n6')}
        gate=preregistered_gates(x,{11:0,23:0,37:0},True)
        self.assertFalse(gate['fresh_held_n6_gain_ge_0_03'])
        self.assertFalse(gate['held_n6_guard_gain_all_seeds_positive'])
        self.assertFalse(all(gate.values()))

if __name__=='__main__':unittest.main()
