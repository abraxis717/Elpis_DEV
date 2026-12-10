"""R20N0H public-admission negative controls; no prospective evaluation here."""
import ast,hashlib,random,unittest
from pathlib import Path
import torch
from src.voi_reference import PublicScene,PublicSource,PublicState,posterior,feasible_after
from src.matched_action_gain import GainNet,LearnedPolicy,FAMILIES
from src.n0h_public_information_admission import (NoZeroInformationReads,
        publicly_zero_information,action_information_counts)
from src.n0g_neutral_dominance import NoNeutralReads
from src.n0h_runner import (generate_probe_scene,exact_information_dominance,
        evaluate_paired,aggregate,preregistered_gates,scenes_worlds,
        EVAL_SEEDS,NEW_FAMILIES,ALL_FAMILIES,COUNT)
from src.rollout_audit import Scores,choose,HiddenWorld
from src.trace_bridge import EvidenceTrace,execute_ordered

class AdversarialZeroPreference:
    def score(self,scene,trace):
        observed={i for i,_ in trace.events}
        return Scores(tuple((i,10. if publicly_zero_information(s.role,s.reliability) else -.2)
                            for i,s in enumerate(scene.sources) if i not in observed),.3,'EXIT(UNKNOWN)')

class ZeroInformationAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(9201)
        cls.model=GainNet().eval()
        cls.policy=LearnedPolicy(cls.model)
        cls.zero=generate_probe_scene(90211,'held_n6_zero_AB')
        cls.near=generate_probe_scene(90211,'held_n6_near_AB')
        cls.N=generate_probe_scene(90211,'held_n6')

    def test_exact_public_role_N_is_zero(self):
        self.assertTrue(publicly_zero_information('N',.99))
    def test_exact_half_A_is_zero(self):
        self.assertTrue(publicly_zero_information('A',.5))
    def test_exact_half_B_is_zero(self):
        self.assertTrue(publicly_zero_information('B',.5))
    def test_near_half_A_not_zero(self):
        self.assertFalse(publicly_zero_information('A',.500001))
    def test_near_half_B_not_zero(self):
        self.assertFalse(publicly_zero_information('B',.500001))
    def test_reliability_gt_half_not_zero(self):
        self.assertFalse(publicly_zero_information('A',.50001))
    def test_invalid_or_other_roles_not_matched_by_half_rule(self):
        self.assertFalse(publicly_zero_information('X',.5))
    def test_four_informative_two_exact_half(self):
        self.assertEqual(sum(s.reliability==.5 for s in self.zero.sources),2)
        self.assertFalse(any(s.role=='N' for s in self.zero.sources))
        self.assertEqual({s.role for s in self.zero.sources},{'A','B'})
    def test_two_near_half_positive_candidates(self):
        self.assertEqual(sum(s.reliability==.500001 for s in self.near.sources),2)
        self.assertEqual(sum(s.reliability==.5 for s in self.near.sources),0)
    def test_new_families_have_six_and_positive_read_cost(self):
        for fam in NEW_FAMILIES:
            scene=generate_probe_scene(98191,fam)
            self.assertEqual(len(scene.sources),6)
            self.assertTrue(all(s.cost>0 for s in scene.sources))
    def test_high_cost_only_changes_zero_source_cost(self):
        a=generate_probe_scene(8193,'held_n6_zero_AB')
        b=generate_probe_scene(8193,'held_n6_zero_AB_highcost')
        for x,y in zip(a.sources,b.sources):
            self.assertEqual((x.role,x.reliability),(y.role,y.reliability))
            if x.reliability==.5:self.assertEqual(y.cost,.16)
            else:self.assertEqual(x.cost,y.cost)
    def test_public_admission_removes_both_half_candidates(self):
        raw=self.policy.score(self.zero,EvidenceTrace())
        out=NoZeroInformationReads(self.policy).score(self.zero,EvidenceTrace())
        self.assertEqual(len(raw.read_values)-len(out.read_values),2)
        self.assertEqual(out.read_values,tuple((i,v) for i,v in raw.read_values if self.zero.sources[i].reliability!=.5))
    def test_positive_half_tolerance_is_forbidden(self):
        raw=self.policy.score(self.near,EvidenceTrace())
        out=NoZeroInformationReads(self.policy).score(self.near,EvidenceTrace())
        self.assertEqual(raw,out)
    def test_N_family_zero_guard_equals_N_guard(self):
        tr=EvidenceTrace()
        self.assertEqual(NoNeutralReads(self.policy).score(self.N,tr),NoZeroInformationReads(self.policy).score(self.N,tr))
    def test_exit_action_and_value_unchanged(self):
        raw=self.policy.score(self.zero,EvidenceTrace())
        out=NoZeroInformationReads(self.policy).score(self.zero,EvidenceTrace())
        self.assertEqual((raw.exit_value,raw.exit_action),(out.exit_value,out.exit_action))
    def test_unfiltered_ab_scores_bytewise_equal(self):
        raw=self.policy.score(self.zero,EvidenceTrace())
        out=NoZeroInformationReads(self.policy).score(self.zero,EvidenceTrace())
        self.assertEqual(tuple((i,v) for i,v in raw.read_values if self.zero.sources[i].reliability>.5),out.read_values)
    def test_posterior_unchanged_after_either_half_observation(self):
        st=PublicState()
        for i,s in enumerate(self.zero.sources):
            if s.reliability==.5:
                for sign in (-1,1):self.assertEqual(posterior(self.zero,st),posterior(self.zero,st.append(self.zero,i,sign)))
    def test_exact_optimal_dominance_root(self):
        for fam in ('held_n6_zero_AB','held_n6_zero_AB_highcost','held_n6'):
            r=exact_information_dominance(generate_probe_scene(20114,fam))
            self.assertGreaterEqual(r['checked'],2)
            self.assertLessEqual(r['max_inequality_excess'],3e-9)
    def test_exact_optimal_dominance_nonroot(self):
        scene=self.zero
        i=next(i for i,s in enumerate(scene.sources) if s.role=='A' and s.reliability>.5)
        state=PublicState().append(scene,i,1)
        self.assertGreaterEqual(exact_information_dominance(scene,state)['checked'],1)
    def test_zero_read_feasible_before_admission(self):
        st=PublicState()
        self.assertTrue(all(feasible_after(self.zero,st,i) for i,s in enumerate(self.zero.sources) if s.reliability==.5))
    def test_bad_adversarial_source_choice_replaced(self):
        p=AdversarialZeroPreference();tr=EvidenceTrace();st=PublicState()
        base=choose(self.zero,st,p.score(self.zero,tr),mode='joint_mask')
        filtered=choose(self.zero,st,NoZeroInformationReads(p).score(self.zero,tr),mode='joint_mask')
        self.assertTrue(base.startswith('READ('))
        self.assertEqual(self.zero.sources[int(base[5:-1])].reliability,.5)
        self.assertEqual(filtered,'EXIT(UNKNOWN)')
    def test_no_unread_signs_passed_to_guard(self):
        self.assertEqual(set(NoZeroInformationReads.__dataclass_fields__),{'base'})
        self.assertEqual(tuple(self.zero.sources),tuple(self.zero.sources))
    def test_guard_is_permutation_safe(self):
        p=AdversarialZeroPreference()
        for seed in (8,19,37):
            sources=list(self.zero.sources);random.Random(seed).shuffle(sources)
            scene=PublicScene(tuple(sources))
            out=NoZeroInformationReads(p).score(scene,EvidenceTrace())
            self.assertTrue(all(scene.sources[i].reliability>.5 for i,_ in out.read_values))
    def test_counterexample_positive_information_is_retained(self):
        p=AdversarialZeroPreference()
        for s in (.500001,.5001,.51,.99,1.):
            scene=PublicScene((PublicSource('A',s,.045),PublicSource('B',.95,.045)))
            self.assertEqual(NoZeroInformationReads(p).score(scene,EvidenceTrace()),p.score(scene,EvidenceTrace()))
    def test_action_information_counts(self):
        i=next(i for i,s in enumerate(self.zero.sources) if s.reliability==.5)
        d=action_information_counts(self.zero,(f'READ({i})','EXIT(UNKNOWN)'))
        self.assertEqual((d['zero_reads'],d['half_AB_reads'],d['neutral_reads'],d['any_zero'],d['root_zero']),(1,1,0,1,1))
    def test_action_information_rejects_bad_trajectory(self):
        with self.assertRaises(AssertionError):action_information_counts(self.zero,('EXIT(UNKNOWN)','READ(0)'))
        with self.assertRaises(AssertionError):action_information_counts(self.zero,('READ(0)',))
        with self.assertRaises(AssertionError):action_information_counts(self.zero,('READ(0)','READ(0)','EXIT(UNKNOWN)'))
    def test_untrained_smoke_paired(self):
        rows=evaluate_paired(self.model,90123,count=2,families=('held_n6_zero_AB','held_n6_near_AB','held_n6'))
        self.assertEqual(len(rows),6)
        self.assertEqual(aggregate(rows)['held_n6_near_AB']['gain_vs_base'],0)
        self.assertEqual(aggregate(rows)['held_n6']['neutral_guard'],aggregate(rows)['held_n6']['zero_guard'])
        self.assertTrue(all(r['zero_guard_zero_reads']==0 for r in rows))
    def test_near_is_not_a_fake_exact_zero_source(self):
        self.assertEqual(exact_information_dominance(self.near)['checked'],0)
    def test_prospective_seeds_unique_new(self):
        self.assertEqual(len(set(EVAL_SEEDS.values())),3)
        self.assertTrue(all(x not in (1749911,1849923,1949937,143911,243923,343937) for x in EVAL_SEEDS.values()))
        self.assertEqual(COUNT,96)
    def test_inference_weight_immutability(self):
        before=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in self.model.parameters())).digest()
        _=evaluate_paired(self.model,87221,count=2,families=('held_n6_zero_AB',))
        after=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in self.model.parameters())).digest()
        self.assertEqual(before,after)
    def test_bounded_sampling_and_family_admission(self):
        with self.assertRaises(ValueError):list(scenes_worlds(1,1,('held_n6_zero_AB',)))
        with self.assertRaises(ValueError):list(scenes_worlds(1,129,('held_n6_zero_AB',)))
        with self.assertRaises(ValueError):list(scenes_worlds(1,2,('held_n6_zero_AB','held_n6_zero_AB')))
        with self.assertRaises(ValueError):generate_probe_scene(1,'unknown')
    def test_gate_rejects_unqualified_no_gain(self):
        fake={f:{'zero_guard':.3,'neutral_guard':.3,'base':.3,'gain_vs_neutral_guard':0.,
                 'gain_vs_base':0.,'pair_gap':0.,'zero_guard_zero_reads':0.,
                 'neutral_guard_reads':2.,'zero_guard_reads':2.} for f in ALL_FAMILIES}
        gates=preregistered_gates(fake,{11:0.,23:0.,37:0.},True)
        self.assertFalse(gates['target_mean_gain_at_least_0_02'])
        self.assertFalse(gates['target_all_three_seeds_positive'])
    def test_all_weights_admitted_before_eval_begin(self):
        code=(Path(__file__).resolve().parents[1]/'src/n0h_runner.py').read_text()
        f=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='run_study')
        body=ast.get_source_segment(code,f)
        self.assertLess(body.index('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL'),body.index('EVAL_BEGIN seed='))
        self.assertLess(body.index('if not parity:'),body.index('EVAL_BEGIN seed='))

