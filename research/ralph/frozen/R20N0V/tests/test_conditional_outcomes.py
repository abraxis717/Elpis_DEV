"""Independent adversarial checks for offline conditional Q^pi estimation."""
import math
import random
import unittest
from src.voi_reference import (PublicScene, PublicSource, posterior,
                                expected_terminal, predictive_sign_probability)
from src.rollout_audit import Scores
from src.trace_bridge import EvidenceTrace
from src.conditional_outcomes import (RunningMoments, ConditionalAudit,
   sample_conditional_world, stable_diagnostic_seed, estimate_conditional_q)


def pair(p=1.,cost=.05,budget=4):
    return PublicScene((PublicSource('A',p,cost),PublicSource('B',p,cost)),budget)

class PairPolicy:
    def score(self,scene,trace):
        state=trace.bayesian_state(scene)
        exit_v, exit_action=expected_terminal(scene,state)
        seen={i for i,_ in trace.events}
        vals=tuple((i,1.1) for i in range(len(scene.sources)) if i not in seen)
        return Scores(vals,exit_v,exit_action)

class AbstainPolicy:
    def score(self,scene,trace):
        seen={i for i,_ in trace.events}
        return Scores(tuple((i,.1) for i in range(len(scene.sources)) if i not in seen),.3,'EXIT(UNKNOWN)')

class ChangingPolicy:
    def __init__(self):self.calls=0
    def score(self,scene,trace):
        self.calls+=1
        return Scores(tuple((i,.1+self.calls/100) for i in range(len(scene.sources))
                            if i not in {j for j,_ in trace.events}),.3,'EXIT(UNKNOWN)')

class SpyPolicy(PairPolicy):
    def __init__(self):self.seen=[]
    def score(self,scene,trace):
        self.seen.append((scene,trace))
        return super().score(scene,trace)

class Tests(unittest.TestCase):
    def test_empty_prior_is_uniform(self):
        s=pair(.8)
        rng=random.Random(9)
        samples=[sample_conditional_world(s,EvidenceTrace(),rng) for _ in range(4000)]
        self.assertLess(abs(sum(w.true_a for w in samples)/len(samples)),.05)
        self.assertLess(abs(sum(w.true_b for w in samples)/len(samples)),.05)
    def test_known_posterior_probabilities(self):
        s=PublicScene((PublicSource('A',.8,.01),PublicSource('B',.6,.01)))
        trace=EvidenceTrace(((0,+1),))
        rng=random.Random(42)
        samples=[sample_conditional_world(s,trace,rng) for _ in range(5000)]
        self.assertLess(abs(sum(w.true_a for w in samples)/len(samples)-.6),.05)
        self.assertLess(abs(sum(w.true_b for w in samples)/len(samples)),.05)
    def test_observed_signs_preserved_while_latents_resampled(self):
        s=PublicScene((PublicSource('A',.8,.01),PublicSource('B',.8,.01),PublicSource('N',.5,.01)))
        t=EvidenceTrace(((2,-1),(0,+1)))
        rng=random.Random(10)
        worlds=[sample_conditional_world(s,t,rng) for _ in range(128)]
        self.assertTrue(all(w.signs[0]==+1 and w.signs[2]==-1 for w in worlds))
        self.assertEqual(len({w.true_a for w in worlds}),2)
    def test_predictive_unread_sign_matches_analytic(self):
        s=PublicScene((PublicSource('A',.8,.01),PublicSource('A',.6,.01),PublicSource('B',.7,.01)))
        t=EvidenceTrace(((0,+1),))
        p=predictive_sign_probability(s,t.bayesian_state(s),1)
        rng=random.Random(20)
        estimate=sum(sample_conditional_world(s,t,rng).signs[1]==+1 for _ in range(4000))/4000
        self.assertAlmostEqual(p,estimate,delta=.04)
    def test_neutral_observation_does_not_update_truth(self):
        s=PublicScene((PublicSource('A',.8,.01),PublicSource('B',.7,.01),PublicSource('N',1.,.01)))
        tr=EvidenceTrace(((2,+1),))
        self.assertEqual(posterior(s,tr.bayesian_state(s)),(0.,0.,0.))
    def test_conflicting_evidence_not_naively_cancelled(self):
        s=PublicScene((PublicSource('A',.9,.01),PublicSource('A',.6,.01),PublicSource('B',.8,.01)))
        tr=EvidenceTrace(((1,-1),(0,+1)))
        ma,mb,_=posterior(s,tr.bayesian_state(s))
        self.assertGreater(ma,0.)
        self.assertEqual(mb,0.)
    def test_posterior_permutation_invariant(self):
        s=PublicScene((PublicSource('A',.9,.01),PublicSource('B',.8,.01)))
        a=EvidenceTrace(((0,+1),(1,-1)))
        b=EvidenceTrace(((1,-1),(0,+1)))
        self.assertEqual(posterior(s,a.bayesian_state(s)),posterior(s,b.bayesian_state(s)))
        self.assertNotEqual(a.events,b.events)
    def test_perfect_sources_exact_conditional_value(self):
        s=pair(1.,.05)
        r=estimate_conditional_q(s,EvidenceTrace(),PairPolicy(),base_seed=9,context='exact',draws=24)
        self.assertEqual(r.rollout_count,48)
        self.assertEqual(r.candidate_count,2)
        for x in r.results:
            self.assertAlmostEqual(x.conditioned_read_q,.9,places=12)
            self.assertAlmostEqual(x.conditioned_exit_q,.3,places=12)
            self.assertAlmostEqual(x.conditioned_advantage,.6,places=12)
            self.assertAlmostEqual(x.advantage_se,0.,places=12)
    def test_prefix_cost_not_double_counted(self):
        s=pair(1.,.11)
        tr=EvidenceTrace(((0,+1),))
        r=estimate_conditional_q(s,tr,PairPolicy(),base_seed=10,context='sunk',draws=5)
        self.assertEqual(r.candidate_count,1)
        self.assertAlmostEqual(r.results[0].conditioned_read_q,.89,places=12)
    def test_forced_read_cost_when_policy_immediately_abstains(self):
        s=pair(.52,.12)
        r=estimate_conditional_q(s,EvidenceTrace(),AbstainPolicy(),base_seed=3,context='weak',draws=10)
        self.assertAlmostEqual(r.results[0].conditioned_read_q,.18)
        self.assertAlmostEqual(r.results[0].conditioned_advantage,-.12)
        self.assertAlmostEqual(r.results[0].conditioned_exit_q,.30)
    def test_paired_uncertainty_is_nonnegative(self):
        s=pair(.85,.02)
        r=estimate_conditional_q(s,EvidenceTrace(),PairPolicy(),base_seed=7,context='stoch',draws=128)
        self.assertTrue(all(x.advantage_se is not None and x.advantage_se >= 0. for x in r.results))
        self.assertTrue(any(x.advantage_se > 0 for x in r.results))
    def test_deterministic_new_rng(self):
        args=dict(base_seed=123,context='replay',draws=32)
        a=estimate_conditional_q(pair(.9),EvidenceTrace(),PairPolicy(),**args)
        b=estimate_conditional_q(pair(.9),EvidenceTrace(),PairPolicy(),**args)
        self.assertEqual(a,b)
    def test_context_changes_stream(self):
        s=pair(.9)
        self.assertNotEqual(stable_diagnostic_seed(1,s,EvidenceTrace(),'alpha'),
                            stable_diagnostic_seed(1,s,EvidenceTrace(),'beta'))
    def test_order_changes_stream(self):
        s=pair(.8)
        t1=EvidenceTrace(((0,+1),(1,-1)))
        t2=EvidenceTrace(((1,-1),(0,+1)))
        self.assertNotEqual(stable_diagnostic_seed(1,s,t1,'same'),
                            stable_diagnostic_seed(1,s,t2,'same'))
    def test_same_conditions_spy_never_receives_hidden_world(self):
        spy=SpyPolicy()
        estimate_conditional_q(pair(),EvidenceTrace(),spy,base_seed=12,context='private',draws=3)
        self.assertTrue(all(type(x[0]) is PublicScene and type(x[1]) is EvidenceTrace for x in spy.seen))
        self.assertTrue(all(not hasattr(x[1],'signs') and not hasattr(x[1],'true_a') for x in spy.seen))
    def test_stateful_policy_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'changed'):
            estimate_conditional_q(pair(),EvidenceTrace(),ChangingPolicy(),base_seed=1,context='mut',draws=4)
    def test_invalid_sample_count(self):
        for draws in (0,129):
            with self.subTest(draws=draws),self.assertRaises(ValueError):
                estimate_conditional_q(pair(),EvidenceTrace(),PairPolicy(),base_seed=1,context='bad',draws=draws)
    def test_invalid_candidate_set(self):
        for candidate_list in ((0,0),(-1,),(2,),()):
            with self.subTest(candidate_list=candidate_list),self.assertRaises(ValueError):
                estimate_conditional_q(pair(),EvidenceTrace(),PairPolicy(),base_seed=1,
                                      context='bad',draws=4,candidates=candidate_list)
    def test_candidates_subset_honored(self):
        r=estimate_conditional_q(pair(),EvidenceTrace(),PairPolicy(),base_seed=1,
                                 context='one',draws=4,candidates=(1,))
        self.assertEqual(r.candidate_count,1)
        self.assertEqual(r.results[0].source_index,1)
    def test_bad_context_and_seed(self):
        s=pair()
        for seed,context in ((-1,'x'),(2**63,'x'),(1,'x'*129)):
            with self.subTest(seed=seed),self.assertRaises(ValueError):
                stable_diagnostic_seed(seed,s,EvidenceTrace(),context)
    def test_no_read_budget(self):
        s=PublicScene((PublicSource('A',1.,.0),PublicSource('B',1.,.0)),0)
        with self.assertRaises(ValueError):
            estimate_conditional_q(s,EvidenceTrace(),PairPolicy(),base_seed=3,context='zero')
    def test_perfect_zero_cost(self):
        s=pair(1.,0.)
        r=estimate_conditional_q(s,EvidenceTrace(),PairPolicy(),base_seed=4,context='free',draws=6)
        self.assertAlmostEqual(r.results[0].conditioned_read_q,1.)
    def test_large_scene_hard_bounded(self):
        srcs=tuple(PublicSource('A' if i%2==0 else 'B',1.,.01) for i in range(16))
        s=PublicScene(srcs)
        r=estimate_conditional_q(s,EvidenceTrace(),PairPolicy(),base_seed=4,
                                 context='max',draws=3)
        self.assertEqual(r.rollout_count,48)
        self.assertEqual(len(r.results),16)
    def test_running_moments_streaming_unbiased(self):
        m=RunningMoments()
        for x in (1.,3.,5.):m.push(x)
        self.assertAlmostEqual(m.mean,3.)
        self.assertAlmostEqual(m.sample_se(),math.sqrt(4/3))
        with self.assertRaises(ValueError):m.push(float('nan'))

if __name__=='__main__':unittest.main()
