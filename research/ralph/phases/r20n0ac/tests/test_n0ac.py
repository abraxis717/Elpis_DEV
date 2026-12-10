"""Focused nonprospective tests. Python unittest discovery, not manual invocation.

The independent reference below enumerates hidden A/B worlds only in tests.
It must never enter inference or the R20N0AC prospective evaluator.
"""
from __future__ import annotations
import math
import unittest
from unittest.mock import patch

from src.voi_reference import (PublicScene, PublicSource, PublicState,
    ExactVOI, expected_terminal)
from src.n0v_independent_reference import best_pair
from n0x_public_residual_policy import FEATURES
from n0aa_public_last_read import choose_last_public
from n0ac_root_regret_audit import (audit_branch, audit_scene, offline_last_value,
    offline_root_q, scene_for, fresh_seed, EPS, STREAMS, FAMILIES, TARGETS,
    CONTROLS, PER_FAMILY)


def independent_worlds(scene, state):
    """Literal four-world Bayes with observation likelihoods, not logit update."""
    weights=[]
    for a in (-1,+1):
        for b in (-1,+1):
            w=.25
            for idx,obs in state.observations:
                src=scene.sources[idx]
                truth=a if src.role=='A' else b if src.role=='B' else None
                w*=.5 if truth is None else src.reliability if obs==truth else 1.0-src.reliability
            weights.append(((a,b),w))
    den=sum(w for _,w in weights)
    if den<=0:
        raise ValueError('impossible observation branch')
    return [(xy,w/den) for xy,w in weights]


def independent_terminal(scene,state):
    if not {'A','B'}.issubset({scene.sources[i].role for i,_ in state.observations}):
        return .30
    worlds=independent_worlds(scene,state)
    y=sum(a*b*p for (a,b),p in worlds)
    return max(.30,abs(y))


def independent_probability(scene,state,index,sign):
    src=scene.sources[index]
    total=0.
    for (a,b),weight in independent_worlds(scene,state):
        truth=a if src.role=='A' else b if src.role=='B' else None
        likelihood=.5 if truth is None else src.reliability if sign==truth else 1.0-src.reliability
        total+=weight*likelihood
    return total


def independent_value(scene,state,steps):
    stop=independent_terminal(scene,state)
    if steps==0 or len(state.observations)>=scene.max_reads:
        return stop
    best=stop
    used={i for i,_ in state.observations}
    for i,src in enumerate(scene.sources):
        if i in used or src.role not in ('A','B'):
            continue
        q=-src.cost
        for sign in (-1,+1):
            p=independent_probability(scene,state,i,sign)
            if p>0:
                q+=p*independent_value(scene,state.append(scene,i,sign),steps-1)
        if q>best+1e-11:
            best=q
    return best


def sample_scene():
    return PublicScene((PublicSource('A',.92,.01),PublicSource('A',.69,0.0),
        PublicSource('A',1.,.08),PublicSource('A',.85,.045),
        PublicSource('B',.91,.012),PublicSource('B',.63,0.0),
        PublicSource('B',.98,.13),PublicSource('B',.75,.01)),4)


class R20N0ACTests(unittest.TestCase):
    def setUp(self):
        self.heads=([0.09]+[0.]*(FEATURES-1),[0.02]+[0.]*(FEATURES-1))

    def test_parent_public_state_and_one_step_reference(self):
        scene=sample_scene();pair=best_pair(scene)
        self.assertIsNotNone(pair)
        for a in (-1,+1):
            for b in (-1,+1):
                st=PublicState().append(scene,pair.a,a).append(scene,pair.b,b)
                self.assertAlmostEqual(expected_terminal(scene,st)[0],independent_terminal(scene,st),places=11)
                self.assertAlmostEqual(offline_last_value(scene,st),independent_value(scene,st,1),places=11)
                for i,s in enumerate(scene.sources):
                    if i in (pair.a,pair.b) or s.role=='N':continue
                    q=-s.cost
                    for sign in (-1,+1):
                        prob=independent_probability(scene,st,i,sign)
                        if prob>0:
                            q+=prob*independent_value(scene,st.append(scene,i,sign),1)
                    self.assertAlmostEqual(offline_root_q(scene,st,i),q,places=10)

    def test_independent_two_step_all_four_branches(self):
        scene=sample_scene();pair=best_pair(scene)
        for a in (-1,+1):
            for b in (-1,+1):
                st=PublicState().append(scene,pair.a,a).append(scene,pair.b,b)
                self.assertAlmostEqual(ExactVOI(scene,80000).solve(st).value,
                    independent_value(scene,st,2),places=10)
                result=audit_branch(scene,st,self.heads)
                self.assertLessEqual(result['max_final_error'],EPS)
                self.assertGreaterEqual(result['root_regret'],-EPS)

    def test_perfect_outcome_zero_probability(self):
        sc=PublicScene(tuple([PublicSource('A',1.,0.)]*4+
            [PublicSource('B',.95,0.)]*4),4)
        pair=best_pair(sc)
        st=PublicState().append(sc,pair.a,+1).append(sc,pair.b,+1)
        self.assertAlmostEqual(offline_last_value(sc,st),independent_value(sc,st,1),places=10)
        self.assertLessEqual(audit_branch(sc,st,self.heads)['max_final_error'],EPS)

    def test_nonprospective_legacy_final_regret_nonnegative(self):
        for j,f in enumerate(('n8_informative','n10_expensive','n8_free_repeat',
                'n12_A1_B11','n12_varied_costs')):
            d=audit_scene(scene_for(700300+j,f),self.heads)
            self.assertGreaterEqual(d['final_regret_legacy'],-EPS)
            self.assertGreaterEqual(d['root_regret'],-EPS)
            self.assertLessEqual(d['max_final_error'],EPS)

    def test_wrong_last_step_mutation_is_detected(self):
        sc=PublicScene(tuple([PublicSource('A',.9,0.0)]*4+
            [PublicSource('B',.9,0.0)]*4),4)
        # Force the learned head to read; suppress a profitable final read.
        with patch('n0ac_root_regret_audit.choose_last_public',return_value=None):
            with self.assertRaisesRegex(AssertionError,'public analytic final-read is not exact'):
                audit_scene(sc,self.heads)

    def test_controls_are_exact_nonintervention(self):
        for j,f in enumerate(CONTROLS):
            d=audit_scene(scene_for(288009+j,f),self.heads)
            self.assertAlmostEqual(d['oracle'],d['stop'],places=12)
            self.assertAlmostEqual(d['greedy_hybrid'],d['stop'],places=12)
            self.assertGreaterEqual(d['root_regret'],-EPS)
            if f != 'n8_perfect':
                self.assertAlmostEqual(d['root_regret'],0.,places=12)
                self.assertAlmostEqual(d['final_regret_legacy'],0.,places=12)

    def test_budget_three_branch_rejected_not_miscompared(self):
        sc=PublicScene(sample_scene().sources,3)
        pair=best_pair(sc)
        st=PublicState().append(sc,pair.a,+1).append(sc,pair.b,-1)
        with self.assertRaisesRegex(ValueError,'budget-four'):
            audit_branch(sc,st,self.heads)

    def test_invalid_seed_or_family_fail_closed(self):
        for fn in (lambda:fresh_seed(0,TARGETS[0],0),
                   lambda:fresh_seed(STREAMS[0],'unregistered',0),
                   lambda:fresh_seed(STREAMS[0],TARGETS[0],PER_FAMILY),
                   lambda:scene_for(-1,TARGETS[0]),
                   lambda:scene_for(1,'unregistered')):
            with self.assertRaises(ValueError):fn()

    def test_zero_head_and_source_horizon_constraints(self):
        sc=sample_scene();pair=best_pair(sc)
        st=PublicState().append(sc,pair.a,+1).append(sc,pair.b,+1)
        zero=([0.]*FEATURES,[0.]*FEATURES)
        d=audit_branch(sc,st,zero)
        self.assertEqual(d['learned_root_read'],0)
        self.assertGreaterEqual(d['false_exit_regret'],-EPS)
        self.assertLessEqual(d['max_final_error'],EPS)
        self.assertEqual(choose_last_public(sc,st,0.0) is None,False if
            independent_value(sc,st,1)>independent_terminal(sc,st)+1e-10 else True)

    def test_source_specs_bounded_and_fresh_bank_unique(self):
        seeds=[fresh_seed(s,f,i) for s in STREAMS for f in FAMILIES for i in range(PER_FAMILY)]
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertTrue(all(s not in (79441011,79441023,79441037,
            54181011,54181023,54181037) for s in STREAMS))
        for j,f in enumerate(FAMILIES):
            sc=scene_for(991002+j,f)
            self.assertLessEqual(len(sc.sources),16)
            self.assertEqual(sc.max_reads,2 if f=='n12_max2' else 4)


if __name__=='__main__':
    unittest.main()
