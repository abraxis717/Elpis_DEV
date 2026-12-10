import math
import random
import unittest
from itertools import product
from src.voi_reference import (PublicScene,PublicSource,PublicState,posterior,
    expected_terminal,feasible_after,predictive_sign_probability,ExactVOI)
from src.calibration import CounterfactualRecord,summarize


def scene(*items, budget=4):
    return PublicScene(tuple(PublicSource(*x) for x in items),budget)


class ReferenceTests(unittest.TestCase):
    def test_unknown_at_zero(self):
        s=scene(('A',.9,.045),('B',.9,.045),budget=0)
        d=ExactVOI(s).solve()
        self.assertEqual(d.choice,'EXIT(UNKNOWN)')
        self.assertEqual(d.value,.3)
    def test_only_A_no_supported_answer(self):
        s=scene(*([('A',.99,.045)]*12))
        d=ExactVOI(s).solve()
        self.assertEqual(d.choice,'EXIT(UNKNOWN)')
        self.assertEqual(d.value,.3)
    def test_only_B_no_supported_answer(self):
        s=scene(*([('B',.99,.045)]*12))
        self.assertEqual(ExactVOI(s).solve().value,.3)
    def test_neutral_alone_dominated(self):
        s=scene(('N',1,.01),('A',.9,.04),('B',.9,.04))
        d=ExactVOI(s).solve()
        self.assertNotEqual(d.choice,'READ(0)')
    def test_strong_two_reads(self):
        s=scene(('A',.95,.045),('B',.95,.045))
        d=ExactVOI(s).solve()
        self.assertEqual(d.choice,'READ(0)')
        self.assertAlmostEqual(d.value,.72)
    def test_weak_abstain(self):
        s=scene(('A',.6,.045),('B',.6,.045))
        d=ExactVOI(s).solve()
        self.assertEqual(d.choice,'EXIT(UNKNOWN)')
    def test_expensive_abstain_if_both_costly(self):
        s=scene(('A',.95,.26),('B',.95,.26))
        self.assertEqual(ExactVOI(s).solve().choice,'EXIT(UNKNOWN)')
    def test_posterior_product(self):
        s=scene(('A',.9,.04),('B',.8,.04))
        st=PublicState(((0,1),(1,-1)))
        self.assertAlmostEqual(posterior(s,st)[0],.8)
        self.assertAlmostEqual(posterior(s,st)[1],-.6)
        self.assertAlmostEqual(posterior(s,st)[2],-.48)
        self.assertEqual(expected_terminal(s,st)[1],'EXIT(-1)')
    def test_asymmetric_conflict_not_cancel(self):
        s=scene(('A',.9,.02),('A',.8,.02),('B',.9,.02))
        m=posterior(s,PublicState(((0,1),(1,-1))))[0]
        self.assertGreater(m,0)
    def test_matched_conflict_cancel(self):
        s=scene(('A',.9,.02),('A',.9,.02),('B',.9,.02))
        m=posterior(s,PublicState(((0,1),(1,-1))))[0]
        self.assertAlmostEqual(m,0)
    def test_perfect_source(self):
        s=scene(('A',1.0,.02),('B',1.0,.02),('A',.75,.02))
        self.assertEqual(posterior(s,PublicState(((0,1),)))[0],1)
        self.assertAlmostEqual(predictive_sign_probability(s,PublicState(((0,1),)),2),.75)
        self.assertAlmostEqual(ExactVOI(s).solve().value,.96)
    def test_impossible_conflicting_perfect(self):
        s=scene(('A',1.0,.02),('A',1.0,.02),('B',.9,.02))
        with self.assertRaises(ValueError):
            posterior(s,PublicState(((0,1),(1,-1))))
    def test_duplicate_observations_rejected(self):
        s=scene(('A',.9,.02),('B',.9,.02))
        with self.assertRaises(ValueError):
            PublicState(((0,1),(0,-1))).validate(s)
    def test_unsorted_rejected(self):
        s=scene(('A',.9,.02),('B',.9,.02))
        with self.assertRaises(ValueError):
            PublicState(((1,1),(0,1))).validate(s)
    def test_nonfinite_cost_rejected(self):
        with self.assertRaises(ValueError):
            PublicSource('A',.9,float('nan'))
    def test_nonfinite_reliability_rejected(self):
        with self.assertRaises(ValueError):
            PublicSource('B',float('inf'),.01)
    def test_bad_role_rejected(self):
        with self.assertRaises(ValueError):
            PublicSource('X',.8,.01)
    def test_support_feasibility(self):
        s=scene(('A',.9,.01),('A',.9,.01),('B',.9,.01),budget=2)
        self.assertTrue(feasible_after(s,PublicState(),0))
        self.assertTrue(feasible_after(s,PublicState(),2))
        self.assertFalse(feasible_after(s,PublicState(((0,1),)),1))
    def test_AAAB_reaches_B(self):
        s=scene(('A',.85,.01),('A',.85,.01),('A',.85,.01),('B',.95,.01))
        first=ExactVOI(s).solve()
        self.assertNotEqual(first.choice,'EXIT(UNKNOWN)')
        self.assertGreater(first.value,.3)
    def test_budget_monotonic(self):
        items=(('A',.95,.03),('B',.95,.03),('B',.8,.03))
        values=[ExactVOI(scene(*items,budget=b)).solve().value for b in range(5)]
        self.assertTrue(all(a <= b+1e-9 for a,b in zip(values,values[1:])))
    def test_cost_monotonic(self):
        vals=[]
        for cost in (.0,.01,.045,.09,.20):
            vals.append(ExactVOI(scene(('A',.95,cost),('B',.95,cost))).solve().value)
        self.assertTrue(all(a >= b-1e-9 for a,b in zip(vals,vals[1:])))
    def test_no_sunk_cost_in_q(self):
        s=scene(('A',.95,.2),('B',.95,.01),budget=2)
        st=PublicState(((0,1),))
        self.assertAlmostEqual(ExactVOI(s).solve(st).value,.80) # .81 - .01, excludes sunk .2
    def test_node_cap_rejects(self):
        s=scene(('A',.9,.01),('B',.9,.01),('A',.9,.01),('B',.9,.01))
        with self.assertRaises(RuntimeError):
            ExactVOI(s,max_nodes=1).solve()
    def test_permutation_invariance(self):
        orig=scene(('A',.95,.04),('B',.91,.03),('N',.7,.02),('A',.76,.01))
        perm=scene(('A',.76,.01),('N',.7,.02),('B',.91,.03),('A',.95,.04))
        self.assertAlmostEqual(ExactVOI(orig).solve().value,ExactVOI(perm).solve().value,places=10)
    def test_posterior_against_enumeration(self):
        rng=random.Random(7801)
        for _ in range(30):
            sources=[(rng.choice('AB'),rng.uniform(.51,.98),.01) for _ in range(5)]
            sc=scene(*sources)
            obs=PublicState(tuple(sorted((i,rng.choice((-1,1))) for i in range(4))))
            weights={}
            for a,b in product((-1,1),repeat=2):
                weight=.25
                for i,sign in obs.observations:
                    role,p,_=sources[i]
                    truth=a if role=='A' else b
                    weight*=p if truth==sign else 1-p
                weights[(a,b)]=weight
            z=sum(weights.values())
            ma=sum(a*w/z for (a,b),w in weights.items())
            mb=sum(b*w/z for (a,b),w in weights.items())
            got=posterior(sc,obs)
            self.assertAlmostEqual(got[0],ma,places=10)
            self.assertAlmostEqual(got[1],mb,places=10)
    def test_independent_probability(self):
        s=scene(('A',.8,.02),('A',.9,.02),('B',.8,.02))
        st=PublicState(((0,1),))
        self.assertAlmostEqual(predictive_sign_probability(s,st,1),.74)
    def test_no_private_hidden_inputs(self):
        s=scene(('A',.9,.02),('B',.9,.02))
        self.assertEqual(set(s.__dataclass_fields__),{'sources','max_reads'})
        self.assertEqual(set(PublicState.__dataclass_fields__),{'observations'})
    def test_calibration_rejects_nan(self):
        with self.assertRaises(ValueError):
            CounterfactualRecord('a','f',1,1,0,3,.04,True,float('nan'),.3,.3,.3)
    def test_cluster_count(self):
        rows=[CounterfactualRecord('a','f',1,1,0,3,.04,True,.5,.3,.4,.3),
              CounterfactualRecord('a','f',1,1,0,3,.04,True,.5,.3,.4,.3),
              CounterfactualRecord('a','f',1,2,0,3,.04,True,.4,.3,.4,.3)]
        result=summarize(rows)
        self.assertEqual(result[0]['q_read_bias']['n_episodes'],2)
        self.assertEqual(result[0]['n_rows'],3)
        self.assertAlmostEqual(result[0]['q_read_bias']['mean'],.05)
    def test_empty_calibration_rejected(self):
        with self.assertRaises(ValueError):
            summarize([])
    def test_maximum_16_nodes_budget(self):
        s=scene(*([('A',.85,.1)]*8),*([('B',.85,.1)]*8))
        result=ExactVOI(s,max_nodes=80000).solve()
        self.assertLessEqual(result.visited_states,80000)
        self.assertGreaterEqual(result.value,.3)

if __name__=='__main__': unittest.main()
