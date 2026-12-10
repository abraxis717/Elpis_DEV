"""Nonprospective mechanics only: no scientific bank, learned weights, or C2 qualification."""
import itertools
import random
import unittest
from unittest.mock import patch
from src.voi_reference import PublicSource,PublicScene,PublicState,posterior,expected_terminal,predictive_sign_probability
import n0ae_correlated_reference as c

class C2ReferenceMechanics(unittest.TestCase):
    def make_scene(self,prob=(.2,),accuracy=.9,cost=.04,max_reads=4):
        return c.Scene((c.Source('A',accuracy,cost,0), c.Source('B',accuracy,cost,0),
                        c.Source('A',accuracy,cost,0),c.Source('B',accuracy,cost,0)),prob,max_reads)

    def test_posterior_normalization_and_independent_factorization(self):
        rng=random.Random(20261107)
        for _ in range(60):
            probs=tuple(rng.choice((0.,.05,.2,.4)) for _ in range(3))
            src=tuple(c.Source(rng.choice(('A','B','N')),rng.uniform(.6,.97),rng.uniform(0,.1),rng.randrange(3)) for _ in range(6))
            sc=c.Scene(src,probs,4)
            keys=rng.sample(range(6),rng.randrange(5))
            st=c.State(tuple(sorted((i,rng.choice((-1,1))) for i in keys)))
            world=c.world_posterior(sc,st)
            self.assertAlmostEqual(sum(w for *_,w in world),1.,delta=1e-11)
            self.assertAlmostEqual(c.mean_y(sc,st),c.factorized_y_posterior(sc,st),delta=1e-11)

    def test_uncorrelated_exact_reduction_to_c1(self):
        sc=self.make_scene(prob=(0.,),accuracy=.8,cost=.01)
        old=c1_scene(sc)
        for signs in itertools.product((-1,1),repeat=3):
            st=c.State(tuple((i,sgn) for i,sgn in enumerate(signs)))
            legacy=PublicState(st.observations)
            self.assertAlmostEqual(c.mean_y(sc,st),posterior(old,legacy)[2],delta=1e-11)
            self.assertAlmostEqual(c.terminal(sc,st)[0],expected_terminal(old,legacy)[0],delta=1e-11)
            self.assertAlmostEqual(c.predictive_positive(sc,st,3),predictive_sign_probability(old,legacy,3),delta=1e-11)
        st=c.State(((0,1),(1,1)))
        self.assertAlmostEqual(c.exact_plan(sc,st).value, c1_exact_value(old,PublicState(st.observations)),delta=1e-10)

    def test_cross_role_flip_cancels_in_target(self):
        sc=self.make_scene(prob=(.2,),accuracy=1.,cost=0.)
        st=c.State(((0,1),(1,1)))
        self.assertAlmostEqual(c.mean_y(sc,st),1.)
        old=c1_scene(sc)
        self.assertAlmostEqual(posterior(old,PublicState(st.observations))[2],.36)
        self.assertAlmostEqual(c.terminal(sc,st)[0],1.)

    def test_same_role_repeated_information_is_correlated(self):
        sc=self.make_scene(prob=(.2,),accuracy=1.,cost=0.)
        p1=c.world_posterior(sc,c.State(((0,1),)))
        p2=c.world_posterior(sc,c.State(((0,1),(2,1))))
        self.assertAlmostEqual(sum(w for a,b,g,w in p1 if a==1),.8)
        self.assertAlmostEqual(sum(w for a,b,g,w in p2 if a==1),.8)
        # Marginal-independent model is falsely confident after a second same-group read.
        old=c1_scene(sc)
        self.assertAlmostEqual(posterior(old,PublicState(((0,1),(2,1))))[0],(0.8**2-0.2**2)/(0.8**2+0.2**2))

    def test_bounded_exact_two_step_independent_manual_enumeration(self):
        sc=self.make_scene(prob=(.2,),accuracy=.9,cost=.02)
        st=c.State(((0,1),(1,-1)))
        root=c.exact_plan(sc,st)
        v2=manual_two_step(sc,st)
        self.assertAlmostEqual(root.value,v2,delta=1e-11)
        self.assertLessEqual(root.nodes,20_000)

    def test_invalid_states_and_duplicates(self):
        sc=self.make_scene()
        for obs in (((0,1),(0,-1)),((2,1),(0,1)),((99,1),),((0,0),),((0,True),)):
            with self.subTest(obs=obs),self.assertRaises(ValueError): c.State(obs).validate(sc)
        with self.assertRaises(ValueError):c.State(((0,1),)).append(sc,0,-1)
        with self.assertRaises(ValueError):c.State().append(sc,2,True)

    def test_reject_invalid_source_and_scene(self):
        for factory in (
            lambda:c.Source('C',.7,.01,0),lambda:c.Source('A',.49,.01,0),
            lambda:c.Source('A',.7,-1,0),lambda:c.Source('A',.7,.01,True),
            lambda:c.Scene((c.Source('A',.7,.01,2),),(.2,),4),
            lambda:c.Scene((c.Source('A',.7,.01,0),),(.6,),4),
            lambda:c.Scene((c.Source('A',.7,.01,0),),(.2,),5),
            lambda:c.Scene(tuple(c.Source('A',.7,.01,0) for _ in range(17)),(.2,),4)
        ):
            with self.assertRaises(ValueError):factory()

    def test_impossible_perfect_observations_rejected(self):
        sc=c.Scene((c.Source('A',1,0,0),c.Source('A',1,0,0)),(0.,),2)
        with self.assertRaises(ValueError):c.world_posterior(sc,c.State(((0,1),(1,-1))))
        self.assertAlmostEqual(c.predictive_positive(sc,c.State(((0,1),)),1),1.)

    def test_node_budget_fails_closed(self):
        sc=self.make_scene()
        st=c.State(((0,1),(1,-1)))
        with self.assertRaises(RuntimeError):c.exact_plan(sc,st,max_nodes=1)
        for wrong in (0,20_001,True,-1):
            with self.assertRaises(ValueError):c.exact_plan(sc,st,max_nodes=wrong)

    def test_negative_mutation_independent_reference_does_not_go_green(self):
        sc=self.make_scene(prob=(.2,),accuracy=1.,cost=0.)
        st=c.State(((0,1),(1,1)))
        proper=c.mean_y(sc,st)
        # A mutant treating correlated sources as independent must be detected.
        misspecified=posterior(c1_scene(sc),PublicState(st.observations))[2]
        self.assertGreater(abs(proper-misspecified),.5)
        with patch.object(c,'mean_y',return_value=misspecified):
            self.assertGreater(abs(c.mean_y(sc,st)-c.factorized_y_posterior(sc,st)),.5)

    def test_no_learning_no_external_oracle(self):
        self.assertFalse(hasattr(c,'torch'))
        self.assertFalse(hasattr(c,'ExactVOI'))
        self.assertEqual(c.MAX_SOURCES,16)
        self.assertEqual(c.MAX_READS,4)


def c1_scene(scene):
    return PublicScene(tuple(PublicSource(s.role,c.marginal_accuracy(scene,i),s.cost) for i,s in enumerate(scene.sources)),scene.max_reads)

def c1_exact_value(scene,state):
    from src.voi_reference import ExactVOI
    return ExactVOI(scene,80000).solve(state).value

def manual_two_step(scene,state):
    """Independent depth-two explicit action/outcome enumeration (nonrecursive)."""
    stop=c.terminal(scene,state)[0]
    best=stop
    for i in range(len(scene.sources)):
        if not c.feasible(scene,state,i):continue
        q=-scene.sources[i].cost
        p=c.predictive_positive(scene,state,i)
        for sign,prob in ((1,p),(-1,1-p)):
            if prob<=0:continue
            nxt=state.append(scene,i,sign)
            last=c.terminal(scene,nxt)[0]
            for j in range(len(scene.sources)):
                if not c.feasible(scene,nxt,j):continue
                pp=c.predictive_positive(scene,nxt,j)
                qj=-scene.sources[j].cost
                for sgn,pr in ((1,pp),(-1,1-pp)):
                    if pr>0:qj+=pr*c.terminal(scene,nxt.append(scene,j,sgn))[0]
                last=max(last,qj)
            q+=prob*last
        best=max(best,q)
    return best

if __name__=='__main__':unittest.main()
