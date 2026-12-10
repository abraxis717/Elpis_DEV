"""R20N0AG mechanics only; deliberately independent enumeration and negative controls."""
from __future__ import annotations
import itertools
import unittest
from math import prod
from unittest.mock import patch
import n0ag_latent_partition_reference as c
import n0ae_correlated_reference as ae
from src.voi_reference import PublicScene as C1Scene, PublicSource as C1Source, PublicState as C1State, ExactVOI


def example(max_reads=4,accuracies=(.95,.9,.95,.88),cost=.02):
    src=tuple(c.PublicSource(r,a,cost) for r,a in zip(('A','B','A','B'),accuracies))
    h0=c.DependencyHypothesis((0,0,0,0),(.2,))
    h1=c.DependencyHypothesis((0,1,1,1),(.2,.2))
    return c.PublicScene(src,(h0,h1),(.5,.5),max_reads)


def singleton(scene,index=0):
    return c.PublicScene(scene.sources,(scene.hypotheses[index],),(1.,),scene.max_reads)


def to_ae(scene,h=0):
    hyp=scene.hypotheses[h]
    return ae.Scene(tuple(ae.Source(src.role,src.intrinsic_accuracy,src.cost,hyp.groups[i])
                          for i,src in enumerate(scene.sources)),hyp.flip_probabilities,scene.max_reads)


def direct_joint(scene,state):
    """Independent non-cached likelihood enumerator; no production posterior use."""
    weights=[]
    for hidx,h in enumerate(scene.hypotheses):
        for a in (-1,1):
            for b in (-1,1):
                for flips in itertools.product((-1,1),repeat=len(h.flip_probabilities)):
                    w=scene.prior[hidx]/4
                    for p,flip in zip(h.flip_probabilities,flips):
                        w*=p if flip==-1 else 1-p
                    for idx,obs in state.observations:
                        src=scene.sources[idx]
                        if src.role=='N':w*=.5
                        else:
                            raw=a if src.role=='A' else b
                            w*=src.intrinsic_accuracy if obs==raw*flips[h.groups[idx]] else 1-src.intrinsic_accuracy
                    if w>0:weights.append((hidx,a,b,flips,w))
    z=sum(row[-1] for row in weights)
    if z<=0:raise ValueError('impossible')
    return {(h,a,b,flip):w/z for h,a,b,flip,w in weights}


def manual_two_step(sc,st):
    # Explicit depth-two expansion, never using exact_plan.
    best=c.terminal(sc,st)[0]
    for i in range(len(sc.sources)):
        if not c.feasible(sc,st,i):continue
        p=c.predictive_positive(sc,st,i)
        q=-sc.sources[i].cost
        for sign,pr in ((1,p),(-1,1-p)):
            if pr<=0:continue
            child=st.append(sc,i,sign)
            last=c.terminal(sc,child)[0]
            for j in range(len(sc.sources)):
                if not c.feasible(sc,child,j):continue
                pj=c.predictive_positive(sc,child,j)
                qj=-sc.sources[j].cost
                for sj,pjsgn in ((1,pj),(-1,1-pj)):
                    if pjsgn>0:qj+=pjsgn*c.terminal(sc,child.append(sc,j,sj))[0]
                last=max(last,qj)
            q+=pr*last
        best=max(best,q)
    return best


class C2BMechanics(unittest.TestCase):
    def test_01_world_posterior_independent_enumeration(self):
        sc=example()
        for obs in ((),((0,1),),((0,1),(2,1)),((0,1),(1,-1),(2,1))):
            st=c.State(obs)
            own={(h,a,b,f):p for h,a,b,f,p in c.joint_posterior(sc,st)}
            ref=direct_joint(sc,st)
            self.assertEqual(set(own),set(ref))
            self.assertAlmostEqual(sum(own.values()),1.,delta=1e-12)
            for key in own:self.assertAlmostEqual(own[key],ref[key],delta=1e-12)

    def test_02_predictive_equals_independent_joint_enumeration(self):
        sc=example()
        st=c.State(((0,1),(1,-1)))
        ref=direct_joint(sc,st)
        for i in (2,3):
            src=sc.sources[i]
            p=0.
            for (h,a,b,flips),w in ref.items():
                true=a if src.role=='A' else b
                flip=flips[sc.hypotheses[h].groups[i]]
                p+=w*(src.intrinsic_accuracy if true*flip==1 else 1-src.intrinsic_accuracy)
            self.assertAlmostEqual(c.predictive_positive(sc,st,i),p,delta=1e-12)

    def test_03_posterior_hypothesis_update_content_dependency(self):
        sc=example(accuracies=(1.,1.,1.,1.))
        self.assertAlmostEqual(c.hypothesis_posterior(sc,c.State())[0],.5,delta=1e-12)
        self.assertAlmostEqual(c.hypothesis_posterior(sc,c.State())[1],.5,delta=1e-12)
        st=c.State(((0,1),(2,-1)))
        self.assertAlmostEqual(c.hypothesis_posterior(sc,st)[0],0.,delta=1e-12)
        self.assertAlmostEqual(c.hypothesis_posterior(sc,st)[1],1.,delta=1e-12)
        agreeing=c.State(((0,1),(2,1)))
        self.assertGreater(c.hypothesis_posterior(sc,agreeing)[0],.5)

    def test_04_neutral_evidence_cannot_identify_partition(self):
        base=example()
        sc=c.PublicScene((c.PublicSource('N',.5,0.),)+base.sources,
           tuple(c.DependencyHypothesis((h.groups[0],)+h.groups,h.flip_probabilities) for h in base.hypotheses),
           base.prior,4)
        for sign in (-1,1):
            self.assertAlmostEqual(c.hypothesis_posterior(sc,c.State(((0,sign),)))[0],sc.prior[0],delta=1e-12)
            self.assertAlmostEqual(c.hypothesis_posterior(sc,c.State(((0,sign),)))[1],sc.prior[1],delta=1e-12)

    def test_05_single_hypothesis_exactly_reduces_to_real_C2A(self):
        sc=singleton(example(max_reads=3))
        ae_scene=to_ae(sc)
        for signs in itertools.product((-1,1),repeat=2):
            st=c.State(((0,signs[0]),(1,signs[1])))
            old=ae.State(st.observations)
            self.assertAlmostEqual(c.mean_y(sc,st),ae.mean_y(ae_scene,old),delta=1e-12)
            self.assertAlmostEqual(c.terminal(sc,st)[0],ae.terminal(ae_scene,old)[0],delta=1e-12)
            self.assertAlmostEqual(c.exact_plan(sc,st).value,ae.exact_plan(ae_scene,old).value,delta=1e-11)
            for i in (2,3):self.assertAlmostEqual(c.predictive_positive(sc,st,i),ae.predictive_positive(ae_scene,old,i),delta=1e-12)

    def test_06_zero_flip_hypotheses_reduce_to_frozen_C1(self):
        base=example(max_reads=3)
        hs=tuple(c.DependencyHypothesis(h.groups,tuple(0. for _ in h.flip_probabilities)) for h in base.hypotheses)
        sc=c.PublicScene(base.sources,hs,base.prior,3)
        old=C1Scene(tuple(C1Source(s.role,s.intrinsic_accuracy,s.cost) for s in sc.sources),sc.max_reads)
        st=c.State(((0,1),(1,-1)))
        exact=c.exact_plan(sc,st)
        c1=ExactVOI(old,20000).solve(C1State(st.observations))
        self.assertAlmostEqual(exact.value,c1.value,delta=1e-11)
        self.assertAlmostEqual(c.mean_y(sc,st),ae.mean_y(to_ae(singleton(sc)),ae.State(st.observations)),delta=1e-11)

    def test_07_single_step_predictive_branches_recombine(self):
        sc=example()
        st=c.State(((0,1),(1,-1)))
        for i in (2,3):
            p=c.predictive_positive(sc,st,i)
            # Joint world posterior moments obey the tower property.
            child=p*c.mean_y(sc,st.append(sc,i,1))+(1-p)*c.mean_y(sc,st.append(sc,i,-1))
            self.assertAlmostEqual(child,c.mean_y(sc,st),delta=1e-11)

    def test_08_depth_two_dp_manual_reference(self):
        sc=example()
        st=c.State(((0,1),(1,-1)))
        exact=c.exact_plan(sc,st)
        self.assertAlmostEqual(exact.value,manual_two_step(sc,st),delta=1e-11)
        self.assertLessEqual(exact.nodes,c.MAX_NODES)

    def test_09_impossible_history_rejected(self):
        s=(c.PublicSource('A',1.,0.),c.PublicSource('A',1.,0.))
        sc=c.PublicScene(s,(c.DependencyHypothesis((0,0),(0.,)),),(1.,),2)
        with self.assertRaises(ValueError):c.joint_posterior(sc,c.State(((0,1),(1,-1))))

    def test_10_bad_state_and_duplicate_reads_rejected(self):
        sc=example()
        for bad in (c.State(((0,1),(0,-1))),c.State(((1,1),(0,1))),c.State(((0,True),)),c.State(((99,1),)),c.State(((0,0),))):
            with self.subTest(obs=bad.observations):
                with self.assertRaises(ValueError):bad.validate(sc)
        with self.assertRaises(ValueError):c.State(((0,1),)).append(sc,0,1)
        with self.assertRaises(ValueError):c.State().append(sc,1,True)

    def test_11_invalid_public_models_rejected(self):
        s=example()
        invalid=(
           lambda:c.PublicSource('Z',.8,.01),lambda:c.PublicSource('A',.49,.01),
           lambda:c.PublicSource('B',.8,-.1),lambda:c.DependencyHypothesis((0,2),(.2,.2)),
           lambda:c.DependencyHypothesis((0,0),(.7,)),lambda:c.DependencyHypothesis((0,0),(0.,.1)),
           lambda:c.PublicScene(s.sources,s.hypotheses,(.1,.1),4),
           lambda:c.PublicScene(s.sources,s.hypotheses,(.5,.5),5),
           lambda:c.PublicScene(s.sources,s.hypotheses,(1.,),4),
           lambda:c.PublicScene(s.sources,(s.hypotheses[0],)*2,(.5,.5),4),
           lambda:c.PublicScene(s.sources*3,s.hypotheses,s.prior,4),
           lambda:c.PublicScene(s.sources,(c.DependencyHypothesis((0,0),(0.,)),), (1.,),4),
        )
        for factory in invalid:
            with self.subTest(factory=str(factory)):
                with self.assertRaises(ValueError):factory()

    def test_12_bounded_nodes_stop_and_excessive_reads(self):
        sc=example()
        st=c.State(((0,1),(1,-1)))
        with self.assertRaises(RuntimeError):c.exact_plan(sc,st,max_nodes=1)
        for val in (0,True,20001,-1):
            with self.assertRaises(ValueError):c.exact_plan(sc,st,max_nodes=val)
        maxed=c.State(((0,1),(1,1),(2,1),(3,1)))
        self.assertEqual(c.exact_plan(sc,maxed).action,c.terminal(sc,maxed)[1])

    def test_13_mutation_sensitive_dependency_binding(self):
        sc=example(accuracies=(1.,1.,1.,1.))
        st=c.State(((0,1),(2,-1)))
        ref=direct_joint(sc,st)
        self.assertAlmostEqual(c.hypothesis_posterior(sc,st)[0],0.)
        # A deliberately broken model that always reuses its prior must fail a real equality check.
        with patch.object(c,'hypothesis_posterior',return_value=sc.prior):
            with self.assertRaises(AssertionError):
                self.assertAlmostEqual(c.hypothesis_posterior(sc,st)[0],sum(w for (h,*_),w in ref.items() if h==0),delta=1e-10)

    def test_14_unknown_single_group_flip_rate_collapses_to_prior_mean(self):
        # With one episode-fixed shared Bernoulli flip, uncertainty about p
        # alone adds no observable within-episode structure.
        src=(c.PublicSource('A',.91,.01),c.PublicSource('B',.82,.01),
             c.PublicSource('A',.89,.01),c.PublicSource('B',.87,.01))
        h0=c.DependencyHypothesis((0,0,0,0),(.05,))
        h1=c.DependencyHypothesis((0,0,0,0),(.45,))
        mix=c.PublicScene(src,(h0,h1),(.30,.70),4)
        eff=c.PublicScene(src,(c.DependencyHypothesis((0,0,0,0),(.33,)),),(1.,),4)
        for obs in ((),((0,1),),((0,1),(1,-1)),((0,1),(1,-1),(2,1))):
            st=c.State(obs)
            self.assertAlmostEqual(c.mean_y(mix,st),c.mean_y(eff,st),delta=1e-12)
            for i in range(4):
                if i not in [j for j,_ in obs]:
                    self.assertAlmostEqual(c.predictive_positive(mix,st,i),c.predictive_positive(eff,st,i),delta=1e-12)

    def test_15_static_prior_and_no_oracle_dependency(self):
        sc=example()
        self.assertEqual(sc.prior,(.5,.5))
        self.assertFalse(hasattr(sc,'true_hypothesis'))
        self.assertFalse(hasattr(c,'ExactVOI'))
        self.assertFalse(hasattr(c,'torch'))
        self.assertEqual(c.MAX_READS,4)
        self.assertEqual(c.MAX_HYPOTHESES,4)
        self.assertEqual(c.MAX_SOURCES,8)


if __name__=='__main__':unittest.main()
