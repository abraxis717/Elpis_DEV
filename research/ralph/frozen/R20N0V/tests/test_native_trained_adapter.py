import unittest
from types import SimpleNamespace
import torch

from src.native_trained_adapter import (EXPECTED_BELIEF_DIGESTS,
    modules_in,unpack_native_trained_arms,to_public_view,NativeScoredPolicy,
    reconstruct_seed)
from src.native_parent_bridge import PublicView
from src.trace_bridge import EvidenceTrace
from src.voi_reference import PublicScene,PublicSource

class FakeBelief(torch.nn.Module):
    def __init__(self,count=865):
        super().__init__()
        self.x=torch.nn.Parameter(torch.zeros(count))
    def count(self):return self.x.numel()

class FakeScorer(torch.nn.Module):
    def __init__(self,count=3569):
        super().__init__()
        self.x=torch.nn.Parameter(torch.zeros(count))
    def count(self):return self.x.numel()
    def forward(self,x):return x[:,0]

class Tests(unittest.TestCase):
    def setUp(self):
        self.scene=PublicScene((PublicSource('A',.8,.045),
                                PublicSource('B',.7,.045),
                                PublicSource('N',.6,.045)))

    def test_expected_belief_pins_declared(self):
        self.assertEqual(set(EXPECTED_BELIEF_DIGESTS),{11,23,37})
        self.assertTrue(all(len(v)==64 for arm in EXPECTED_BELIEF_DIGESTS.values() for v in arm.values()))

    def test_nested_module_extraction(self):
        a=FakeBelief(); b=FakeScorer()
        self.assertEqual(modules_in({'x':(1,{'z':a})},FakeBelief),[a])
        self.assertEqual(modules_in(['a',{'q':b}],FakeScorer),[b])
        with self.assertRaises(ValueError):
            modules_in([[[[[[[a]]]]]]],FakeBelief)

    def test_reject_bad_arm_layout(self):
        with self.assertRaises(AssertionError):
            unpack_native_trained_arms([{}],belief_type=FakeBelief,
                 scorer_type=FakeScorer,digest_fn=lambda x:'f'*64,seed=11)

    def test_reject_duplicate_model_reference(self):
        a=FakeBelief();q=FakeScorer()
        with self.assertRaises(AssertionError):
            unpack_native_trained_arms([(a,q),(a,q)],belief_type=FakeBelief,
                 scorer_type=FakeScorer,digest_fn=lambda x:EXPECTED_BELIEF_DIGESTS[11]['diagonal'],seed=11)

    def test_reject_wrong_trained_parent_digest(self):
        a=FakeBelief();b=FakeBelief();q=FakeScorer();r=FakeScorer()
        with self.assertRaises(AssertionError):
            unpack_native_trained_arms([(a,q),(b,r)],belief_type=FakeBelief,
                 scorer_type=FakeScorer,digest_fn=lambda x:'f'*64,seed=11)

    def test_unpacked_arms_order_invariant(self):
        a=FakeBelief();b=FakeBelief();q=FakeScorer();r=FakeScorer()
        hashes={id(a):EXPECTED_BELIEF_DIGESTS[11]['orthogonal'],id(b):EXPECTED_BELIEF_DIGESTS[11]['diagonal']}
        res=unpack_native_trained_arms([{'s':q,'b':a},(b,r)],belief_type=FakeBelief,
                 scorer_type=FakeScorer,digest_fn=lambda x:hashes[id(x)],seed=11)
        self.assertIs(res['diagonal']['belief'],b)
        self.assertIs(res['orthogonal']['baseline'],q)

    def test_to_public_view_exact_order(self):
        t=EvidenceTrace(((1,-1),(0,+1)))
        v=to_public_view(self.scene,t)
        self.assertIsInstance(v,PublicView)
        self.assertEqual(v.reads,((1,'B',.7,-1),(0,'A',.8,+1)))
        self.assertEqual(v.read_set,frozenset((1,0)))
        self.assertFalse(hasattr(v,'_sources'))
        self.assertFalse(hasattr(v,'true_a'))

    def test_to_public_view_reject_duplicate(self):
        with self.assertRaises(ValueError):
            to_public_view(self.scene,EvidenceTrace(((0,1),(0,-1))))

    def test_to_public_view_reject_unread_sign_outside_bound(self):
        with self.assertRaises(ValueError):
            to_public_view(self.scene,EvidenceTrace(((3,+1),)))

    def test_to_public_view_reject_mixed_cost(self):
        s=PublicScene((PublicSource('A',.7,.01),PublicSource('B',.7,.02)))
        with self.assertRaises(ValueError):to_public_view(s,EvidenceTrace())

    def test_to_public_view_reject_different_read_ceiling(self):
        s=PublicScene((PublicSource('A',.7,.01),),max_reads=2)
        with self.assertRaises(ValueError):to_public_view(s,EvidenceTrace())

    def test_native_scores_physical_mask_and_terminal(self):
        def encode(view,model):
            x=torch.zeros((16,2));x[:3,0]=torch.tensor([.2,.8,.5])
            mask=torch.zeros(16,dtype=torch.bool)
            mask[:3]=torch.tensor([True,False,True])
            return x,mask,.3,0
        policy=NativeScoredPolicy(None,FakeScorer(),encode,None,None,None,'post_guard')
        scored=policy.score(self.scene,EvidenceTrace(((1,1),)))
        self.assertEqual(scored.exit_action,'EXIT(UNKNOWN)')
        self.assertEqual(tuple(i for i,_ in scored.read_values),(0,2))
        self.assertAlmostEqual(scored.read_values[0][1],0.2,places=6)
        self.assertAlmostEqual(scored.read_values[1][1],0.5,places=6)

    def test_native_scores_reject_padding_read(self):
        def bad(view,model):
            x=torch.zeros(16,2); m=torch.zeros(16,dtype=torch.bool);m[4]=True
            return x,m,.3,0
        policy=NativeScoredPolicy(None,FakeScorer(),bad,None,None,None,'post_guard')
        with self.assertRaises(AssertionError):policy.score(self.scene,EvidenceTrace())

    def test_native_scores_reject_hidden_invalid_terminal(self):
        def bad(view,model):
            x=torch.zeros(16,2);m=torch.zeros(16,dtype=torch.bool);m[:3]=True
            return x,m,.3,2
        policy=NativeScoredPolicy(None,FakeScorer(),bad,None,None,None,'post_guard')
        with self.assertRaises(AssertionError):policy.score(self.scene,EvidenceTrace())

    def test_native_scores_reject_illegal_terminal_support(self):
        def bad(view,model):
            x=torch.zeros(16,2);m=torch.zeros(16,dtype=torch.bool);m[:3]=True
            return x,m,.9,1
        policy=NativeScoredPolicy(None,FakeScorer(),bad,None,None,None,'post_guard')
        with self.assertRaises(ValueError):policy.score(self.scene,EvidenceTrace())


    def test_reconstruct_authentic_trainer_invocations_with_mocks(self):
        a=FakeBelief();b=FakeBelief();q=FakeScorer();r=FakeScorer()
        labels={id(a):EXPECTED_BELIEF_DIGESTS[11]['diagonal'],
                id(b):EXPECTED_BELIEF_DIGESTS[11]['orthogonal']}
        calls=[]
        def r20j_train(*,seed,updates,belief_steps,require_parent_hash,report):
            calls.append(('r20j',seed,updates,belief_steps,require_parent_hash,report))
            return ([{'belief':a,'scorer':q}, (b,r)], {'parent':'frozen'})
        def r20l_train(seed,belief,mask_actions,mask_targets,updates,report):
            calls.append(('r20l',seed,id(belief),mask_actions,mask_targets,updates,report))
            return FakeScorer()
        parent={
          'r20j_experiment':SimpleNamespace(train=r20j_train),
          'r20c_core':SimpleNamespace(RecurrentBelief=FakeBelief),
          'r20j_policy':SimpleNamespace(ReadScorer=FakeScorer),
          'r20c_experiment':SimpleNamespace(digest=lambda b:labels[id(b)]),
          'r20l_consistent':SimpleNamespace(learn_one=r20l_train)}
        trained=reconstruct_seed(parent,seed=11,updates=600,belief_steps=1200,report=False)
        self.assertEqual(len(calls),5)
        self.assertEqual(calls[0],('r20j',11,600,1200,True,False))
        self.assertEqual([(x[3],x[4]) for x in calls[1:]],[(False,True),(True,True),(False,True),(True,True)])
        self.assertIs(trained['diagonal']['belief'],a)
        self.assertEqual(set(trained['orthogonal']),{'belief','baseline','target_only','both_masked','r20c_digest'})

    def test_reject_training_budget_or_seed_drift(self):
        for kwargs in ({'seed':12},{'updates':599},{'belief_steps':1199}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                reconstruct_seed({},**kwargs)

    def test_native_selector_modes_restricted(self):
        with self.assertRaises(ValueError):
            NativeScoredPolicy(None,None,None,None,None,None,'oracle')

if __name__=='__main__':unittest.main()
