import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from src.native_parent_bridge import (PINS, verify_seam, source_map,
    pinned_parent, tensor_digest, check_observed_event, manual_replay,
    public_view, q_extract, PublicView)

class FakeBelief(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head=torch.nn.Linear(3,1,bias=False)
        with torch.no_grad():self.head.weight.copy_(torch.tensor([[1.,2.,3.]]))
    def step(self,h,x):return torch.tanh(h+x)

class FakeScene:
    def __init__(self):
        self.public=(('A',0.9),('B',0.8))
        self.reads=[]
        self.cost=0.045
        self.read_set=set()
        self.n=2
    def read(self,idx):
        self.read_set.add(idx)
        row=(idx,self.public[idx][0],self.public[idx][1],+1)
        self.reads.append(row)
        return row[1:]
    def public_snapshot(self):return self.public,tuple(self.reads),self.cost

class FakeScorer(torch.nn.Module):
    def forward(self,x):return x.sum(-1)

class Tests(unittest.TestCase):
    def test_known_authority_pins(self):
        self.assertEqual(len(PINS),8)
        self.assertEqual(PINS['frozen_src/r20j_policy.py'],
            'b98b5f5d363dd99db85805aebc77ccdf1c1581476dba3989f9a2375cfa2dcc9b')
    def test_absent_parent_rejected(self):
        with self.assertRaises(Exception):verify_seam('/does/not/exist.zip')
        with self.assertRaises(Exception):source_map('/does/not/exist.zip')
    def test_tampered_parent_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'authority.zip'
            path.write_bytes(b'fake archive')
            with self.assertRaises(ValueError):verify_seam(str(path))
    def test_nonvolatile_workspace_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):
                with pinned_parent('/does/not/exist.zip',workspace=t):pass
    def test_model_digest_detects_mutation(self):
        m=FakeBelief()
        prev=tensor_digest(m)
        self.assertEqual(prev,tensor_digest(m))
        with torch.no_grad():m.head.weight[0,0]+=0.1
        self.assertNotEqual(prev,tensor_digest(m))
    def test_valid_observation(self):
        s=FakeScene()
        self.assertEqual(check_observed_event(s,1,s.read(1)),(1,'B',0.8,+1))
    def test_observation_invalid(self):
        s=FakeScene()
        for raw in ((1,2),('N',0.8,0),('A',float('nan'),1),('A',2.0,1)):
            with self.subTest(raw=raw),self.assertRaises((TypeError,ValueError)):
                check_observed_event(s,0,raw)
    def test_chronological_replay_explicitly_orders(self):
        model=FakeBelief()
        def inp(role,p,sgn,k):return torch.tensor([[1. if role=='A' else -1.,float(p),float(k)]])
        a=((0,'A',.9,1),(1,'B',.8,-1))
        b=tuple(reversed(a))
        h1,_=manual_replay(model,a,inp)
        h2,_=manual_replay(model,b,inp)
        self.assertFalse(torch.allclose(h1,h2))
    def test_public_view_no_private_fields(self):
        s=FakeScene()
        s.read(0)
        p=public_view(s)
        self.assertIsInstance(p,PublicView)
        self.assertEqual(p.public_snapshot(),s.public_snapshot())
        self.assertEqual(p.read_set,frozenset({0}))
        self.assertFalse(hasattr(p,'_sources'))
        self.assertFalse(hasattr(p,'true_a'))
        self.assertFalse(hasattr(p,'true_b'))
    def test_public_view_detects_inconsistent_read_set(self):
        s=FakeScene();s.read(1);s.read_set.clear()
        with self.assertRaises(ValueError):public_view(s)
    def test_score_extract(self):
        import torch
        def enc(s,b):
            return torch.ones((2,3)),torch.tensor([True,False]),0.3,0
        f,mask,q,t,choice=q_extract(FakeScene(),None,FakeScorer(),enc)
        self.assertEqual(q.tolist(),[3.,3.]);self.assertEqual(t,0.3)
    def test_invalid_score_mask_rejected(self):
        def enc(s,b):return torch.ones((2,3)),torch.tensor([1,0]),0.3,0
        with self.assertRaises(AssertionError):q_extract(FakeScene(),None,FakeScorer(),enc)

if __name__=='__main__':unittest.main()
