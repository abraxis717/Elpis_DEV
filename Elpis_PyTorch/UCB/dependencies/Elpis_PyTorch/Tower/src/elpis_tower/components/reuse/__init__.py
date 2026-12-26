"""Opt-in bounded residual carry; never a proof, learned stop, or full-hop equivalence."""
from dataclasses import dataclass
import torch
from elpis_tower.interfaces.snapshot_contract import QUERY

@dataclass(frozen=True)
class ReusePolicy:
    stride: int=4
    def __post_init__(self):
        if type(self.stride) is not int or not 1<=self.stride<=16:raise ValueError('reuse stride must be 1..16')
    def refresh(self,age,byte):
        return age>=self.stride-1 or byte in (10,13) or byte>=256

def typed_query(query):
    v=query.flatten().tolist()
    return all(0<=i<=127 for i in v) and QUERY.fullmatch(bytes(v)) is not None

class ReasoningCarry:
    def __init__(self,delta,path,position,authority):
        self.delta=delta;self.path=tuple(path);self.position=position;self.authority=authority;self.age=0
        self.version=delta._version
    def predict(self,m,z):
        if self.delta._version!=self.version or self.delta.shape!=z.shape or self.delta.device!=z.device:raise RuntimeError('STALE_REASONING_CARRY')
        y=m.readout(z+self.delta);self.age+=1
        return y,dict(path=(),steps=[],termination='REUSED_LATENT',proof_status='UNVERIFIED',commitment=dict(status='UNVERIFIED_REUSED_LATENT',emission=None),reuse_source_path=self.path,reuse_source_position=self.position,reuse_age=self.age)
