"""Clean unified GROUND4 relational pilot. No historical model, hooks or weights.
Bounded evidence is passed by the caller; HARP owns retrieval, not this module.
"""
import torch
from torch import nn
from torch.nn import functional as F
from elpis_tower.config import Geometry
from elpis_tower.components.ersa import Block, State
from elpis_tower.components.substrate import Dense
from elpis_tower.components.ersa.kernel import delta_step, read_cells
from elpis_tower.components.hqr.core.attention import retrieve_message
from elpis_tower.components.hqr.core.transition import project_address

class ReasoningState(State):
    """Sequence-local APRA execution context, not a second model or token cursor."""
    def __init__(self,m,batch=1):
        super().__init__(m,batch);self.relational_address=None;self.query_anchor=None;self.expected_observation=None
    def nbytes(self):
        return super().nbytes()+sum(t.numel()*t.element_size() for t in (self.relational_address,self.query_anchor,self.expected_observation) if t is not None)

class UnifiedTower(nn.Module):
    def __init__(self,g=Geometry(dim=64,layers=2,heads=2,key=16,value=16,conv=3,local_width=128,expert_width=128,chunk=32),rank=16):
        super().__init__();self.g=g;self.rank=rank
        self.embed=nn.Embedding(g.vocab,g.dim)
        self.blocks=nn.ModuleList(Block(g) for _ in range(g.layers))
        self.refine_norm=nn.RMSNorm(g.dim);self.final_norm=nn.RMSNorm(g.dim)
        self.substrate=Dense(g.dim,2*g.expert_width)
        # Shared byte embeddings, one page projection for the entire evidence bank.
        self.page_down=nn.Linear(g.dim,rank,bias=False)
        self.page_net=nn.Sequential(nn.Linear(34*rank,128),nn.SiLU(),nn.Linear(128,10*rank))
        self.initial_q=nn.Linear(g.dim,rank,bias=False)
        self.read_q=nn.Linear(g.dim,rank,bias=False)
        self.bridge=nn.Parameter(torch.eye(rank))
        self.to_z=nn.Linear(rank,g.dim,bias=False)
        self.read_key=nn.Linear(g.dim,g.heads*g.key,bias=False)
        self.cell_to_q=nn.Linear(g.heads*g.value,rank,bias=False)
        self.write_key=nn.Linear(rank,g.heads*g.key,bias=False)
        self.write_value=nn.Linear(rank,g.heads*g.value,bias=False)
        self.write_gate=nn.Linear(rank,g.heads)
        # Use the same recurrence initialization convention as canonical Tower.
        with torch.no_grad():
            self.embed.weight.normal_(0., .1)
            for b in self.blocks:
                m=b.ersa;m.gates.bias.view(m.heads,-1)[:,0]=-1.5;m.og.bias.fill_(2.)
                if m.conv is not None:m.conv.weight[:,0,-1].add_(1.)
        self.prediction_to_z=nn.Linear(g.dim,g.dim,bias=False)
    def forecast(self,logits):
        # Forecast in the same learned embedding space, over the complete byte vocabulary.
        return logits.softmax(-1) @ self.embed.weight
    def prediction_context(self,z,forecast,observed,mode):
        if mode=='CELL':return z
        e=F.normalize(forecast,dim=-1,eps=1e-6)*self.g.dim**.5
        if mode=='FORECAST':feature=e
        elif mode in ('ERROR','SCALAR'):
            o=F.normalize(self.embed(observed),dim=-1,eps=1e-6)*self.g.dim**.5
            feature=(o-e).square()*.5
            if mode=='SCALAR':feature=feature.mean(-1,keepdim=True).expand_as(feature)
        else:raise ValueError('prediction context mode')
        return z+self.prediction_to_z(feature)
    def new_state(self,batch):return ReasoningState(self,batch)
    def encode(self,x,s):
        if x.ndim!=2 or x.shape[0]!=s.batch or not 0<x.shape[1]<=self.g.chunk:raise ValueError('external sequence geometry')
        z=self.embed(x);cells=[];tails=[]
        for b,c,t in zip(self.blocks,s.cells,s.tails):
            z,c,t=b(z,c,t);cells.append(c);tails.append(t)
        s.cells=cells;s.tails=tails;s.position+=x.shape[1];return z
    def readout(self,z):return F.linear(self.final_norm(z+self.substrate(self.refine_norm(z))),self.embed.weight)
    def enroll(self,pages,valid):
        if pages.ndim!=3 or pages.shape[-1]!=34 or valid.shape!=pages.shape or valid.dtype!=torch.bool or not 1<=pages.shape[1]<=32:raise ValueError('HARP evidence geometry')
        if not bool(valid[:,:,2:].all()):raise ValueError('partial pages unsupported in this pilot')
        v=self.page_down(self.embed(pages.masked_fill(~valid,258))).masked_fill(~valid[...,None],0)
        d,k,v=self.page_net(v.flatten(-2)).split((2*self.rank,4*self.rank,4*self.rank),dim=-1)
        shape=pages.shape[:2];r=self.rank
        return F.normalize(d.reshape(*shape,2,r),dim=-1),k.reshape(*shape,4,r),v.reshape(*shape,4,r)
    def reason(self,z,s,bank,hops,*,write=True,feedback=True,transition=True,commit=True,enroll_state=False,carry_address=None,query_anchor=None,return_address=False,diagnostic_path=None,initial_z=None,diagnostic_first=None):
        if not 1<=hops<=64:raise ValueError('hop bound')
        d,k,v=bank;g=self.g;b=len(z);r=self.rank
        # Stationary base conditional query, as in historical B1. Cell feedback is a new bounded residual.
        qz=z if query_anchor is None else query_anchor
        base_q=self.read_q(qz);a=F.normalize(self.initial_q(z if initial_z is None else initial_z),dim=-1);cell=s.cells[-1]
        rk=F.normalize(self.read_key(qz).reshape(b,g.heads,g.key),dim=-1)
        if enroll_state:
            a=F.normalize(self.cell_to_q(read_cells(cell,rk).flatten(1)),dim=-1)
        if carry_address is not None:
            if carry_address.shape!=(b,r):raise ValueError('relational address geometry')
            a=carry_address
        if diagnostic_path is not None and (torch.is_grad_enabled() or diagnostic_path.shape!=(b,hops)):
            raise ValueError('oracle routing is inference-only and must match hop geometry')
        if diagnostic_first is not None and (torch.is_grad_enabled() or diagnostic_first.shape!=(b,) or diagnostic_path is not None):
            raise ValueError("first-hop oracle is inference-only and exclusive")
        scores=[]
        for i in range(hops):
            # Read prior ERSA state. No synthetic tokens or convolution shift.
            f=self.cell_to_q(read_cells(cell,rk).flatten(1))
            corr=.25*torch.tanh(f) if feedback else torch.zeros_like(f)
            address=F.normalize(a+corr,dim=-1)
            score=12*torch.einsum('br,bnpr->bnp',address,d).amax(-1);scores.append(score)
            alpha=(torch.einsum('br,bntr->bnt',base_q+corr,k)*r**-.5).softmax(-1)
            messages=retrieve_message(alpha,v)
            weights=score.softmax(-1) if diagnostic_path is None else F.one_hot(diagnostic_path[:,i],num_classes=d.shape[1]).to(score.dtype)
            if diagnostic_first is not None and i==0:
                weights=F.one_hot(diagnostic_first,num_classes=d.shape[1]).to(score.dtype)
            msg=torch.einsum('bn,bnr->br',weights,messages)
            if write:
                wk=F.normalize(self.write_key(msg).reshape(b,g.heads,g.key),dim=-1)
                wv=torch.tanh(self.write_value(msg)).reshape(b,g.heads,g.value)
                w=.25*self.write_gate(msg).sigmoid()
                cell=delta_step(cell,wk,wv,retain=torch.ones_like(w),erase=w,write=w)
            if transition:a=project_address(msg,self.bridge)
        if write and commit:s.cells[-1]=cell
        # Native tied readout; no copy distribution or historical LM.
        out=(self.readout(z+self.to_z(msg)),torch.stack(scores,1),cell)
        return (*out,a) if return_address else out
    def forward(self,active,pages,valid,hops,*,write=True,feedback=True,transition=True):
        s=self.new_state(len(active));z=self.encode(active,s)[:,-1];bank=self.enroll(pages,valid)
        logits,scores,_=self.reason(z,s,bank,hops,write=write,feedback=feedback,transition=transition)
        return logits,scores,s
