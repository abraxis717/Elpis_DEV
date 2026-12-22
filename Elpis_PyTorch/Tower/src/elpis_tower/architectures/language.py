"""Shared language subgraph extracted verbatim from canonical R4.
Standalone language-only composition is not an evidence-capable Tower.
"""
import torch
from torch import nn
from elpis_tower.config import Geometry, SubstrateSpec, need
from elpis_tower.components.embeddings import TokenEmbedding
from elpis_tower.components.heads import TiedReadout
from elpis_tower.components.ersa import Block, State
from elpis_tower.components.substrate import Dense, PackedBank

class LanguagePath:
    @torch.no_grad()
    def initialize(self,seed):
        gen=torch.Generator(device=self.embed.weight.device).manual_seed(seed)
        for name,p in self.named_parameters():
            if name.endswith('norm.weight'):p.fill_(1.)
            elif name.endswith('.bias'):p.zero_()
            else:p.normal_(0.,.02,generator=gen)
        for b in self.blocks:
            m=b.ersa;m.gates.bias.view(m.heads,-1)[:,0]=-1.5;m.og.bias.fill_(2.)
            if m.conv is not None:m.conv.weight[:,0,-1].add_(1.)

    def new_state(self,batch=1):return State(self,batch)

    def encode(self,x,s):
        need(x.ndim==2 and x.dtype==torch.long and x.shape[0]==s.batch and 0<x.shape[1]<=self.g.chunk,'input geometry');need(0<=int(x.min()) and int(x.max())<self.g.vocab,'range')
        z=self.embed(x);cells=[];tails=[]
        for b,c,t in zip(self.blocks,s.cells,s.tails):
            z,c,t=b(z,c,t);cells.append(c);tails.append(t)
        # In training the recurrent state carries the graph. In inference retain fixed buffers.
        if torch.is_grad_enabled():s.cells=cells;s.tails=tails
        else:
            for a,b in zip(s.cells,cells):a.copy_(b)
            for a,b in zip(s.tails,tails):
                if a is not None:a.copy_(b)
        s.position+=x.shape[1];return z

    def readout(self,z):
        # APRA is the evidence recurrence; do not add two generic refinements on top.
        z=z+self.substrate(self.refine_norm(z))
        return self.output_head(self.final_norm(z),self.embed)

def _validate(g, spec):
    if not isinstance(g, Geometry) or not isinstance(spec, SubstrateSpec):
        raise TypeError('Geometry and SubstrateSpec required')
    for key in ('dim','layers','heads','key','value','conv','local_width','vocab','chunk'):
        v = getattr(g,key)
        if type(v) is not int or v < (0 if key == 'conv' else 1):
            raise ValueError('invalid geometry: '+key)


def language_parameter_plan(g, spec):
    """Metadata-only count; no APRA, HQR, HARP or address parameters."""
    _validate(g, spec)
    with torch.device('meta'):
        blocks = nn.ModuleList(Block(g) for _ in range(g.layers))
    counts = dict(embed=g.vocab*g.dim,
                  blocks=sum(p.numel() for p in blocks.parameters()),
                  refine_norm=g.dim, final_norm=g.dim,
                  substrate=3*g.dim*spec.width if spec.mode=='DENSE' else spec.experts*(3*g.dim*spec.width+g.dim),
                  output_head=0)
    counts['total']=sum(counts.values())
    counts['trainable']=counts['total']-sum(p.numel() for p in blocks.parameters() if not p.requires_grad)
    return counts


class LanguageTower(LanguagePath, nn.Module):
    """Independent ERSA + dense/routed readout reference; no evidence recurrence."""
    def __init__(self, g, *, substrate, max_parameters, seed=40001):
        super().__init__()
        plan=language_parameter_plan(g,substrate)
        if type(max_parameters) is not int or max_parameters<plan['total']:
            raise ValueError('whole-model budget exceeded')
        self.g=g; self.mode=substrate.mode
        self.embed=TokenEmbedding(g.vocab,g.dim)
        self.blocks=nn.ModuleList(Block(g) for _ in range(g.layers))
        self.refine_norm=nn.RMSNorm(g.dim,eps=1e-6)
        self.final_norm=nn.RMSNorm(g.dim,eps=1e-6)
        self.substrate=(Dense(g.dim,substrate.width) if substrate.mode=='DENSE' else
                        PackedBank(g.dim,substrate.width,substrate.experts,substrate.mode=='HYBRID',initialize=False))
        self.initialize(seed)
        self.output_head=TiedReadout()
        if self.parameter_counts()!=plan:raise RuntimeError('parameter plan mismatch')

    def parameter_counts(self):
        counts={name:sum(p.numel() for p in module.parameters()) for name,module in self.named_children()}
        counts['total']=sum(p.numel() for p in self.parameters())
        counts['trainable']=sum(p.numel() for p in self.parameters() if p.requires_grad)
        return counts

    def forward(self,x,s,*,language_only=True):
        need(language_only,'standalone language path has no evidence objective')
        return self.readout(self.encode(x,s))
