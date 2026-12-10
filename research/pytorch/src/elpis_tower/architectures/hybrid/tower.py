"""One direct neural tower, independent initialization, no legacy tower inheritance."""
import torch
from torch import nn
from torch.nn import functional as F
from elpis_tower.config import Geometry, need, AddressGeometry, SubstrateSpec
from elpis_tower.components.embeddings import TokenEmbedding
from elpis_tower.components.heads import TiedReadout
from elpis_tower.architectures.hybrid.budget import parameter_plan
from elpis_tower.components.ersa import Block
from elpis_tower.architectures.language import LanguagePath
from elpis_tower.components.substrate import Dense, PackedBank
from elpis_tower.components.apra import Interpretation, Candidates
from elpis_tower.components.addressing import Addressing, AddressProvider, TRAIN_MAX_PAGES, PAGE
from elpis_tower.components.harp import Index
from elpis_tower.components.exact_selection import gather_pages

class Tower(LanguagePath, nn.Module):
    def __init__(self,g,*,mode=None,target=None,substrate=None,max_parameters=None,address_geometry=None,seed=40001):
        super().__init__();self.g=g;self.target=target
        if g.vocab!=259:raise ValueError('canonical hybrid requires byte vocabulary 259')
        ag=address_geometry if address_geometry is not None else AddressGeometry()
        if substrate is not None:
            if mode is not None or target is not None:raise ValueError('explicit substrate cannot mix with legacy mode/target')
            plan=parameter_plan(g,substrate,ag)
            if max_parameters is not None and (type(max_parameters) is not int or max_parameters<plan['total']):
                raise ValueError(f"whole-model budget exceeded: {plan['total']} > {max_parameters}")
            self.mode=substrate.mode
        else:
            if max_parameters is not None:raise ValueError('whole-model budget requires explicit substrate')
            if mode not in ('DENSE_ACTIVE','DENSE_50M','SPARSE','HYBRID') or type(target) is not int or target<1:raise ValueError('legacy mode/target')
            self.mode=mode
        self.embed=TokenEmbedding(g.vocab,g.dim);self.blocks=nn.ModuleList(Block(g) for _ in range(g.layers));self.refine_norm=nn.RMSNorm(g.dim,eps=1e-6);self.final_norm=nn.RMSNorm(g.dim,eps=1e-6)
        base=sum(p.numel() for p in self.parameters());self.base_parameters=base
        if substrate is not None:
            self.substrate=Dense(g.dim,substrate.width) if substrate.mode=='DENSE' else PackedBank(g.dim,substrate.width,substrate.experts,substrate.mode=='HYBRID',initialize=False)
        elif mode=='DENSE_ACTIVE':self.substrate=Dense(g.dim,2*g.expert_width)
        elif mode=='DENSE_50M':self.substrate=Dense(g.dim,max(1,round((target-base)/(3*g.dim))))
        elif mode in ('SPARSE','HYBRID'):
            n=max(2,round((target-base)/(3*g.dim*g.expert_width+g.dim)));self.substrate=PackedBank(g.dim,g.expert_width,n,mode=='HYBRID',initialize=False)
        self.initialize(seed)
        with torch.device(self.embed.weight.device):
            self.interpretation=Interpretation(g.dim,g.vocab,self.embed.weight.dtype,self.embed.weight.device)
            self.addressing=Addressing(g.dim,ag).to(dtype=self.embed.weight.dtype)
        self.interpretation.reset_from_seed(seed+1)
        self.addressing.reset_from_seed(seed+2)
        self.output_head=TiedReadout()
        if substrate is not None and self.parameter_counts()['total']!=plan['total']:raise RuntimeError('parameter plan mismatch')

    def parameter_counts(self):
        result={name:sum(p.numel() for p in module.parameters()) for name,module in self.named_children()}
        result['total']=sum(p.numel() for p in self.parameters())
        result['trainable']=sum(p.numel() for p in self.parameters() if p.requires_grad)
        return result





    def forward(self,x,s,*,language_only=False):
        need(language_only,'explicit language-only objective or evidence_episode required; old harness not released')
        return self.readout(self.encode(x,s))

    def interpret(self,z,provider,position,*,hops=4,control=None,stop_policy=None):
        z,trace=self.refine(z,provider,position,hops=hops,control=control,stop_policy=stop_policy)
        return self.readout(z),trace

    def refine(self,z,provider,position,*,hops=4,control=None,stop_policy=None):
        return self.interpretation(z,self.embed,provider,position,hops=hops,soft=torch.is_grad_enabled(),control=control,stop_policy=stop_policy)

    def evidence_episode(self,active,candidates,*,archive_end,hops=4):
        # Bounded supplied raw prefix pages; no labels inside the forward. Caller-side losses.
        need(self.training and torch.is_grad_enabled(),'explicit training episode')
        need(active.ndim==2 and active.shape[0]==1 and 0<active.shape[1]<=256,'active episode bound')
        candidates.check(archive_end,self.g.vocab)
        s=self.new_state();z=None
        for part in active.split(self.g.chunk,1):z=self.encode(part,s)
        return self.interpret(z[:,-1:],lambda seed,visited:candidates,archive_end+active.shape[1],hops=hops)

    def address_episode(self,archive,active,*,hops=4):
        # Sole trainable archive forward authority; no duplicate implementation.
        from elpis_tower.training.objectives import forward_episode
        y,tr,_=forward_episode(self,archive,active.detach().cpu(),active[:,:0].cpu(),hops=hops)
        return y,tr[0]
