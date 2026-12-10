"""GROUND4 adaptation of native HQR/APRA arithmetic. No donor LM, no PLE.
Serial bounded candidate provider; native record encoder and reader; hard path,
straight-through surrogate over the same candidates for no-oracle training.
Not old native APRA executor parity, semantic retrieval, or learned stopping.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from elpis_tower.interfaces.model_config import ModelConfig
from elpis_tower.components.evidence import CausalBlockEncoder, EvidenceConfig, EvidenceHead
from elpis_tower.components.proof_kernel import ProofKernel
from elpis_tower.config import MAX_REASONING_HOPS

from elpis_tower.interfaces.candidates import Candidates, PAGE, LIMIT, OVERLAP

@dataclass(frozen=True)
class StopPolicy:
    """Explicit inference-only experimental policy; not a truth or proof gate."""
    min_hops: int=1
    threshold: float=0.9
    def __post_init__(self):
        if type(self.min_hops) is not int or not 1<=self.min_hops<=MAX_REASONING_HOPS or type(self.threshold) not in (int,float) or not 0.5<self.threshold<=1.0:
            raise ValueError('invalid stopping policy')
    def stops(self,logits,depth):
        if logits.shape!=(2,) or not bool(torch.isfinite(logits).all()):raise ValueError('invalid stopping logits')
        return depth>=self.min_hops and float(logits.float().softmax(-1)[1])>=self.threshold

class Interpretation(nn.Module):
    def __init__(self,dim,vocab,dtype=torch.float32,device=None):
        super().__init__()
        # Native CausalBlockEncoder is a bounded evidence encoder, not a second LM.
        width=32 if dim>=32 else dim
        if width%2 or width<8:raise ValueError('encoder width')
        m=ModelConfig(vocab_size=vocab,d_model=dim,n_layers=1,n_heads=1,max_seq_len=64,ffn_hidden=round(8*width/3))
        e=EvidenceConfig(block=PAGE,capacity=1048576,overlap=OVERLAP,per_block=4,key_dim=16,encoder_dim=width,encoder_heads=1,encoder_layers=1,fine_dim=16,read_heads=1,read_head_dim=16,coarse_top=LIMIT,evidence=1,fine_top=1)
        self.encoder=CausalBlockEncoder(m,e,dtype)
        self.head=EvidenceHead(m,e,dtype)
        # Native local_bias belongs to joint local+historical block reranking, absent here.
        self.head.local_bias.requires_grad_(False)
        self.correction=nn.Linear(width,16,bias=False,dtype=dtype)
        self.bridge=nn.Parameter(torch.eye(16,dtype=dtype,device=device))
        # Provisional interpretation outputs. No untrained score grants proof or stops execution.
        self.support=nn.Linear(dim,3,dtype=dtype) # unknown, support, contradiction
        self.stop=nn.Linear(dim,2,dtype=dtype) # continue, stop
        self.proof=ProofKernel()
        self.dim=dim;self.vocab=vocab

    @torch.no_grad()
    def reset_from_seed(self,seed):
        gen=torch.Generator(device=self.bridge.device).manual_seed(seed)
        for name,p in self.named_parameters():
            if name=='bridge':p.copy_(torch.eye(16,device=p.device,dtype=p.dtype));continue
            if name.startswith('head.') and name.split('.')[-1] in ('coarse_scale','coarse_recency','fine_scale','coarse_weight','sup_threshold','sup_sharpness','sup_weight','local_bias','select_scale','null','fine_position','key_position','key_rank'):continue
            if name.endswith('norm.weight'):p.fill_(1.)
            elif name.endswith('.bias') or name.endswith('delta.weight') or name=='encoder.position':p.zero_()
            else:p.normal_(0.,.02,generator=gen)
        self.head.sup_threshold.fill_(2.);self.head.sup_weight.fill_(-3.)

    def _hop(self,z,address,embedding,c,position,soft,prior=None):
        from elpis_tower.components.hqr.core import conditional_attention, retrieve_message, project_address
        n=c.starts.numel();h=self.head
        states=self.encoder(embedding(c.tokens),c.tokens,c.valid)[None]
        desc=h.describe(states)
        # Native coarse arithmetic. Position is an absolute upper bound, not a label.
        coarse=h.coarse_score(h.match(address,desc), (position-(c.starts+PAGE))[None,None,:])[0,0]
        fk=h.fine_keys(states)[0]
        fq=h.fine_q(z)[0,0]
        token_scores=(fk*fq).sum(-1)*(h.fine_scale.exp()*fq.shape[-1]**-.5)
        local=torch.logsumexp(token_scores,dim=-1)-math.log(PAGE)
        strength=torch.sigmoid(h.sup_sharpness.exp()*(local-h.sup_threshold))
        newer=c.starts[None,:]>c.starts[:,None]
        superseded=(newer*strength[None,:]).amax(-1)
        score=local+h.coarse_weight*coarse-F.softplus(h.sup_weight)*superseded
        if prior is not None:
            if prior.shape!=score.shape:raise ValueError("address prior geometry")
            score=score+prior.to(score.dtype)
        pick=int(score.detach().argmax())
        # Actual G1 HQR conditional attention and bridge arithmetic. Correction is applied once.
        chosen=states if soft else states[:,pick:pick+1]
        count=chosen.shape[1]
        base_k,v=h.read_keys(chosen)
        q=h.q(z)[:,0]
        delta=self.correction(chosen[...,1:,:])
        alpha=conditional_attention(chosen[...,1:,:],base_k,q,lambda _:delta)
        messages=retrieve_message(alpha,v)[0]
        rk=base_k+delta
        # Native null-aware read. Frozen execution reads only the selected block.
        rows=torch.zeros(count,1,1,dtype=torch.long,device=z.device)
        ok=torch.ones_like(rows,dtype=torch.bool)
        out,w=h.read(z.expand(count,1,-1),rk[0,:,None],v[0,:,None],rows,ok[...,None].expand(count,1,1,PAGE),ok,z.new_zeros(count,1,1),torch.ones_like(rows))
        if soft:
            p=score.softmax(-1);hard=F.one_hot(torch.tensor(pick,device=p.device),n).to(p.dtype)
            mix=p+(hard-p).detach()
            msg=(mix[:,None]*messages).sum(0,keepdim=True)
            read=(mix[:,None]*out[:,0]).sum(0)[None,None]
        else:
            msg=messages;read=out
        z=z+read
        next_address=project_address(msg,self.bridge)[:,None,:]
        return z,next_address,pick,dict(candidate_ids=c.starts,coarse_logits=coarse,path_logits=score,span_weights=w[pick if soft else 0,0,0],support_logits=self.support(z)[0,0],stop_logits=self.stop(z)[0,0])

    def forward(self,z,embedding,provider,position,*,hops=4,soft=False,control=None,stop_policy=None):
        if z.shape!=(1,1,self.dim) or type(position)!=int or type(hops)!=int or not 1<=hops<=MAX_REASONING_HOPS:raise ValueError('serial query/hop geometry')
        if soft!=torch.is_grad_enabled():raise ValueError('explicit soft gradient mode or frozen hard mode required')
        if control is not None and soft:raise ValueError("verification control is frozen only")
        if stop_policy is not None and (not isinstance(stop_policy,StopPolicy) or soft or self.training or stop_policy.min_hops>hops):raise ValueError('invalid inference stopping policy')
        address=self.head.coarse_query(z);visited=[];trace=[];seed=None;committed=False;learned=False
        for _ in range(hops):
            latent=getattr(provider,"latent_aware",False)
            c=(provider(seed,tuple(visited),z,address) if latent else provider(seed,tuple(visited))).to(z.device).check(position,self.vocab)
            if latent and any(int(at) in visited for at in c.starts.tolist()):raise ValueError("provider revisited address")
            c=c.without(visited)
            if not c.starts.numel():break
            z,address,pick,step=self._hop(z,address,embedding,c,position,soft,provider.prior if latent else None)
            if latent:step.update(provider.semantic_trace)
            at=int(c.starts[pick]);visited.append(at)
            # Proposal seed consists of owned bytes, never gold labels or expected paths.
            seed=c.tokens[pick,OVERLAP:].detach().cpu()
            trace.append(dict(step,selected=at))
            if control is not None and control(tuple(trace)):
                committed=True;break
            # A typed verification obligation takes precedence; a score never certifies evidence.
            if control is None and stop_policy is not None and stop_policy.stops(step['stop_logits'],len(trace)):
                learned=True;break
        return z,dict(path=tuple(visited),steps=trace,termination='CONTROL_STOP' if committed else ('LEARNED_STOP' if learned else ('HOP_BUDGET' if len(trace)==hops else 'CANDIDATES_EXHAUSTED')),proof_status='UNVERIFIED')

    def check_typed(self,facts,length,goal):
        # Conditional structural result ONLY; not authenticated raw-source proof.
        return self.proof(facts,length,goal)

