"""Live identity keyed variant of qualified E0 Slots; owner validates admissions."""
import torch, math, json, struct
from torch.nn import functional as F
from original_science import need
import diagnostic as diag
from coexist import build_batch, mixed_forward
CAP=1024
TOL=0.002

class Slots:
    def __init__(self,model,chain,w,proj,context):
        need(not model.training and all(not p.requires_grad for p in model.parameters()),'frozen model required')
        need(tuple(w.shape)==(6,768) and tuple(proj.shape)==(8,768) and w.dtype==proj.dtype==torch.float32,'projection geometry')
        self.model=model;self.chain=chain;self.w=w;self.proj=proj;self.cap=min(CAP,context)
        self.versions=(w._version,proj._version);self.params=tuple((p,p._version) for p in model.parameters());self.slots=torch.zeros((4,768),device=w.device,dtype=w.dtype)
        self.prefix=();self.lp=();self.key=None;self.count=0;self.closed=False
    def clear(self):
        self.slots.zero_();self.prefix=();self.lp=();self.key=None;self.count=0
    def close(self):
        self.clear();self.closed=True
    @torch.no_grad()
    def forward(self,b,coords,sem,authority):
        need(not self.closed,'closed cache');need(not self.model.training and self.versions==(self.w._version,self.proj._version) and all(p._version==v and not p.requires_grad for p,v in self.params),'frozen state changed')
        n=int(b['seq_lengths'][0]);ids=b['input_ids'][:,:n];mask=b['attention_mask'][:,:n];lp=tuple(b['latent_positions'][0].tolist());ap=int(b['answer_position'][0]);need(ids.shape==(1,n) and mask.shape==ids.shape and 0<n<=self.cap and ap==n-1 and len(lp)==4 and 0<lp[0]<lp[1]<lp[2]<lp[3]<ap and bool((mask==1).all()),'cache geometry')
        need(len(coords)==6 and all(math.isfinite(x) and abs(x)<=1 for x in coords) and sem in (None,1,2,3),'coordinate geometry');need(isinstance(authority,tuple) and len(authority)==3 and all(isinstance(x,str) and len(x)<=2048 for x in authority),'live lineage geometry')
        prefix=tuple(ids[0].tolist());key=(tuple(coords),sem,authority);reason='hit'
        if self.count==0:reason='cold'
        elif self.lp!=lp or len(prefix)<len(self.prefix) or prefix[:len(self.prefix)]!=self.prefix:self.clear();reason='prefix_reset'
        elif self.key!=key:self.slots[2:].zero_();self.count=min(2,self.count);reason='conditioning_reset'
        reused=self.count;am=self.chain._build_v5_attention_mask(1,n,attention_mask=mask,device=ids.device);x=self.model._encode_inputs(ids,attention_mask=mask)
        need(x.dtype==self.slots.dtype,'cache dtype')
        for j in range(reused):x[0,lp[j]]=self.slots[j]
        for j in range(reused,4):
            h=self.chain._forward_blocks(self.model,x,am);z=h[0,lp[j]-1]
            if j==2:
                d=torch.tensor([coords],device=ids.device,dtype=torch.float32)@self.w/(6**.5);d=d/d.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt().clamp_min(1.)
                if sem is None:v=.25*z.float().square().mean().clamp_min(1e-12).sqrt()*d[0]
                else:
                    p=torch.zeros(8,device=ids.device);p[sem-1]=4096;sd=F.normalize(p@self.proj,dim=-1,eps=1e-12)*math.sqrt(768);v=z.float().square().mean().sqrt()*(.25*d[0]+.5*sd)
                z=z+v.to(z.dtype)
            self.slots[j].copy_(z);x=x.clone();x[0,lp[j]]=z;x=x*mask.unsqueeze(-1)
        hidden=self.chain._forward_blocks(self.model,x,am);logits=self.model.lm_head(hidden)[0,ap,:].unsqueeze(0)
        need(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(self.slots).all()),'nonfinite cache');self.count=4;self.prefix=prefix;self.lp=lp;self.key=key
        return logits,dict(reason=reason,reused=reused,passes=5-reused,slot_bytes=self.slots.numel()*self.slots.element_size())


def live_key(f,sem,ticket):
    # Full typed fields, including absent-domain revisions; no truncated hash or synthetic counters.
    a=[]
    for d,k in enumerate(f.lineage,1):
        a.append(struct.pack('<10Q',int(f.protocol.base.epoch),int(f.revision[d]),int(bool(f.availability&(1<<d))),int(k.epoch),int(k.id),int(k.origin),int(k.revision),int(k.ttl),int(k.byte_origin),int(k.domain)).hex())
    a.append(json.dumps(ticket,separators=(',',':'),ensure_ascii=True) if sem is not None else '')
    return tuple(a)
