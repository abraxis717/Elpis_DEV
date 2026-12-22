"""Bounded intra-prompt causal slot reuse; offline replay, not an admission authority."""
import torch, math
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
        need(len(coords)==6 and all(math.isfinite(x) and abs(x)<=1 for x in coords) and sem in (None,1,2,3),'coordinate geometry');need(isinstance(authority,tuple) and len(authority)==3 and all(isinstance(x,int) and 0<=x<2**64 for x in authority),'diagnostic lineage geometry')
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

def append(b,t):
    return {**b,'input_ids':torch.cat((b['input_ids'],torch.tensor([[t]],device=b['input_ids'].device)),dim=1),'attention_mask':torch.cat((b['attention_mask'],torch.ones((1,1),device=b['attention_mask'].device,dtype=b['attention_mask'].dtype)),dim=1),'seq_lengths':b['seq_lengths']+1,'answer_position':b['answer_position']+1}

def prepare(builder,tok,context,q,device):
    b=build_batch(builder,tok,context,q,device);n=int(b['seq_lengths'][0]);return {**b,'input_ids':b['input_ids'][:,:n],'attention_mask':b['attention_mask'][:,:n]}

@torch.no_grad()
def panel(model,chain,builder,tok,context,w,proj,rows,device):
    # Captures already evaluated in A2, not fresh science. Explicit synthetic lineage tags.
    out=[];need(len(rows)>=8,'capture rows');zero=(0.,)*6
    for i in range(8):
        a=tuple(rows[i]['coords'][0]);c=next(tuple(r['coords'][0]) for r in rows if tuple(r['coords'][0])!=a);q=diag.QUESTIONS[i%3];sem=i%3+1
        # First forward may contain controlled carrier value; next call removes it.
        b=prepare(builder,tok,context,q,device);cache=Slots(model,chain,w,proj,context);trace=[]
        schedule=[(a,sem,(1,1,1),'cold'),(a,None,(1,1,0),'conditioning_reset'),(a,None,(1,1,0),'hit'),(c,None,(2,2,0),'conditioning_reset'),(c,None,(3,3,0),'conditioning_reset'),(zero,None,(0,0,0),'conditioning_reset'),(zero,None,(0,0,0),'hit')]
        try:
            for k,(v,s,key,reason) in enumerate(schedule):
                got,meta=cache.forward(b,v,s,key);ref=mixed_forward(model,chain,b,v,w,proj,s)[0] if s else diag.forward(model,chain,b,torch.tensor([v],device=device),w,.25)
                err=float((got-ref).abs().max());t=int(ref.argmax());g=int(got.argmax());need(meta['reason']==reason and err<=TOL and g==t,'causal reuse parity '+str((i,k,meta,err,t,g)))
                trace.append(dict(step=k,**meta,error=err,reference_argmax=t,cached_argmax=g,semantic=s,authority=key,coords=v))
                if k<len(schedule)-1:
                    # No filtering to a lower rank: terminal/special output cannot become a committed token.
                    # Offline parity still appends a declared ordinary probe token if argmax is special.
                    u=t if 0<=t<tok.base_vocab_size and t!=tok.eos_token_id else 1
                    trace[-1]['append_token']=u;trace[-1]['append_override']=u!=t;b=append(b,u)
            # Change an earlier token with same shape: old cache must never be reused.
            b2={**b,'input_ids':b['input_ids'].clone()};b2['input_ids'][0,0]=(int(b2['input_ids'][0,0])+1)%tok.base_vocab_size
            got,meta=cache.forward(b2,zero,None,(0,0,0));ref=diag.forward(model,chain,b2,torch.tensor([zero],device=device),w,.25);err=float((got-ref).abs().max());need(meta['reason']=='prefix_reset' and meta['reused']==0 and err<=TOL and int(got.argmax())==int(ref.argmax()),'prefix reset parity');trace.append(dict(step=7,**meta,error=err,reference_argmax=int(ref.argmax()),cached_argmax=int(got.argmax()),semantic=None,authority=(0,0,0),coords=zero))
        finally:cache.close()
        need(cache.count==0 and cache.key is None and not cache.prefix and not bool(cache.slots.any()),'cache disposal')
        try:cache.forward(b,zero,None,(0,0,0))
        except RuntimeError as e:need(str(e)=='closed cache','closed reason')
        else:raise RuntimeError('closed cache accepted')
        out.append(dict(session=i,case=rows[i]['case'],trace=trace,closed_rejected=True,cleared=True))
    return out
