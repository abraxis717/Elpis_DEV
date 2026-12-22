"""Bounded segmented causal COCONUT evaluation. No live authority or model mutation."""
import math
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from original_science import need
import diagnostic as diag
from coexist import mixed_forward
from retained import Slots, prepare, append, TOL

class Incremental:
    def __init__(self,model,w,proj,context):
        c=model.config; self.cap=min(1024,context,c.max_seq_len)
        need(c.n_embd==768 and c.n_head>0 and c.n_embd%c.n_head==0 and self.cap>0,'geometry')
        need(not model.training and all(not p.requires_grad and p.dtype==torch.float32 for p in model.parameters()),'frozen fp32 model')
        need(w.shape==(6,768) and proj.shape==(8,768) and w.dtype==proj.dtype==torch.float32 and w.device==proj.device==next(model.parameters()).device,'projection geometry')
        self.model=model;self.w=w;self.proj=proj;self.versions=(w._version,proj._version);self.params=tuple((p,p._version) for p in model.parameters())
        self.kv=torch.zeros((len(model.blocks),2,c.n_head,self.cap,c.n_embd//c.n_head),device=w.device,dtype=w.dtype)
        self.last=torch.zeros(768,device=w.device,dtype=w.dtype);self.boundary=torch.zeros_like(self.last)
        self.prefix=();self.lp=();self.key=None;self.n=0;self.closed=False
    def clear(self):
        self.kv.zero_();self.last.zero_();self.boundary.zero_();self.prefix=();self.lp=();self.key=None;self.n=0
    def close(self):
        self.clear();self.closed=True
    def segment(self,ids,start,end,edit=None):
        need(start==self.n and start<end<=self.cap,'segment bounds')
        m=self.model;t=end-start;d=m.config.n_embd
        pos=torch.arange(start,end,device=ids.device).unsqueeze(0)
        x=m._encode_inputs(ids[:,start:end],position_ids=pos)
        if edit is not None:x[0,0]=edit
        # Absolute-position mask: is_causal=True would be incorrect for a nonzero offset.
        blocked=torch.arange(end,device=ids.device)[None,:]>pos[0,:,None]
        mask=torch.zeros((1,1,t,end),device=ids.device,dtype=x.dtype).masked_fill(blocked[None,None],float('-inf'))
        for i,b in enumerate(m.blocks):
            a=b.attn;q,k,v=a.c_attn(b.ln_1(x)).chunk(3,dim=-1)
            q,k,v=(u.view(1,t,a.num_heads,a.head_dim).transpose(1,2) for u in (q,k,v))
            self.kv[i,0,:,start:end,:].copy_(k[0]);self.kv[i,1,:,start:end,:].copy_(v[0])
            with sdpa_kernel(SDPBackend.MATH):
                y=F.scaled_dot_product_attention(q,self.kv[i,0,:,:end,:].unsqueeze(0),self.kv[i,1,:,:end,:].unsqueeze(0),attn_mask=mask,scale=1/math.sqrt(a.head_dim))
            x=x+a.c_proj(y.transpose(1,2).contiguous().view(1,t,d));x=x+b.mlp(b.ln_2(x))
        self.last.copy_(m.ln_f(x)[0,-1]);self.n=end
    @torch.no_grad()
    def forward(self,b,coords,sem,authority):
        need(not self.closed,'closed cache');need(not self.model.training and self.versions==(self.w._version,self.proj._version) and all(p._version==v and not p.requires_grad for p,v in self.params),'frozen state changed')
        n=int(b['seq_lengths'][0]);ids=b['input_ids'][:,:n];mask=b['attention_mask'][:,:n];lp=tuple(b['latent_positions'][0].tolist());ap=int(b['answer_position'][0]);need(ids.shape==(1,n) and mask.shape==ids.shape and 0<n<=self.cap and ap==n-1 and len(lp)==4 and 0<lp[0]<lp[1]<lp[2]<lp[3]<ap and bool((mask==1).all()),'cache geometry')
        need(len(coords)==6 and all(math.isfinite(x) and abs(x)<=1 for x in coords) and sem in (None,1,2,3),'coordinate geometry');need(isinstance(authority,tuple) and len(authority)==3 and all(isinstance(x,int) and 0<=x<2**64 for x in authority),'diagnostic lineage geometry')
        prefix=tuple(ids[0].tolist());key=(tuple(coords),sem,authority)
        if not self.n:reason='cold'
        elif self.lp!=lp or len(prefix)<len(self.prefix) or prefix[:len(self.prefix)]!=self.prefix:self.clear();reason='prefix_reset'
        elif self.key!=key:
            self.kv[:,:,:,lp[2]:,:].zero_();self.n=lp[2];self.last.copy_(self.boundary);reason='conditioning_reset'
        else:reason='hit'
        start=self.n;calls=0
        try:
            if self.n==0:self.segment(ids,0,lp[0]);calls+=1
            for j,pos in enumerate(lp):
                if pos<self.n:continue
                need(pos==self.n,'latent boundary');z=self.last.clone()
                if j==2:
                    self.boundary.copy_(z)
                    d=torch.tensor([coords],device=ids.device,dtype=torch.float32)@self.w/(6**.5);d=d/d.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt().clamp_min(1.)
                    if sem is None:v=.25*z.float().square().mean().clamp_min(1e-12).sqrt()*d[0]
                    else:
                        p=torch.zeros(8,device=ids.device);p[sem-1]=4096;sd=F.normalize(p@self.proj,dim=-1,eps=1e-12)*math.sqrt(768);v=z.float().square().mean().sqrt()*(.25*d[0]+.5*sd)
                    z=z+v.to(z.dtype)
                self.segment(ids,pos,lp[j+1] if j<3 else n,z);calls+=1
            if self.n<n:self.segment(ids,self.n,n);calls+=1
            need(self.n==n,'incomplete prefix');logits=self.model.lm_head(self.last.unsqueeze(0))
            need(bool(torch.isfinite(logits).all()),'nonfinite cache');self.prefix=prefix;self.lp=lp;self.key=key
            return logits,dict(reason=reason,n=n,lp=lp,retained_rows=start,query_rows=n-start,segments=calls,kv_bytes=self.kv.numel()*self.kv.element_size(),boundary_bytes=2*768*4,cap=self.cap,layers=len(self.model.blocks))
        except BaseException:
            self.close();raise

@torch.no_grad()
def panel(model,chain,builder,tok,context,w,proj,rows,device):
    out=[];need(len(rows)>=8,'capture rows');zero=(0.,)*6
    for i in range(8):
        a=tuple(rows[i]['coords'][0]);c=next(tuple(r['coords'][0]) for r in rows if tuple(r['coords'][0])!=a);q=diag.QUESTIONS[i%3];sem=i%3+1
        b=prepare(builder,tok,context,q,device);cache=Incremental(model,w,proj,context);old=Slots(model,chain,w,proj,context);trace=[]
        schedule=[(a,sem,(1,1,1),'cold'),(a,None,(1,1,0),'conditioning_reset'),(a,None,(1,1,0),'hit'),(c,None,(2,2,0),'conditioning_reset'),(c,None,(3,3,0),'conditioning_reset'),(zero,None,(0,0,0),'conditioning_reset'),(zero,None,(0,0,0),'hit')]+[(zero,None,(0,0,0),'hit')]*8
        try:
            for k,(v,s,key,reason) in enumerate(schedule+[(zero,None,(0,0,0),'prefix_reset')]):
                if reason=='prefix_reset':
                    b={**b,'input_ids':b['input_ids'].clone()};b['input_ids'][0,0]=(int(b['input_ids'][0,0])+1)%tok.base_vocab_size
                got,meta=cache.forward(b,v,s,key);e0,em=old.forward(b,v,s,key)
                ref=mixed_forward(model,chain,b,v,w,proj,s)[0] if s else diag.forward(model,chain,b,torch.tensor([v],device=device),w,.25)
                err=float((got-ref).abs().max());err0=float((got-e0).abs().max());t=int(ref.argmax());g=int(got.argmax());need(meta['reason']==reason==em['reason'] and err<=TOL and err0<=TOL and g==t==int(e0.argmax()),'incremental parity '+str((i,k,meta,err,err0,t,g)))
                trace.append(dict(step=k,**meta,error=err,e0_error=err0,e0_passes=em['passes'],reference_argmax=t,cached_argmax=g,e0_argmax=int(e0.argmax()),semantic=s,authority=key,coords=v))
                if k<len(schedule)-1:
                    u=t if 0<=t<tok.base_vocab_size and t!=tok.eos_token_id else 1
                    trace[-1]['append_token']=u;trace[-1]['append_override']=u!=t;b=append(b,u)
        finally:cache.close();old.close()
        need(cache.n==0 and cache.key is None and not cache.prefix and not bool(cache.kv.any()) and not bool(cache.last.any()) and not bool(cache.boundary.any()),'cache disposal')
        try:cache.forward(b,zero,None,(0,0,0))
        except RuntimeError as e:need(str(e)=='closed cache','closed reason')
        else:raise RuntimeError('closed cache accepted')
        out.append(dict(session=i,case=rows[i]['case'],trace=trace,closed_rejected=True,cleared=True))
    return out
