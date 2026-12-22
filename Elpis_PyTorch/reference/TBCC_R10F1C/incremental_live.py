"""E2-derived segmented COCONUT evaluation for live keys only. Owner validates admissions."""
import math
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from original_science import need
import diagnostic as diag
from coexist import mixed_forward
from live_slots import TOL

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
        try:return self._forward(b,coords,sem,authority)
        except BaseException:
            self.close();raise
    @torch.no_grad()
    def _forward(self,b,coords,sem,authority):
        need(not self.closed,'closed cache');need(not self.model.training and self.versions==(self.w._version,self.proj._version) and all(p._version==v and not p.requires_grad for p,v in self.params),'frozen state changed')
        n=int(b['seq_lengths'][0]);ids=b['input_ids'][:,:n];mask=b['attention_mask'][:,:n];lp=tuple(b['latent_positions'][0].tolist());ap=int(b['answer_position'][0]);need(ids.shape==(1,n) and mask.shape==ids.shape and 0<n<=self.cap and ap==n-1 and len(lp)==4 and 0<lp[0]<lp[1]<lp[2]<lp[3]<ap and bool((mask==1).all()),'cache geometry')
        need(len(coords)==6 and all(math.isfinite(x) and abs(x)<=1 for x in coords) and sem in (None,1,2,3),'coordinate geometry');need(isinstance(authority,tuple) and len(authority)==3 and all(isinstance(x,str) and len(x)<=2048 for x in authority) and all(len(x)==160 and all(c in '0123456789abcdef' for c in x) for x in authority[:2]) and bool(authority[2])==(sem is not None),'live lineage geometry')
        prefix=tuple(ids[0].tolist());key=(tuple(coords),sem,authority)
        if not self.n:reason='cold'
        elif self.lp!=lp or len(prefix)<len(self.prefix) or prefix[:len(self.prefix)]!=self.prefix:self.clear();reason='prefix_reset'
        elif self.key!=key:
            self.kv[:,:,:,lp[2]:,:].zero_();need(not bool(self.kv[:,:,:,lp[2]:,:].any()),'conditioned suffix not cleared');self.n=lp[2];self.last.copy_(self.boundary);reason='conditioning_reset'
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

