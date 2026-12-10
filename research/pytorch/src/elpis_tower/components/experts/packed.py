import torch
from torch import nn
from torch.nn import functional as F
from elpis_tower.config import need

class PackedBank(nn.Module):
    """One tensor registration per matrix bank, selected experts only.
    Hybrid uses expert zero plus the best routed expert; sparse uses top two.
    The multi-position path groups selected rows, never gathers all weights per row.
    """
    def __init__(self,d,h,n,hybrid=False,*,initialize=True):
        super().__init__();need(n>=2,'expert count');self.n=n;self.d=d;self.h=h;self.hybrid=hybrid
        self.up=nn.Parameter(torch.empty(n,2*h,d));self.down=nn.Parameter(torch.empty(n,d,h));self.router=nn.Linear(d,n,bias=False)
        self.grouped_dispatch=False;self.sparse_training=False;self.leaves={};self.aux=[];self.counts=None;self.factors={}
        if initialize:self.reset_parameters()
    @torch.no_grad()
    def reset_parameters(self):
        self.up.normal_(0.,.02);self.down.normal_(0.,.02);self.router.weight.normal_(0.,.02)
    def enable_sparse_training(self):
        need(not self.leaves and self.up.grad is None and self.down.grad is None,'unsafe sparse activation')
        self.up.requires_grad_(False);self.down.requires_grad_(False);self.sparse_training=True
    def begin(self):
        need(self.sparse_training and not self.leaves and not self.aux,'sparse boundary')
        self.counts=None
    def release(self):
        self.leaves.clear();self.aux.clear();self.counts=None
    def grads(self):
        return [p for pair in self.leaves.values() for p in pair if p.grad is not None]
    def selection(self,x):
        scores=self.router(x)
        sparse=self.sparse_training and torch.is_grad_enabled()
        if sparse:scores=scores.float()
        if self.hybrid:
            j=scores[:,1:].argmax(-1,keepdim=True)+1;ids=torch.cat((torch.zeros_like(j),j),-1);val=scores.gather(-1,ids)
        else:val,ids=scores.topk(2,dim=-1,sorted=True)
        if sparse:
            if self.hybrid:
                prob=scores[:,1:].softmax(-1);counts=torch.bincount(j.flatten()-1,minlength=self.n-1)
                self.aux.append((self.n-1)*(prob.mean(0)*(counts.float()/len(j))).sum())
            else:
                counts=torch.bincount(ids.flatten(),minlength=self.n)
                self.aux.append(self.n*(scores.softmax(-1).mean(0)*(counts.float()/ids.numel())).sum())
            total=torch.bincount(ids.flatten(),minlength=self.n)
            self.counts=total if self.counts is None else self.counts+total
        return ids,val.softmax(-1).to(x.dtype) if sparse else val.softmax(-1)
    def expert(self,x,i):
        if self.sparse_training and torch.is_grad_enabled():
            if i not in self.leaves:self.leaves[i]=(self.up[i].detach().requires_grad_(),self.down[i].detach().requires_grad_())
            a,b=self.leaves[i]
        else:a,b=self.up[i],self.down[i]
        g,u=F.linear(x,a).chunk(2,-1);return F.linear(F.silu(g)*u,b)
    def forward(self,x):
        shape=x.shape;x=x.reshape(-1,self.d);ids,p=self.selection(x)
        if x.shape[0]==1:
            i,j=ids[0].tolist();y=p[0,0]*self.expert(x,i)+p[0,1]*self.expert(x,j)
        else:
            y=torch.zeros_like(x)
            if not self.grouped_dispatch:
                for i in ids.unique().tolist():
                    row,slot=(ids==i).nonzero(as_tuple=True);part=self.expert(x.index_select(0,row),i)*p[row,slot,None];y=y.index_add(0,row,part.to(x.dtype) if self.sparse_training else part)
                return y.reshape(shape)
            # Opt-in until full-device performance is established. Group once rather than
            # materialize a dynamic nonzero result per expert.
            flat=ids.reshape(-1); order=torch.argsort(flat,stable=True)
            counts=torch.zeros(self.n,device=flat.device,dtype=torch.long)
            counts.scatter_add_(0,flat,torch.ones_like(flat))
            at=0
            for i,n in enumerate(counts.tolist()):
                if not n:continue
                pos=order[at:at+n];at+=n
                row=pos//2;slot=pos%2
                part=self.expert(x.index_select(0,row),i)*p[row,slot,None]
                y=y.index_add(0,row,part.to(x.dtype) if self.sparse_training else part)
        return y.reshape(shape)
    @torch.no_grad()
    def update(self,lr,clip):
        # Per-expert factored RMS second moment, no dense Adam state, no full-bank gradient.
        for i,pair in self.leaves.items():
            for k,p in enumerate(pair):
                if p.grad is None:continue
                g=p.grad.float()*clip;key=(i,k)
                if key not in self.factors:self.factors[key]=(torch.zeros_like(g[:,0]),torch.zeros_like(g[0,:]),0)
                r,c,n=self.factors[key];n+=1;beta=1-n**(-.8)
                sq=g.square().add_(1e-30);r.mul_(beta).add_(sq.mean(1),alpha=1-beta);c.mul_(beta).add_(sq.mean(0),alpha=1-beta)
                u=g*(r/r.mean().clamp_min(1e-30)).clamp_min(1e-30).rsqrt()[:,None]*c.clamp_min(1e-30).rsqrt()[None,:]
                u.div_(u.square().mean().sqrt().clamp_min(1.));p.mul_(1-lr*.01).add_(u,alpha=-lr)
                self.factors[key]=(r,c,n)
        self.release()

