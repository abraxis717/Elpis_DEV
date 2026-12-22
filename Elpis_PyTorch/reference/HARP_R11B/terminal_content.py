"""R8C: bounded scalar refinement of frozen learned prefix keys.
No raw-byte selector. Every split comparison and full-page dot product is charged.
Primary path retained via PathHARP, supplementary branches charged.
"""
import time, torch
from torch.nn import functional as F
from path_content import PathHARP
from backend import need, sha, digest
from reentry import Result, Evidence

class TerminalHARP(PathHARP):
    # First coordinate of the frozen learned normalized address representation.
    # Not a raw byte hash, learned head, or additional fitted codebook.
    coord=0
    def __init__(self,capacity,centers,depth=8):
        super().__init__(capacity,centers,depth)
        self.register_buffer('scalar',torch.zeros(self.n,dtype=torch.float32),persistent=False)
        self.register_buffer('boundary',torch.zeros(self.n,dtype=torch.float64),persistent=False)
        self.stats.update(terminal_splits=0,terminal_sorts=0,prefix_skips=0,prefix_encodes=0)

    def _sort_bucket(self,b):
        n=int(self.counts[b]);p=self.post(b)
        if n>1:
            # Canonical ties by physical slot. All sorting occurs in publication, never query.
            a=p[:n].clone().sort().values
            a=a[torch.argsort(self.scalar[a],stable=True)]
            p[:n]=a;self.slot[a]=torch.arange(n,device=p.device)
            self.boundary[a[1:]]=(self.scalar[a[:-1]].double()+self.scalar[a[1:]].double())*.5
            self.boundary[a[0]]=0.
            self.stats['terminal_sorts']+=1
        elif n==1:self.boundary[p[0]]=0.

    def _parents(self,ids):
        start=self.v.watermark
        # First affected page may already contain the entire prefix. No route change
        # when only its suffix changes. Tags are published by inherited ring before here.
        if len(ids) and start%32>=self.prefix and int(self.tags[ids[0]])==start//32 and int(self.membership[ids[0]])>=0:
            ids=ids[1:];self.stats['prefix_skips']+=1
        if not len(ids):return
        dest=[]
        for j in range(0,len(ids),4096):
            chunk=ids[j:j+4096];keys=self.routing_keys(chunk);self.scalar[chunk]=keys[:,self.coord];dest.append(self.assign(keys))
        dest=torch.cat(dest);self.stats['prefix_encodes']+=len(ids);self.stats['assign_scores']+=len(ids)*self.depth*4
        old=self.membership[ids];touched=set(dest.tolist())|set(old[old>=0].tolist());changed=old!=dest;ids=ids[changed];old=old[changed];dest=dest[changed]
        if len(ids)==1:
            i=int(ids[0]);b=int(old[0]);d=int(dest[0])
            if b>=0:self._remove_one(i,b)
            self._insert(d,ids)
        elif len(ids)>1:
            for b in old[old>=0].unique().tolist():
                rem=ids[old==b];n=int(self.counts[b]);p=self.post(b);keep=p[:n][~torch.isin(p[:n],rem)];m=len(keep);need(n-m==len(rem),'bulk removal count');p[:m]=keep;p[m:n]=-1;self.slot[keep]=torch.arange(m,device=ids.device);self.membership[rem]=-1;self.slot[rem]=-1;self.counts[b]=m;self._change_occ(b,m-n);self.stats['posting_removes']+=n-m;self._shrink(b)
            order=torch.argsort(dest,stable=True);ds=dest[order];ii=ids[order];bs,ns=torch.unique_consecutive(ds,return_counts=True);a=0
            for b,n in zip(bs.tolist(),ns.tolist()):self._insert(b,ii[a:a+n]);a+=n
        for b in sorted(touched):self._sort_bucket(b)

    @torch.no_grad()
    def audit(self):
        a=super().audit();ids=torch.where(self.valid(0))[0];maxerr=0.
        for j in range(0,len(ids),4096):
            z=ids[j:j+4096];err=float((self.scalar[z]-self.routing_keys(z)[:,self.coord]).abs().max());maxerr=max(maxerr,err)
        need(maxerr<=2e-6,'cached scalar mismatch')
        for b in torch.where(self.counts>1)[0].tolist():
            p=self.post(b)[:int(self.counts[b])];s=self.scalar[p];need(bool((s[1:]>=s[:-1]).all()),'terminal sortedness');need(bool(((s[1:]>s[:-1])|(p[1:]>p[:-1])).all()),'terminal tie order');need(torch.equal(self.boundary[p[1:]],(s[:-1].double()+s[1:].double())*.5),'terminal thresholds')
        a['scalar_max_abs_error']=maxerr;return a

    def shortlist(self,b,budget,key):
        count=int(self.counts[b]);p=self.post(b);lo=0;hi=count;needle=float(key[self.coord]);probes=0
        # All comparison thresholds are materialized during publication. Every
        # query comparison consumes one locator/node budget unit. Leave at least
        # one full-page score; never silently exceed the budget.
        while hi-lo>budget-probes:
            if probes+2>budget:return p[:0],probes
            mid=(lo+hi)//2;threshold=float(self.boundary[p[mid]])
            if needle<=threshold:hi=mid
            else:lo=mid
            probes+=1;self.stats['terminal_splits']+=1
        return p[lo:hi],probes

def make_terminal(cap,base,centers,depth=8):
    h=TerminalHARP(cap,centers,depth).eval();own=h.state_dict();need(set(own)-set(base)=={'codebook'},'checkpoint keys');own.update(base);h.load_state_dict(own,strict=True);return h.requires_grad_(False)
