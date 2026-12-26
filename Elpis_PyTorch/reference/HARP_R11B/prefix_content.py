"""R8B: prefix-aligned content membership, full-page learned leaf scores.
Derived from authenticated R8A; no lexical selector, target address use or OODA ABI change.
"""
import torch
from torch.nn import functional as F
from content import ContentHARP, need

class PrefixHARP(ContentHARP):
    prefix=24
    def _append(self,x,external,initial=False):
        # Parent HARP publishes tags before invoking _parents and the view afterwards.
        self._pending_end=self.v.watermark+x.numel()
        try:return super()._append(x,external,initial)
        finally:self._pending_end=None

    def routing_keys(self,ids):
        end=getattr(self,'_pending_end',None)
        if end is None:end=self.v.watermark
        ar=torch.arange(32,device=ids.device)[None,:]
        mask=(ar<self.prefix)&(self.tags[ids,None]*32+ar<end)
        need(mask.any(1).all(),'route key has no valid bytes')
        return F.normalize(self.encode_page(self.raw.view(-1,32)[ids],mask),dim=-1,eps=1e-8)

    def _parents(self,ids):
        # Called after leaf re-encoding by inherited ring transaction. No physical ancestors.
        dest=[]
        for j in range(0,len(ids),4096):dest.append(self.assign(self.routing_keys(ids[j:j+4096])))
        dest=torch.cat(dest);self.stats['assign_scores']+=len(ids)*self.depth*4;old=self.membership[ids];changed=old!=dest;ids=ids[changed];old=old[changed];dest=dest[changed]
        if len(ids)==0:return
        if len(ids)==1:
            i=int(ids[0]);b=int(old[0]);d=int(dest[0]);
            if b>=0:self._remove_one(i,b)
            self._insert(d,ids);return
        # For a bulk append, only affected buckets are compacted, then touched pages inserted.
        for b in old[old>=0].unique().tolist():
            rem=ids[old==b];n=int(self.counts[b]);p=self.post(b);keep=p[:n][~torch.isin(p[:n],rem)];m=len(keep);need(n-m==len(rem),'bulk removal count');p[:m]=keep;p[m:n]=-1;self.slot[keep]=torch.arange(m,device=ids.device);self.membership[rem]=-1;self.slot[rem]=-1;self.counts[b]=m;self._change_occ(b,m-n);self.stats['posting_removes']+=n-m;self._shrink(b)
        order=torch.argsort(dest,stable=True);ds=dest[order];ii=ids[order];bs,ns=torch.unique_consecutive(ds,return_counts=True);a=0
        for b,n in zip(bs.tolist(),ns.tolist()):self._insert(b,ii[a:a+n]);a+=n
    @torch.no_grad()
    def audit(self):
        # Offline independent membership and occupancy audit; never called from query.
        valid=self.valid(0);ids=torch.where(valid)[0];seen=torch.zeros(self.n,dtype=torch.int32,device=ids.device);counts=self.counts;need(int(counts.sum())==len(ids),'live count');need(bool((self.membership[~valid]==-1).all()),'inactive membership')
        for b in torch.where(counts>0)[0].tolist():
            n=int(counts[b]);p=self.post(b);a=p[:n];need(bool((a>=0).all()) and bool((a<self.n).all()),'posting range');need(bool((self.membership[a]==b).all()) and torch.equal(self.slot[a],torch.arange(n,device=a.device)),'posting backpointer');need(bool((p[n:]==-1).all()),'inactive posting residue');seen.index_add_(0,a,torch.ones_like(a,dtype=torch.int32))
        need(all(len(self.post(b))==0 for b in torch.where(counts==0)[0].tolist()),'empty posting allocation');need(sum(len(self.post(b)) for b in range(self.k))<=4*len(ids)+4*self.k,'posting allocation bound');need(torch.equal(seen,valid.int()),'one live membership');need(torch.equal(self.membership[ids],torch.cat([self.assign(self.routing_keys(ids[j:j+4096])) for j in range(0,len(ids),4096)]) if len(ids) else self.membership[ids]),'independent assignment');
        for l,off in enumerate(self.offset):
            s=4**(l+1);need(torch.equal(self.occupancy[off:off+s],counts.reshape(s,-1).sum(1)),'ancestor occupancy')
        return {'live_pages':len(ids),'nonempty_buckets':int((counts>0).sum()),'max_bucket':int(counts.max()),'p50_nonempty_bucket':float(counts[counts>0].float().median()) if len(ids) else 0,'allocated_posting_slots':sum(len(self.post(i)) for i in range(self.k))}

def make_prefix(cap,base,centers,depth=6):
    h=PrefixHARP(cap,centers,depth).eval();own=h.state_dict();need(set(own)-set(base)=={'codebook'},'checkpoint keys');own.update(base);h.load_state_dict(own,strict=True);return h.requires_grad_(False)
