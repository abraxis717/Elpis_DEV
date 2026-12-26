"""R8C: primary-path retention and bounded learned scalar locator refinement.
No raw cue search, no scripted address, no uncharged descriptor comparisons.
"""
import time
import torch
from torch.nn import functional as F
from prefix_content import PrefixHARP
from backend import need,sha,digest
from reentry import Result,Evidence

class PathHARP(PrefixHARP):
    def __init__(self,capacity,centers,depth=8):
        super().__init__(capacity,centers,depth)
        self.stats.update(prefix_skips=0,locator_scores=0)
    def changed_prefix(self,ids):
        start=self.v.watermark
        if self.started and start%32>=self.prefix:
            stable=(self.tags[ids]==start//32)&(self.membership[ids]>=0)
            self.stats['prefix_skips']+=int(stable.sum())
            return ids[~stable]
        return ids
    def _parents(self,ids):
        ids=self.changed_prefix(ids)
        if len(ids):super()._parents(ids)
    def shortlist(self,b,budget,key):
        # Primary bucket first, no arbitrary equal quota that discards its candidates.
        k=min(int(self.counts[b]),budget)
        return self.post(b)[:k],0
    @torch.no_grad()
    def query_carrier(self,q,c,mode='cue',beam_width=4):
        self._live();v=self.v;self.stats['queries']+=1;n=pages=beam=0;t=time.perf_counter()
        self.last_work={'centroids':0,'leaves':0,'locator':0,'buckets':0,'partial_buckets':0};self.last_probe_buckets=();self.last_probe_ids=None;self.last_primary=None
        def result(status,e=None):return Result(status,q.serial,v,n,pages,beam,e)
        def expired():return (time.perf_counter()-t)*1000>=q.remaining_ms
        if q.view!=v:return result('REVOKED')
        if not self.started:return result('MISS')
        if q.remaining_pages<1 or q.remaining_bytes<q.length or q.remaining_injection<512 or not 0<q.length<=32 or q.remaining_ms<=0 or q.remaining_nodes<1:return result('BUDGET')
        if not self.carrier_valid(c):return result('REVOKED')
        need(mode=='cue' and 1<=beam_width<=4,'cue only, beam limit');key=c.key.reshape(-1);idx=torch.zeros(1,dtype=torch.long,device=key.device);ar=torch.arange(4,device=key.device);primary=0
        for l,off in enumerate(self.offset):
            child=(idx[:,None]*4+ar).flatten();child=child[self.occupancy[off+child]>0]
            if not len(child):return result('MISS')
            if n+len(child)+4*(self.depth-l-1)+1>q.remaining_nodes or expired():return result('BUDGET')
            scores=self.codebook[off+child]@key;n+=len(child);self.stats['centroid_scores']+=len(child);self.stats['scored_nodes']+=len(child);self.last_work['centroids']+=len(child)
            p=torch.where(child//4==primary)[0];need(len(p)>0,'primary lost');primary=int(child[p[scores[p].argmax()]])
            remaining=self.depth-l-1;future=max(1,(q.remaining_nodes-n-1-4*max(0,remaining-1))//4) if remaining else beam_width
            w=min(beam_width,len(child),future);other=torch.argsort(scores,descending=True,stable=True);other=child[other];other=other[other!=primary][:w-1];idx=torch.cat((child.new_tensor([primary]),other));beam=max(beam,w)
        self.last_primary=primary;bs=idx.tolist();self.last_probe_buckets=tuple(bs);selected=[]
        for b in bs:
            remaining=q.remaining_nodes-n-sum(len(a) for a in selected)
            if remaining<=0 or expired():break
            a,probes=self.shortlist(b,remaining,key);need(0<=probes<=remaining and len(a)+probes<=remaining,'locator budget');n+=probes;self.last_work['locator']+=probes;self.stats['locator_scores']+=probes;self.stats['scored_nodes']+=probes
            if len(a):selected.append(a);self.last_work['buckets']+=1;self.last_work['partial_buckets']+=int(len(a)<int(self.counts[b]))
        if not selected or expired():return result('BUDGET')
        ids=torch.cat(selected);self.last_probe_ids=ids;n+=len(ids);self.stats['leaf_scores']+=len(ids);self.stats['scored_nodes']+=len(ids);self.last_work['leaves']=len(ids);scores=F.normalize(self.bank(0)[ids],dim=-1,eps=1e-8)@key;best=scores.max();i=int(ids[scores==best].min());a=int(self.tags[i])*32;b=min(a+32,v.watermark)
        if expired():return result('BUDGET')
        pages=1;self.stats['read_pages']+=1;pair=self.read_exact(a,b)
        if pair is None:return result('EVICTED')
        data,ids=pair;sid=int(ids[-1]);j=len(data)-1
        while j>0 and int(ids[j-1])==sid:j-=1
        a=b-min(q.length,len(data)-j);payload=data[a-(b-len(data)):];code=self.encode_evidence(torch.tensor([list(payload)],device=key.device)).float().cpu().contiguous();e=Evidence(self._source(sid),v.revision,a,b,'generated' if sid==-1 else 'external',payload,sha(payload),code,digest(code))
        return result('BUDGET') if expired() else result('FOUND',e)

class LocatorHARP(PathHARP):
    """Ordered postings by a scalar of the learned prefix key, not raw bytes.
    Binary probes are charged independently from final full-page scores.
    Approximate/perturbed cues have no exact-address guarantee.
    """
    def __init__(self,capacity,centers,depth=8):
        super().__init__(capacity,centers,depth)
        self.register_buffer('locator',torch.zeros(self.n),persistent=False)
        # Fixed normalized direction, deterministic, no target/held-out fitting.
        g=torch.Generator().manual_seed(6121801);self.register_buffer('locator_direction',F.normalize(torch.randn(32,generator=g),dim=0),persistent=False)
    def _insert(self,b,ids):
        super()._insert(b,ids);n=int(self.counts[b]);p=self.post(b);a=p[:n].clone();a=a[torch.argsort(self.locator[a],stable=True)];p[:n]=a;self.slot[a]=torch.arange(n,device=a.device)
    def _remove_one(self,i,b):
        p=self.post(b);n=int(self.counts[b]);j=int(self.slot[i]);need(0<=j<n and int(p[j])==i,'locator membership corruption');a=p[j+1:n].clone();p[j:n-1]=a;self.slot[a]=torch.arange(j,n-1,device=p.device);p[n-1]=-1;self.membership[i]=-1;self.slot[i]=-1;self.counts[b]-=1;self._change_occ(b,-1);self.stats['posting_removes']+=1;self._shrink(b)
    def _parents(self,ids):
        ids=self.changed_prefix(ids)
        if not len(ids):return
        dest=[];values=[]
        for j in range(0,len(ids),4096):
            k=self.routing_keys(ids[j:j+4096]);dest.append(self.assign(k));values.append((k*self.locator_direction).sum(-1))
        dest=torch.cat(dest);values=torch.cat(values);self.stats['assign_scores']+=len(ids)*self.depth*4;old=self.membership[ids];changed=(old!=dest)|(self.locator[ids]!=values);ids=ids[changed];old=old[changed];dest=dest[changed];values=values[changed]
        if not len(ids):return
        if len(ids)==1:
            i=int(ids[0]);b=int(old[0]);d=int(dest[0]);
            if b>=0:self._remove_one(i,b)
            self.locator[ids]=values;self._insert(d,ids);return
        for b in old[old>=0].unique().tolist():
            rem=ids[old==b];n=int(self.counts[b]);p=self.post(b);keep=p[:n][~torch.isin(p[:n],rem)];m=len(keep);need(n-m==len(rem),'bulk removal count');p[:m]=keep;p[m:n]=-1;self.slot[keep]=torch.arange(m,device=ids.device);self.membership[rem]=-1;self.slot[rem]=-1;self.counts[b]=m;self._change_occ(b,m-n);self.stats['posting_removes']+=n-m;self._shrink(b)
        self.locator[ids]=values;order=torch.argsort(dest,stable=True);ds=dest[order];ii=ids[order];bs,ns=torch.unique_consecutive(ds,return_counts=True);a=0
        for b,n in zip(bs.tolist(),ns.tolist()):self._insert(b,ii[a:a+n]);a+=n
    def shortlist(self,b,budget,key):
        count=int(self.counts[b]);p=self.post(b)
        if count<=budget:return p[:count],0
        if budget<=1:return p[:budget],0
        target=float((key*self.locator_direction).sum());lo=0;hi=count;probes=0;best=None;distance=float('inf')
        # Leave at least one score for complete-page relevance. Every compared
        # scalar is charged, including repeated descriptor reads if any.
        while lo<hi and probes<budget-1:
            m=(lo+hi)//2;v=float(self.locator[p[m]]);probes+=1;d=abs(v-target)
            if d<distance:best=m;distance=d
            if d<=2e-6:break
            if v<target:lo=m+1
            else:hi=m
        need(best is not None,'locator probe');k=min(count,budget-probes);start=max(0,min(best-k//2,count-k));return p[start:start+k],probes
    @torch.no_grad()
    def audit(self):
        out=super().audit();ids=torch.where(self.valid(0))[0]
        vals=torch.cat([(self.routing_keys(ids[j:j+4096])*self.locator_direction).sum(-1) for j in range(0,len(ids),4096)]) if len(ids) else self.locator[ids]
        need(torch.allclose(self.locator[ids],vals,atol=2e-6,rtol=2e-6),'locator scalar audit')
        for b in torch.where(self.counts>0)[0].tolist():
            a=self.locator[self.post(b)[:int(self.counts[b])]];need(bool((a[1:]>=a[:-1]).all()),'ordered postings audit')
        return out

def make_path(cap,base,centers,depth=8):return make_variant(PathHARP,cap,base,centers,depth)
def make_locator(cap,base,centers,depth=8):return make_variant(LocatorHARP,cap,base,centers,depth)
def make_variant(cls,cap,base,centers,depth):
    h=cls(cap,centers,depth).eval();own=h.state_dict();need(set(own)-set(base)=={'codebook'},'checkpoint keys');own.update(base);h.load_state_dict(own,strict=True);return h.requires_grad_(False)
