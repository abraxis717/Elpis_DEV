"""R8A: fixed fitted semantic codebook, model-owned mutable tensor postings.
One PyTorch owner; no physical moment hierarchy, external index, or raw replay.
Every scored centroid and leaf counts against remaining_nodes.
"""
import time, torch
from torch import nn
from torch.nn import functional as F
from backend import HARP,need,sha,digest
from carrier import CarrierHARP
from reentry import Result,Evidence

@torch.no_grad()
def fit_tree(x,depth=6,iterations=6):
    need(x.ndim==2 and x.shape[1]==32 and len(x)>0,'fit geometry')
    x=F.normalize(x.float(),dim=-1,eps=1e-8); groups=[x];levels=[];inertia=[]
    for l in range(depth):
        children=[];centers=[];err=0.
        for g in groups:
            if not len(g):
                # Empty training branch inherits a unit direction, deterministic.
                c=torch.zeros(4,32,device=x.device);c[:,0]=1
                centers.append(c);children.extend([g]*4);continue
            cs=[g[0]];sim=g@cs[0]
            for i in range(3):
                cs.append(g[sim.argmin()]);sim=torch.maximum(sim,g@cs[-1])
            c=torch.stack(cs)
            for it in range(iterations):
                s=g@c.T;a=s.argmax(1);sums=torch.zeros_like(c).index_add_(0,a,g);counts=torch.bincount(a,minlength=4)
                fresh=F.normalize(sums,dim=-1,eps=1e-8);c=torch.where((counts>0)[:,None],fresh,c)
            s=g@c.T;a=s.argmax(1);err+=float((1-s.gather(1,a[:,None])).sum());centers.append(c);children.extend([g[a==i] for i in range(4)])
        levels.append(torch.cat(centers));groups=children;inertia.append(err/len(x))
    return torch.cat(levels),{'depth':depth,'train_vectors':len(x),'iterations':iterations,'distortion':inertia,'training_nonempty_buckets':sum(bool(len(g)) for g in groups),'training_max_bucket':max(map(len,groups))}

class ContentHARP(CarrierHARP):
    def __init__(self,capacity,centers,depth=6):
        super().__init__(capacity);self.depth=depth;self.k=4**depth;self.offset=[(4**(i+1)-4)//3 for i in range(depth)]
        need(centers.shape==(sum(4**i for i in range(1,depth+1)),32) and torch.isfinite(centers).all(),'codebook geometry')
        # Fitted model parameter, frozen in execution. No unused physical moments retained.
        self.codebook=nn.Parameter(centers.detach().clone().float(),requires_grad=False)
        for name in ('moments','parent_live','divisors','starts'):delattr(self,name)
        self.register_buffer('membership',torch.full((self.n,),-1,dtype=torch.long),persistent=False)
        self.register_buffer('slot',torch.full((self.n,),-1,dtype=torch.long),persistent=False)
        self.register_buffer('counts',torch.zeros(self.k,dtype=torch.long),persistent=False)
        self.register_buffer('occupancy',torch.zeros(len(centers),dtype=torch.long),persistent=False)
        # Packed per-cluster postings. Only the touched cluster may grow, geometrically.
        for i in range(self.k):self.register_buffer(f'post_{i}',torch.empty(0,dtype=torch.long),persistent=False)
        self.stats.update(assign_scores=0,posting_adds=0,posting_removes=0,posting_grows=0,centroid_scores=0,leaf_scores=0)
    def post(self,i):return getattr(self,f'post_{i}')
    def _append(self,x,external,initial=False):return HARP._append(self,x,external,initial)
    def assign(self,key):
        idx=torch.zeros(len(key),dtype=torch.long,device=key.device);ar=torch.arange(4,device=key.device)
        for off in self.offset:
            c=idx[:,None]*4+ar;v=self.codebook[off+c];idx=c[(torch.arange(len(c),device=key.device),(v*key[:,None,:]).sum(-1).argmax(-1))]
        return idx
    def _change_occ(self,b,delta):
        for l,off in enumerate(self.offset):self.occupancy[off+b//(4**(self.depth-l-1))]+=delta
    def _grow(self,b,n):
        p=self.post(b)
        if n>len(p):
            size=max(n,4,2*len(p));q=torch.full((size,),-1,dtype=torch.long,device=p.device);q[:len(p)]=p;setattr(self,f'post_{b}',q);self.stats['posting_grows']+=1
    def _shrink(self,b):
        p=self.post(b);n=int(self.counts[b])
        if n==0 and len(p):setattr(self,f'post_{b}',torch.empty(0,dtype=p.dtype,device=p.device))
        elif n>0 and len(p)>max(4,4*n):
            q=torch.full((max(4,2*n),),-1,dtype=p.dtype,device=p.device);q[:n]=p[:n];setattr(self,f'post_{b}',q)
    def _insert(self,b,ids):
        n=int(self.counts[b]);m=len(ids);self._grow(b,n+m);self.post(b)[n:n+m]=ids;self.membership[ids]=b;self.slot[ids]=torch.arange(n,n+m,device=ids.device);self.counts[b]+=m;self._change_occ(b,m);self.stats['posting_adds']+=m
    def _remove_one(self,i,b):
        p=self.post(b);n=int(self.counts[b]);j=int(self.slot[i]);need(0<=j<n and int(p[j])==i,'membership corruption');last=int(p[n-1]);p[j]=last;self.slot[last]=j;p[n-1]=-1;self.membership[i]=-1;self.slot[i]=-1;self.counts[b]-=1;self._change_occ(b,-1);self.stats['posting_removes']+=1;self._shrink(b)
    def _parents(self,ids):
        # Called after leaf re-encoding by inherited ring transaction. No physical ancestors.
        dest=[]
        for j in range(0,len(ids),4096):dest.append(self.assign(F.normalize(self.bank(0)[ids[j:j+4096]],dim=-1,eps=1e-8)))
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
        need(all(len(self.post(b))==0 for b in torch.where(counts==0)[0].tolist()),'empty posting allocation');need(sum(len(self.post(b)) for b in range(self.k))<=4*len(ids)+4*self.k,'posting allocation bound');need(torch.equal(seen,valid.int()),'one live membership');need(torch.equal(self.membership[ids],self.assign(F.normalize(self.bank(0)[ids],dim=-1,eps=1e-8))),'independent assignment');
        for l,off in enumerate(self.offset):
            s=4**(l+1);need(torch.equal(self.occupancy[off:off+s],counts.reshape(s,-1).sum(1)),'ancestor occupancy')
        return {'live_pages':len(ids),'nonempty_buckets':int((counts>0).sum()),'max_bucket':int(counts.max()),'p50_nonempty_bucket':float(counts[counts>0].float().median()) if len(ids) else 0,'allocated_posting_slots':sum(len(self.post(i)) for i in range(self.k))}
    @torch.no_grad()
    def query_carrier(self,q,c,mode='cue',beam_width=4):
        self._live();v=self.v;self.stats['queries']+=1;n=pages=beam=0;t=time.perf_counter();self.last_work={'centroids':0,'leaves':0,'buckets':0,'partial_buckets':0};self.last_probe_buckets=();self.last_probe_ids=None
        def result(status,e=None):return Result(status,q.serial,v,n,pages,beam,e)
        if q.view!=v:return result('REVOKED')
        if not self.started:return result('MISS')
        if q.remaining_pages<1 or q.remaining_bytes<q.length or q.remaining_injection<512 or not 0<q.length<=32 or q.remaining_ms<=0 or q.remaining_nodes<1:return result('BUDGET')
        if not self.carrier_valid(c):return result('REVOKED')
        need(mode=='cue' and 1<=beam_width<=4,'R8A cue only, beam limit');key=c.key.reshape(-1);idx=torch.zeros(1,dtype=torch.long,device=key.device);ar=torch.arange(4,device=key.device)
        def expired():return (time.perf_counter()-t)*1000>=q.remaining_ms
        for l,off in enumerate(self.offset):
            child=(idx[:,None]*4+ar).flatten();child=child[self.occupancy[off+child]>0]
            if not len(child):return result('MISS')
            # Reserve at least one leaf score and four child scores per remaining level.
            if n+len(child)+4*(self.depth-l-1)+1>q.remaining_nodes or expired():return result('BUDGET')
            scores=self.codebook[off+child]@key;n+=len(child);self.stats['centroid_scores']+=len(child);self.stats['scored_nodes']+=len(child);self.last_work['centroids']+=len(child)
            # Future beam restricted by remaining budget, never silently enlarge requested limit.
            remaining=self.depth-l-1;future=max(1,(q.remaining_nodes-n-1-4*max(0,remaining-1))//4) if remaining else beam_width
            w=min(beam_width,len(child),future);idx=child[torch.argsort(scores,descending=True,stable=True)[:w]];beam=max(beam,w)
        remaining=q.remaining_nodes-n;bs=idx.tolist();self.last_probe_buckets=tuple(bs);counts=[int(self.counts[b]) for b in bs];quota=[0]*len(bs)
        # Equal first-pass quotas, redistribute unused capacity in priority order.
        for i,m in enumerate(counts):quota[i]=min(m,remaining//len(bs))
        left=remaining-sum(quota)
        for i,m in enumerate(counts):add=min(left,m-quota[i]);quota[i]+=add;left-=add
        selected=[]
        for b,m,k in zip(bs,counts,quota):
            if k:
                selected.append(self.post(b)[:k]);self.last_work['buckets']+=1;self.last_work['partial_buckets']+=int(k<m)
        if not selected or expired():return result('BUDGET')
        ids=torch.cat(selected);self.last_probe_ids=ids;n+=len(ids);self.stats['leaf_scores']+=len(ids);self.stats['scored_nodes']+=len(ids);self.last_work['leaves']=len(ids);scores=F.normalize(self.bank(0)[ids],dim=-1,eps=1e-8)@key;best=scores.max();i=int(ids[scores==best].min());a=int(self.tags[i])*32;b=min(a+32,v.watermark)
        if expired():return result('BUDGET')
        pages=1;self.stats['read_pages']+=1;pair=self.read_exact(a,b)
        if pair is None:return result('EVICTED')
        data,ids=pair;sid=int(ids[-1]);j=len(data)-1
        while j>0 and int(ids[j-1])==sid:j-=1
        a=b-min(q.length,len(data)-j);payload=data[a-(b-len(data)):];code=self.encode_evidence(torch.tensor([list(payload)],device=key.device)).float().cpu().contiguous();e=Evidence(self._source(sid),v.revision,a,b,'generated' if sid==-1 else 'external',payload,sha(payload),code,digest(code))
        return result('BUDGET') if expired() else result('FOUND',e)
    def query(self,q):
        # Existing seven-operation signature. Requires explicit, valid captured carrier.
        return self.query_carrier(q,self._carrier,beam_width=1 if q.remaining_nodes<=40 else 4)

def make_content(cap,base,centers,depth=6):
    h=ContentHARP(cap,centers,depth).eval();own=h.state_dict();need(set(own)-set(base)=={'codebook'},'checkpoint keys');own.update(base);h.load_state_dict(own,strict=True);return h.requires_grad_(False)
