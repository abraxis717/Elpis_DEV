"""R8D: CPU eager hot path, same frozen PyTorch parameters and R8C selection.
Wide queries retain the original terminal policy. No target access, extra scored
nodes, caching of query answers, new runtime or model weights.
"""
import time
import torch
from torch.nn import functional as F
from terminal_content import TerminalHARP
from path_content import make_variant
from backend import need, sha, digest
from reentry import Result, Evidence, View

class HotHARP(TerminalHARP):
    def __init__(self,capacity,centers,depth=8):
        super().__init__(capacity,centers,depth)
        self.register_buffer('occ_div',torch.tensor([4**(depth-l-1) for l in range(depth)],dtype=torch.long),persistent=False)
        self.register_buffer('occ_off',torch.tensor(self.offset,dtype=torch.long),persistent=False)
        self.stats.update(singleton_appends=0,strict_fast_queries=0)
    def _change_occ(self,b,delta):
        path=self.occ_off+b//self.occ_div
        self.occupancy[path]+=delta
    def _parents(self,ids):
        if len(ids)!=1:return super()._parents(ids)
        i=int(ids[0]);start=self.v.watermark;old=int(self.membership[i])
        if start%32>=self.prefix and int(self.tags[i])==start//32 and old>=0:
            self.stats['prefix_skips']+=1;return
        k=self.routing_keys(ids);self.scalar[i]=k[0,self.coord];dest=int(self.assign(k)[0]);self.stats['prefix_encodes']+=1;self.stats['assign_scores']+=self.depth*4
        if old!=dest:
            if old>=0:self._remove_one(i,old)
            self._insert(dest,ids)
            if old>=0:self._sort_bucket(old)
        self._sort_bucket(dest)
    @torch.no_grad()
    def append_committed(self,x):
        self._live();self._bytes(x,True);need(self.started,'prefill boundary')
        old=self.v;start=old.watermark;end=start+1;floor=max(0,((end+31)//32-self.n)*32);i=(start//32)%self.n;p=start%self.capacity;lo=i*32;off=start%32
        self._pending_end=end
        try:
            self.raw[p]=x.reshape(-1)[0].to(torch.uint8);self.source[p]=-1
            if off<31:self.raw[p+1:lo+32]=0;self.source[p+1:lo+32]=0
            # Same page encoder and validity mask, with direct contiguous page slicing.
            mask=torch.arange(32,device=x.device)[None,:]<=off
            self.bank(0)[i]=self.encode_page(self.raw[lo:lo+32][None,:],mask)[0];self.valid(0)[i]=True;self.tags[i]=start//32
            self.stats['page_encodes']+=1;self._parents(torch.tensor([i],device=x.device,dtype=torch.long))
            while self.source_head<len(self.source_order):
                s=self.source_order[self.source_head]
                if self.sources[s][1]>floor:break
                del self.sources[s];self.source_head+=1
            self.v=View(old.epoch+1,end,floor,old.revision,end%32);self._version=tuple(p._version for p in self.parameters());self.stats['committed_appends']+=1;self.stats['singleton_appends']+=1;return self.v
        except BaseException:self.poison=True;raise
        finally:self._pending_end=None
    def read_exact(self,a,b):
        self._live();v=self.v
        if not (v.floor<=a<b<=v.watermark and b-a<=32):return None
        if a//32!= (b-1)//32:return super().read_exact(a,b)
        i=(a//32)%self.n
        if int(self.tags[i])!=a//32:return None
        p=a%self.capacity;return bytes(self.raw[p:p+b-a].tolist()),self.source[p:p+b-a].clone()
    @torch.no_grad()
    def query_carrier(self,q,c,mode='cue',beam_width=4):
        if beam_width!=1:return super().query_carrier(q,c,mode,beam_width)
        self._live();v=self.v;self.stats['queries']+=1;self.stats['strict_fast_queries']+=1;n=pages=beam=0;t=time.perf_counter()
        self.last_work={'centroids':0,'leaves':0,'locator':0,'buckets':0,'partial_buckets':0};self.last_probe_buckets=();self.last_probe_ids=None;self.last_primary=None
        def result(status,e=None):return Result(status,q.serial,v,n,pages,beam,e)
        def expired():return (time.perf_counter()-t)*1000>=q.remaining_ms
        if q.view!=v:return result('REVOKED')
        if not self.started:return result('MISS')
        if q.remaining_pages<1 or q.remaining_bytes<q.length or q.remaining_injection<512 or not 0<q.length<=32 or q.remaining_ms<=0 or q.remaining_nodes<1:return result('BUDGET')
        if not self.carrier_valid(c):return result('REVOKED')
        need(mode=='cue','cue only');key=c.key.reshape(-1);primary=0
        for l,off in enumerate(self.offset):
            lo=off+primary*4;live=self.occupancy[lo:lo+4].tolist();active=[i for i,x in enumerate(live) if x>0];m=len(active)
            if not m:return result('MISS')
            if n+m+4*(self.depth-l-1)+1>q.remaining_nodes or expired():return result('BUDGET')
            block=self.codebook[lo:lo+4];scores=(block if m==4 else block[active])@key
            primary=primary*4+active[int(scores.argmax())];n+=m;self.stats['centroid_scores']+=m;self.stats['scored_nodes']+=m;self.last_work['centroids']+=m;beam=1
        self.last_primary=primary;self.last_probe_buckets=(primary,)
        if expired():return result('BUDGET')
        ids,probes=self.shortlist(primary,q.remaining_nodes-n,key);need(0<=probes<=q.remaining_nodes-n and len(ids)+probes<=q.remaining_nodes-n,'locator budget');n+=probes;self.last_work['locator']=probes;self.stats['locator_scores']+=probes;self.stats['scored_nodes']+=probes
        if not len(ids):return result('BUDGET')
        self.last_work['buckets']=1;self.last_work['partial_buckets']=int(len(ids)<int(self.counts[primary]))
        if expired():return result('BUDGET')
        self.last_probe_ids=ids;n+=len(ids);self.stats['leaf_scores']+=len(ids);self.stats['scored_nodes']+=len(ids);self.last_work['leaves']=len(ids)
        scores=F.normalize(self.bank(0)[ids],dim=-1,eps=1e-8)@key;i=int(ids[scores==scores.max()].min());a=int(self.tags[i])*32;b=min(a+32,v.watermark)
        if expired():return result('BUDGET')
        pages=1;self.stats['read_pages']+=1;pair=self.read_exact(a,b)
        if pair is None:return result('EVICTED')
        data,origin=pair;origins=origin.tolist();sid=origins[-1];j=len(data)-1
        while j>0 and origins[j-1]==sid:j-=1
        a=b-min(q.length,len(data)-j);payload=data[a-(b-len(data)):];code=self.encode_evidence(torch.tensor([list(payload)],device=key.device)).float().cpu().contiguous();e=Evidence(self._source(sid),v.revision,a,b,'generated' if sid==-1 else 'external',payload,sha(payload),code,digest(code))
        return result('BUDGET') if expired() else result('FOUND',e)

def make_hot(cap,base,centers,depth=8):return make_variant(HotHARP,cap,base,centers,depth)
