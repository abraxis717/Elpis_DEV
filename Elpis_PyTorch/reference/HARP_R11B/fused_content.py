"""R8F: bounded strict traversal graph and exact singleton prefix reuse.
No alternate runtime, new parameters, query result cache or uncharged score.
Only the existing 40-node, beam-one cue path is specialized. Short deadlines
and other request geometries use the original cooperative eager path.
"""
import time
from typing import List, Tuple
import torch
from torch.nn import functional as F
from graph_content import GraphHARP
from path_content import make_variant
from backend import need, sha, digest
from reentry import Result, Evidence

@torch.jit.script
def descend(key:torch.Tensor, codebook:torch.Tensor, occupancy:torch.Tensor, offsets:List[int], budget:int)->Tuple[int,int,int,int]:
    # Match the R8D live-child order, matvec, argmax and reservation rule.
    # status 0=terminal, 1=MISS, 2=BUDGET. No leaf scoring in this graph.
    primary=0;n=0;beam=0
    for l in range(len(offsets)):
        lo=offsets[l]+primary*4
        active=torch.nonzero(occupancy[lo:lo+4]>0).reshape(-1)
        m=active.numel()
        if m==0:return 1,primary,n,beam
        if n+m+4*(len(offsets)-l-1)+1>budget:return 2,primary,n,beam
        block=codebook[lo:lo+4]
        if m!=4:block=block[active]
        scores=block@key
        primary=primary*4+int(active[int(scores.argmax())]);n+=m;beam=1
    return 0,primary,n,beam

@torch.jit.script
def terminal_select(key:torch.Tensor, post:torch.Tensor, count:int, boundary:torch.Tensor, leaves:torch.Tensor, budget:int)->Tuple[torch.Tensor,int,int]:
    # Same scalar comparisons as TerminalHARP.shortlist, including <= ties.
    lo=0;hi=count;needle=float(key[0]);probes=0
    while hi-lo>budget-probes:
        if probes+2>budget:return post[:0],probes,-1
        mid=(lo+hi)//2
        if needle<=float(boundary[post[mid]]):hi=mid
        else:lo=mid
        probes+=1
    ids=post[lo:hi]
    if ids.numel()==0:return ids,probes,-1
    # Match reference F.normalize(...,eps=1e-8), then exact tie-by-slot.
    scores=F.normalize(leaves[ids],p=2.,dim=-1,eps=1e-8)@key
    return ids,probes,int(ids[scores==scores.max()].min())

class FusedHARP(GraphHARP):
    def __init__(self,capacity,centers,depth=8):
        super().__init__(capacity,centers,depth)
        self._reuse_slot=None
        self.stats.update(prefix_leaf_reuses=0,strict_graph_queries=0)
    def _parents(self,ids):
        # The just-published leaf has exactly the same raw bytes and mask as
        # the prefix if the live page contains at most 24 bytes. Reuse only
        # inside this transaction, never for a later query or independent audit.
        end=getattr(self,'_pending_end',None)
        if len(ids)==1 and end is not None:
            i=int(ids[0]);live=end-int(self.tags[i])*32
            if 1<=live<=self.prefix:self._reuse_slot=i
        try:return super()._parents(ids)
        finally:self._reuse_slot=None
    def routing_keys(self,ids):
        if self._reuse_slot is not None and len(ids)==1 and int(ids[0])==self._reuse_slot:
            self.stats['prefix_leaf_reuses']+=1
            return F.normalize(self.bank(0)[ids],dim=-1,eps=1e-8)
        return super().routing_keys(ids)
    @torch.no_grad()
    def query_carrier(self,q,c,mode='cue',beam_width=4):
        if beam_width!=1 or q.remaining_nodes!=40 or q.remaining_ms<=10 or mode!='cue':
            return super().query_carrier(q,c,mode,beam_width)
        self._live();v=self.v;self.stats['queries']+=1;self.stats['strict_fast_queries']+=1;self.stats['strict_graph_queries']+=1
        n=pages=beam=0;t=time.perf_counter()
        self.last_work={'centroids':0,'leaves':0,'locator':0,'buckets':0,'partial_buckets':0};self.last_probe_buckets=();self.last_probe_ids=None;self.last_primary=None
        def result(status,e=None):return Result(status,q.serial,v,n,pages,beam,e)
        def expired():return (time.perf_counter()-t)*1000>=q.remaining_ms
        if q.view!=v:return result('REVOKED')
        if not self.started:return result('MISS')
        if q.remaining_pages<1 or q.remaining_bytes<q.length or q.remaining_injection<512 or not 0<q.length<=32:return result('BUDGET')
        if not self.carrier_valid(c):return result('REVOKED')
        if expired():return result('BUDGET')
        key=c.key.reshape(-1)
        status,primary,n,beam=descend(key,self.codebook,self.occupancy,self.offset,q.remaining_nodes)
        self.stats['centroid_scores']+=n;self.stats['scored_nodes']+=n;self.last_work['centroids']=n
        if status:return result('MISS' if status==1 else 'BUDGET')
        self.last_primary=primary;self.last_probe_buckets=(primary,)
        if expired():return result('BUDGET')
        count=int(self.counts[primary]);ids,probes,i=terminal_select(key,self.post(primary),count,self.boundary,self.bank(0),q.remaining_nodes-n)
        need(0<=probes<=q.remaining_nodes-n and len(ids)+probes<=q.remaining_nodes-n,'locator budget')
        n+=probes;self.last_work['locator']=probes;self.stats['locator_scores']+=probes;self.stats['terminal_splits']+=probes;self.stats['scored_nodes']+=probes
        if not len(ids):return result('BUDGET')
        self.last_work['buckets']=1;self.last_work['partial_buckets']=int(len(ids)<count)
        self.last_probe_ids=ids;n+=len(ids);self.stats['leaf_scores']+=len(ids);self.stats['scored_nodes']+=len(ids);self.last_work['leaves']=len(ids)
        if expired():return result('BUDGET')
        a=int(self.tags[i])*32;b=min(a+32,v.watermark);pages=1;self.stats['read_pages']+=1;pair=self.read_exact(a,b)
        if pair is None:return result('EVICTED')
        data,origin=pair;origins=origin.tolist();sid=origins[-1];j=len(data)-1
        while j>0 and origins[j-1]==sid:j-=1
        a=b-min(q.length,len(data)-j);payload=data[a-(b-len(data)):];code=self.encode_evidence(torch.tensor([list(payload)],device=key.device)).float().cpu().contiguous();e=Evidence(self._source(sid),v.revision,a,b,'generated' if sid==-1 else 'external',payload,sha(payload),code,digest(code))
        return result('BUDGET') if expired() else result('FOUND',e)

def make_fused(cap,base,centers,depth=8):
    h=make_variant(FusedHARP,cap,base,centers,depth);h.bind_graph();return h
