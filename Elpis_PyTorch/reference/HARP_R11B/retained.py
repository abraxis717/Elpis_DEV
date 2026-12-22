"""Bounded demand retention, experimental memoization only; independent validate unchanged."""
from collections import OrderedDict
import torch,time
from backend import need,sha,digest
from reentry import Evidence,Result
from fused_content import descend,terminal_select
from bulk_content import BulkHARP
from path_content import make_variant

class RetainedHARP(BulkHARP):
    def __init__(self,capacity,centers,depth=8,slots=256):
        super().__init__(capacity,centers,depth)
        need(0<slots<=256,'retention bound')
        self.register_buffer('retained_codes',torch.zeros(slots,128),persistent=False)
        self._retained_slots=slots;self._entries=OrderedDict();self._free=list(range(slots-1,-1,-1));self._retention_enabled=True
        self._bind_retention();self.stats.update(retention_hits=0,retention_misses=0,retention_evictions=0,retention_flushes=0,retention_retired=0)
    def _bind_retention(self):self._ret_guard=(self.retained_codes,self.retained_codes._version)
    def _live(self):
        super()._live();t,v=self._ret_guard;need(self.retained_codes is t and t._version==v,'retained tensor changed')
    def clear_retention(self):
        self._live();self.retained_codes.zero_();self._bind_retention();self._entries.clear();self._free=list(range(self._retained_slots-1,-1,-1));self.stats['retention_flushes']+=1
    def append_external(self,x):
        v=super().append_external(x);self.clear_retention();return v
    @torch.no_grad()
    def append_committed(self,x):
        old_floor=self.v.floor;v=super().append_committed(x)
        if v.floor!=old_floor:
            try:
                for k,i in list(self._entries.items()):
                    if k[1]<v.floor:
                        del self._entries[k];self.retained_codes[i].zero_();self._free.append(i);self.stats['retention_retired']+=1
                self._bind_retention()
            except BaseException:self.poison=True;raise
        return v
    @torch.no_grad()
    def evidence_at(self,a,b,sid,payload):
        # Called only after read_exact and provenance suffix selection in guarded query.
        if not self._retention_enabled:return self.encode_evidence(torch.tensor([list(payload)],device=self.raw.device)).float().cpu().contiguous()
        self._live();need(self.v.floor<=a<b<=self.v.watermark and len(payload)==b-a,'retention live interval')
        k=(self.v.revision,a,b,sid,payload,torch.get_num_threads())
        if k in self._entries:
            i=self._entries[k];self._entries.move_to_end(k);self.stats['retention_hits']+=1
            return self.retained_codes[i:i+1].clone()
        self.stats['retention_misses']+=1
        code=self.encode_evidence(torch.tensor([list(payload)],device=self.raw.device)).float().cpu().contiguous()
        need(code.shape==(1,128) and bool(torch.isfinite(code).all()),'invalid retained code')
        try:
            if self._free:i=self._free.pop()
            else:
                _,i=self._entries.popitem(last=False);self.stats['retention_evictions']+=1
            self.retained_codes[i].copy_(code[0]);self._entries[k]=i;self._bind_retention()
        except BaseException:self.poison=True;raise
        return code
    # Identical strict path; fallback for all other requests remains Bulk.
    # MaterializedHARP's super() fallback cannot be reused on this subclass,
    # so the strict method body is copied with its fallback bound to Bulk.
    @torch.no_grad()
    def query_carrier(self,q,c,mode='cue',beam_width=4):
        if not self._retention_enabled or self.training or beam_width!=1 or q.remaining_nodes!=40 or q.remaining_ms<=10 or mode!='cue':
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
        a=b-min(q.length,len(data)-j);payload=data[a-(b-len(data)):];code=self.evidence_at(a,b,sid,payload);e=Evidence(self._source(sid),v.revision,a,b,'generated' if sid==-1 else 'external',payload,sha(payload),code,digest(code))
        return result('BUDGET') if expired() else result('FOUND',e)


def make_retained(cap,base,c,depth=8):
    h=make_variant(RetainedHARP,cap,base,c,depth);h.bind_graph();return h
