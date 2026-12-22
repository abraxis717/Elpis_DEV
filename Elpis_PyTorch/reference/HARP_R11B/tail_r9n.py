"""Experimental split active tail: raw bytes visible at commit; index complete pages.
Strict cue/beam-one path only during unsealed tail; charge raw tail read and score.
"""
import time
import torch
from torch.nn import functional as F
from fast_r9m import FixedStudentHARP,page_fixed
from fused_content import descend
from path_content import make_variant
from backend import need,sha,digest
from reentry import View,Result,Evidence

class TailHARP(FixedStudentHARP):
    def bind_student(self,s):
        super().bind_student(s);self.active=None
        self.stats.update(tail_commits=0,tail_detachments=0,tail_publications=0,tail_scores=0,tail_wins=0)
    def _detach(self,i):
        b=int(self.membership[i]);
        if b>=0:
            self._remove_one(i,b);self._sort_bucket(b);self.stats['tail_detachments']+=1
        self.valid(0)[i]=False;self.bank(0)[i].zero_();self.scalar[i]=0;self.boundary[i]=0
    @torch.no_grad()
    def _append(self,x,external,initial=False):
        # External append remains inherited; the final open page is removed from historical postings.
        try:
            v=super()._append(x,external,initial)
            self.active=None
            if v.watermark%32:
                self.active=((v.watermark-1)//32)%self.n;self._detach(self.active)
            return v
        except BaseException:self.poison=True;raise
    def _publish(self,i,end):
        lo=i*32;off=(end-1)%32
        self._pending_end=end
        try:
            self.bank(0)[i]=page_fixed(self.raw[lo:lo+32][None,:],self._page_weights,*self._geom[off])[0]
            self.valid(0)[i]=True;self.stats['page_encodes']+=1
            self._parents(torch.tensor([i],dtype=torch.long,device=self.raw.device));self.stats['tail_publications']+=1
        finally:self._pending_end=None
    @torch.no_grad()
    def append_committed(self,x):
        self._live();self._bytes(x,True);need(self.started,'prefill boundary')
        old=self.v;start=old.watermark;end=start+1;floor=max(0,((end+31)//32-self.n)*32);i=(start//32)%self.n;p=start%self.capacity;off=start%32
        try:
            if self.active!=i:
                need(self.active is None,'unsealed previous tail');self._detach(i);self.active=i
            self.raw[p]=x[0,0].to(torch.uint8);self.source[p]=-1
            if off==0:self.raw[p+1:p+32]=0;self.source[p+1:p+32]=0
            self.tags[i]=start//32
            if off==31:self._publish(i,end);self.active=None
            while self.source_head<len(self.source_order):
                s=self.source_order[self.source_head]
                if self.sources[s][1]>floor:break
                del self.sources[s];self.source_head+=1
            self.v=View(old.epoch+1,end,floor,old.revision,end%32);self.stats['committed_appends']+=1;self.stats['tail_commits']+=1
            return self.v
        except BaseException:self.poison=True;raise
    @torch.no_grad()
    def seal(self):
        self._live();need(self.started,'not started')
        try:
            if self.active is not None:self._publish(self.active,self.v.watermark);self.active=None
            return super().seal()
        except BaseException:self.poison=True;raise
    @torch.no_grad()
    def audit(self):
        a=super().audit();v=self.v
        if self.active is not None:
            i=self.active;need(v.watermark%32==v.tail and v.tail>0 and i==((v.watermark-1)//32)%self.n,'tail coordinates');need(int(self.tags[i])==(v.watermark-1)//32 and not bool(self.valid(0)[i]) and int(self.membership[i])==-1 and int(self.slot[i])==-1,'tail detached');need(not bool(self.raw[i*32+v.tail:(i+1)*32].any()) and not bool(self.source[i*32+v.tail:(i+1)*32].any()),'tail residue')
        need(a['live_pages']+int(self.active is not None)==(v.watermark+31)//32-v.floor//32,'total page accounting');a['active_tail_pages']=int(self.active is not None);return a
    @torch.no_grad()
    def query_carrier(self,q,c,mode='cue',beam_width=4):
        if self.active is None:return super().query_carrier(q,c,mode,beam_width)
        self._live();v=self.v;clock=time.perf_counter();n=pages=beam=0
        self.stats['queries']+=1;self.last_work={'centroids':0,'leaves':0,'locator':0,'buckets':0,'partial_buckets':0};self.last_probe_buckets=();self.last_probe_ids=None;self.last_primary=None
        def result(status,e=None):return Result(status,q.serial,v,n,pages,beam,e)
        def expired():return (time.perf_counter()-clock)*1000>=q.remaining_ms
        if q.view!=v:return result('REVOKED')
        if not self.carrier_valid(c):return result('REVOKED')
        if mode!='cue' or beam_width!=1 or q.remaining_nodes<1 or q.remaining_pages<1 or q.remaining_bytes<q.length or q.remaining_injection<512 or not 0<q.length<=32 or expired():return result('BUDGET')
        key=c.key.reshape(-1);i=self.active;lo=i*32;off=(v.watermark-1)%32
        # This is a raw tail-page access, explicitly charged before encoding.
        tail=page_fixed(self.raw[lo:lo+32][None,:],self._page_weights,*self._geom[off]);pages=1;self.stats['read_pages']+=1
        best=float((F.normalize(tail,p=2.,dim=-1,eps=1e-8)@key)[0]);n=1;self.stats['leaf_scores']+=1;self.stats['scored_nodes']+=1;self.stats['tail_scores']+=1;self.last_work['leaves']=1
        if expired():return result('BUDGET')
        # A historical result may require a second payload page. Do not silently skip history on a one-page budget.
        if (v.watermark+31)//32-v.floor//32>1:
            if q.remaining_pages<2:return result('BUDGET')
            status,b,nn,beam=descend(key,self.codebook,self.occupancy,self.offset,q.remaining_nodes-n);n+=nn;self.stats['centroid_scores']+=nn;self.stats['scored_nodes']+=nn;self.last_work['centroids']=nn
            if status:return result('MISS' if status==1 else 'BUDGET')
            self.last_primary=b;self.last_probe_buckets=(b,)
            if expired():return result('BUDGET')
            ids,probes=self.shortlist(b,q.remaining_nodes-n,key);n+=probes;self.stats['locator_scores']+=probes;self.stats['scored_nodes']+=probes;self.last_work['locator']=probes
            if not len(ids):return result('BUDGET')
            need(n+len(ids)<=q.remaining_nodes,'node accounting');self.last_probe_ids=ids;self.last_work['buckets']=1;self.last_work['partial_buckets']=int(len(ids)<int(self.counts[b]));n+=len(ids);self.stats['leaf_scores']+=len(ids);self.stats['scored_nodes']+=len(ids);self.last_work['leaves']+=len(ids)
            scores=F.normalize(self.bank(0)[ids],p=2.,dim=-1,eps=1e-8)@key;m=float(scores.max());j=int(ids[scores==scores.max()].min())
            if m>best or (m==best and j<i):i=j
        if expired():return result('BUDGET')
        a=int(self.tags[i])*32;b=min(a+32,v.watermark)
        if i!=self.active:pages+=1;self.stats['read_pages']+=1
        else:self.stats['tail_wins']+=1
        pair=self.read_exact(a,b)
        if pair is None:return result('EVICTED')
        data,origin=pair;origins=origin.tolist();sid=origins[-1];j=len(data)-1
        while j>0 and origins[j-1]==sid:j-=1
        a=b-min(q.length,len(data)-j);payload=data[a-(b-len(data)):];code=self.encode_evidence(torch.tensor([list(payload)],device=key.device)).float().cpu().contiguous();e=Evidence(self._source(sid),v.revision,a,b,'generated' if sid==-1 else 'external',payload,sha(payload),code,digest(code))
        return result('BUDGET') if expired() else result('FOUND',e)

def make_tail(cap,base,c,s):
    h=make_variant(TailHARP,cap,base,c,8);h.bind_student(s);return h
