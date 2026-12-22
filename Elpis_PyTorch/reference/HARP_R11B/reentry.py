"""Candidate Observe orchestration. No HARP retrieval implementation here.
Only the existing 128D mechanical fixture is accepted; production tensor ABI is open.
"""
from dataclasses import dataclass
from typing import Optional, Protocol
import hashlib, time, math
import torch
from coupled import CoupledSession
from elpis_ooda.runtime import need

@dataclass(frozen=True)
class Limits:
    capacity:int=128  # fixture only, NOT advertised production capacity
    page:int=8
    tail:int=7
    calls:int=2
    hops:int=6
    beam:int=4
    nodes:int=40
    pages:int=2
    returned:int=16
    injected:int=1024
    elapsed_ms:float=1000.0  # cooperative, not preemptive

@dataclass(frozen=True)
class View:
    epoch:int
    watermark:int
    floor:int
    revision:int
    tail:int

@dataclass(frozen=True)
class Request:
    serial:int
    view:View
    query_state:torch.Tensor  # detached causal APRA latent, candidate ABI only
    target:int  # scripted fixture address; actual learned query tensor ABI is open
    length:int
    byte_position:int
    remaining_nodes:int
    remaining_pages:int
    remaining_bytes:int
    remaining_injection:int
    remaining_ms:float

@dataclass(frozen=True)
class Evidence:
    source:str
    revision:int
    start:int
    end:int
    kind:str
    payload:bytes
    digest:str
    code:torch.Tensor
    code_digest:str

@dataclass(frozen=True)
class Result:
    status:str
    serial:int
    view:View
    nodes:int=0
    pages:int=0
    beam:int=0
    evidence:Optional[Evidence]=None

class ObserveBackend(Protocol):
    # Model-owned PyTorch backend in production; methods must be serialized and bounded.
    def full_prefill(self,x:torch.Tensor)->View: ...
    def append_external(self,x:torch.Tensor)->View: ...
    def append_committed(self,b:torch.Tensor)->View: ...
    def seal(self)->View: ...
    def snapshot(self)->View: ...
    def query(self,q:Request)->Result: ...
    def validate(self,view:View,e:Evidence)->bool: ...

class ReentrySession(CoupledSession):
    """Frozen installed backbone + R5A owner + optional bounded Observe.
    Scratch ERSA column 0 is replaced for the current byte only. No raw replay,
    durable retraction, learned routing, or general production injection claim.
    """
    def __init__(self,*args,backend:ObserveBackend,limits=Limits(),**kw):
        super().__init__(*args,**kw)
        need(self._mode=='shadow','R5C preserves TEMP/CHX shadow authority; active conditioning not qualified')
        self._latent=None
        self.backend=backend;self.limits=limits;self.view=None
        self.events=dict(full_prefill=0,external_appends=0,committed_appends=0,publication_epochs=0,action_seals=0,queries=0,observe_admissions=0,apra_hops=0,returned_bytes=0,injected_bytes=0,external_events=0,nodes=0,pages=0)
        self.outcomes={};self._serial=0;self._iteration=None;self._scratch=None;self._expected=None;self._seen=set();self._iteration_start=0.;self.max_calls=0;self.max_hops=0
        self.times={k:[] for k in ('prefill','append','query','injection','observe','apra','commit')}
    def _time(self,k,t):
        # Bounded sample instrumentation (offline qualification only).
        a=self.times[k]
        if len(a)<4096:a.append((time.perf_counter()-t)*1000)
    def _outcome(self,k):self.outcomes[k]=self.outcomes.get(k,0)+1
    def _view(self,v):
        need(type(v) is View and all(type(x) is int for x in vars(v).values()),'view type')
        need(0<=v.floor<=v.watermark and v.watermark-v.floor<=self.limits.capacity and 0<=v.tail<=self.limits.tail and v.epoch>=0 and v.revision>=0,'view bounds')
        return v
    def _publish_view(self,v,delta,revision_change=False):
        v=self._view(v);old=self.view
        need(v==self.backend.snapshot(),'published snapshot mismatch')
        need(v.watermark==self.position,'HARP watermark != byte clock')
        if old is not None:
            need(v.watermark==old.watermark+delta and v.floor>=old.floor and v.epoch>=old.epoch and v.revision>=old.revision,'publication lineage')
            if not revision_change:need(v.revision==old.revision,'unexpected revision')
            self.events['publication_epochs']+=v.epoch-old.epoch
        else:self.events['publication_epochs']+=v.epoch
        self.view=v
    def _reset_iteration(self):
        self._iteration=None;self._scratch=None;self._latent=None;self._expected=None;self._seen.clear()
    def _start(self):
        if self._iteration is None:
            self._iteration=dict(position=self.position,calls=0,hops=0,nodes=0,pages=0,returned=0,injected=0)
            self._iteration_start=time.perf_counter();self._seen.clear()
        need(self._iteration['position']==self.position,'iteration position')
        return self._iteration
    def _left_ms(self):return self.limits.elapsed_ms-(time.perf_counter()-self._iteration_start)*1000
    def _hop_cost(self):return 2 if self.profile=='fixed' else 1
    def _record_hops(self,n):
        b=self._start();b['hops']+=n;need(b['hops']<=self.limits.hops,'hop budget');self.events['apra_hops']+=n;self.max_hops=max(self.max_hops,b['hops'])
    @torch.no_grad()
    def admit(self,packet_id,x,code=None):
        self._live()
        if type(x) is Result:
            # Same logical port, typed internal re-observation; not an external byte packet.
            need(packet_id is None and code is None and x is self._expected and self._pending is not None,'internal admission authority')
            e=x.evidence;need(e is not None,'missing evidence')
            scratch=self._clone();scratch.cells[0][...,0]=e.code.reshape(1,4,32).clone()
            need(scratch.position==self.position and torch.equal(scratch.cells[0][...,1:],self._s.cells[0][...,1:]),'scratch isolation')
            self._scratch=scratch;self.events['observe_admissions']+=1;self.events['injected_bytes']+=512;self._expected=None
            return
        self._bytes(x);need(x.shape[1]<=self.limits.capacity,'fixture ingress capacity')
        need(self._pending is None,'external admission with pending decision')
        # Base validates packet identity before mutation. No HARP prefill on retries.
        super().admit(packet_id,x,code)
        try:
            t=time.perf_counter()
            if self.view is None:
                self._publish_view(self.backend.full_prefill(x),x.shape[1],True);self.events['full_prefill']+=1;self._time('prefill',t)
            else:
                self._publish_view(self.backend.append_external(x),x.shape[1],True);self.events['external_appends']+=1;self._time('append',t)
            self.events['external_events']+=1;self._reset_iteration()
        except BaseException:self._failed=True;raise
    def _pressure_of(self,l):
        need(torch.isfinite(l).all(),'finite logits');p=l.log_softmax(-1)
        self._pressure=float(-(p.exp()*p).sum()/math.log(256));need(math.isfinite(self._pressure) and 0<=self._pressure<=1.000001,'pressure')
        self._pressure=min(1.,self._pressure)
    def _initial_latent(self):
        # Installed Core.decision factored at its existing readout boundary.
        # No additional learned operator or duplicate forward.
        m=self.core.backbone;h=self._h
        c=m.get(self._s,0) if self._has_code else torch.zeros_like(h)
        q=m.query(torch.cat((h,h),-1)) if self._has_code else torch.zeros_like(h)
        z=h+.5*m.apra(torch.cat((h,c,c*q),-1))
        if self.profile=='fixed':
            d=.5*self.core.correction(torch.cat((z,z,z),-1));rms=lambda x:x.square().mean(-1,keepdim=True).clamp_min(1e-20).sqrt();ratio=rms(d)/rms(z);z=z+d*(.125/ratio).clamp(max=1.)
        return z
    def _continue_latent(self,c):
        # One actual shared APRA hop, from the existing transient decision.
        m=self.core.backbone;z=self._latent;h=self._h
        q=m.query(torch.cat((h,z),-1));d=.5*m.apra(torch.cat((z,c,c*q),-1))
        rms=lambda x:x.square().mean(-1,keepdim=True).clamp_min(1e-20).sqrt()
        return z+d*(.125/(rms(d)/rms(z))).clamp(max=1.)
    @torch.no_grad()
    def prepare(self):
        self._live();need(self._pending is None and self.view is not None,'prepare boundary');b=self._start()
        need(b['hops']+self._hop_cost()<=self.limits.hops and self._left_ms()>0,'PREPARE_BUDGET_EXHAUSTED')
        try:
            self._clock();t=time.perf_counter()
            # R5A owner/lineage checks; the frame is not refreshed on Observe.
            if self._ns.prepared is None:self._ns.prepare();self.stats['frames']+=1
            else:self.stats['discard_reuses']+=1
            raw=self._ns.prepared;f=self._native.Frame.from_buffer_copy(raw);coord=self._native.coordinates(raw)
            need(f.protocol.base.tick==self.position and f.protocol.base.epoch==self._ns.epoch,'prepared frame identity')
            if coord[0]:
                need(self._last_temp is not None and bytes(f.lineage[0])==bytes(self._last_temp.key),'TEMP admitted lineage');self.stats['temp_frames']+=1
            if f.availability&4:self.stats['chx_frames']+=1
            self._latent=self._initial_latent();l=self.core.read(self._latent);self._pressure_of(l)
            ticket=object();self._pending=ticket;self.corrections+=int(self.profile=='fixed');self._record_hops(self._hop_cost());self._time('apra',t);return ticket,l.clone()
        except BaseException:self._failed=True;raise
    @torch.no_grad()
    def observe(self,ticket,target,length):
        self._live();need(ticket is not None and ticket is self._pending,'stale observe ticket');b=self._start();lim=self.limits;t0=time.perf_counter()
        def stop(k):self._outcome(k);self._time('observe',t0);return k,ticket,None
        if b['calls']>=lim.calls or b['hops']+1>lim.hops or self._left_ms()<=0:return stop('BUDGET')
        need(type(target) is int and type(length) is int and 0<length<=lim.returned,'query geometry')
        if b['nodes']>=lim.nodes or b['pages']>=lim.pages or b['returned']+length>lim.returned or b['injected']+512>lim.injected:return stop('BUDGET')
        self._serial+=1;b['calls']+=1;self.max_calls=max(self.max_calls,b['calls']);self.events['queries']+=1
        try:
            view=self._view(self.backend.snapshot());need(view==self.view,'unannounced context publication')
            q=Request(self._serial,view,self._latent.detach().clone(),target,length,self.position,lim.nodes-b['nodes'],lim.pages-b['pages'],lim.returned-b['returned'],lim.injected-b['injected'],self._left_ms())
            t=time.perf_counter();out=self.backend.query(q);self._time('query',t)
            need(self.backend.snapshot()==view,'query mutated context')
            # Charge declared work and all well-typed returned bytes BEFORE
            # checking response freshness or status. Unknown work consumes the
            # rest of the Observe allowance; never treat it as free.
            if type(out) is not Result:
                b['calls']=lim.calls;return stop('INVALID')
            if not all(type(x) is int for x in (out.nodes,out.pages,out.beam)) or not(0<=out.nodes<=q.remaining_nodes and 0<=out.pages<=q.remaining_pages and 0<=out.beam<=lim.beam):b['calls']=lim.calls;return stop('BACKEND_BUDGET')
            b['nodes']+=out.nodes;b['pages']+=out.pages;self.events['nodes']+=out.nodes;self.events['pages']+=out.pages
            e=out.evidence
            if e is not None:
                if type(e) is not Evidence or type(e.payload) is not bytes:
                    b['calls']=lim.calls;return stop('INVALID')
                b['returned']+=len(e.payload);self.events['returned_bytes']+=len(e.payload)
                if len(e.payload)>q.remaining_bytes:b['calls']=lim.calls;return stop('BACKEND_BUDGET')
            if type(out.serial) is not int or out.serial!=q.serial or out.view!=view:return stop('STALE')
            if self._left_ms()<=0:return stop('DEADLINE')
            if out.status!='FOUND':
                if e is not None:return stop('INVALID')
                return stop(out.status if out.status in ('MISS','EVICTED','REVOKED','BUDGET') else 'INVALID')
            if type(e) is not Evidence or type(e.start) is not int or type(e.end) is not int:return stop('INVALID')
            if not(0<len(e.payload)<=q.remaining_bytes and len(e.payload)==e.end-e.start and view.floor<=e.start<e.end<=view.watermark and e.revision==view.revision and e.kind in ('external','generated') and e.digest==hashlib.sha256(e.payload).hexdigest()):return stop('INVALID')
            if not isinstance(e.source,str) or not 0<len(e.source)<=128:return stop('INVALID')
            valid=self.backend.validate(view,e)
            need(self.backend.snapshot()==view,'validation mutated context')
            if type(valid) is not bool:return stop('INVALID')
            if not valid:return stop('REVOKED')
            c=e.code
            if not(isinstance(c,torch.Tensor) and c.device.type=='cpu' and c.dtype==torch.float32 and c.shape==(1,128) and torch.isfinite(c).all()):return stop('INVALID')
            if e.code_digest!=hashlib.sha256(c.contiguous().numpy().tobytes()).hexdigest():return stop('INVALID')
            key=(e.source,e.revision,e.start,e.end,e.digest)
            if key in self._seen:return stop('NO_PROGRESS')
            if self._left_ms()<=0:return stop('DEADLINE')
            self._seen.add(key);raw=self.frame;position=self.position
            t=time.perf_counter();self._expected=out;self.admit(None,out);self._time('injection',t);b['injected']+=512
            # Consume the private ERSA view, continue the latent from the previous
            # hop, and supersede the decision ticket without a new native prepare.
            t=time.perf_counter();c=self.core.backbone.get(self._scratch,0)
            self._latent=self._continue_latent(c);l=self.core.read(self._latent);self._pressure_of(l)
            new=object();self._pending=new;self._record_hops(1);self._time('apra',t)
            need(self.frame==raw and self.position==position,'reentry changed frame or position')
            self._clock();self._outcome('FOUND');self._time('observe',t0);return 'FOUND',new,l.clone()
        except BaseException:self._failed=True;raise
    def discard(self,ticket):
        super().discard(ticket);self._scratch=None;self._latent=None  # budget and dedup survive discard
    @torch.no_grad()
    def commit(self,ticket,b):
        self._live();need(ticket is not None and ticket is self._pending,'stale commit');t=time.perf_counter()
        # A re-observation is scoped to this decision. Its fixture code is NOT
        # persisted or asserted as corroboration; only the chosen byte recurs.
        super().commit(ticket,b)
        try:
            a=time.perf_counter();self._publish_view(self.backend.append_committed(b),1);self._time('append',a);self.events['committed_appends']+=1;self._time('commit',t);self._reset_iteration()
        except BaseException:self._failed=True;raise
    def seal_action(self):
        self._boundary();need(self.view is not None,'no context')
        try:v=self.backend.seal();self._publish_view(v,0);self.events['action_seals']+=1
        except BaseException:self._failed=True;raise
