"""Candidate serialized TBCC seam for the installed PyTorch byte loop.
No HARP calls; one native owner per single-lane PyTorch session.
Shadow is the only non-experimental profile. The Walsh fixture is not a utility claim.
"""
import ctypes as C
import math, struct, threading
from collections import deque
import torch
from elpis_ooda.runtime import Session, need

class CoupledSession(Session):
    def __init__(self, core, native, api, epoch, *, profile='one', callback=None, mode='shadow'):
        need(mode in ('shadow','frame_fixture'), 'conditioning mode')
        super().__init__(core,batch=1,profile=profile)
        self._native=native; self._ns=native.Session(api,epoch); self._api=api
        self._owner=threading.get_ident(); self._callback=callback; self._mode=mode
        self._failed=False; self._closed=False; self._pressure=None; self._history=deque(maxlen=512)
        self._temp_origin=0; self._chx_origin=0; self._chx_pending=False
        self._prev_history=None; self._last_temp=None
        self.stats=dict(frames=0,temp_frames=0,chx_frames=0,refreshes=0,reuses=0,origins=0,discard_reuses=0,ingress_frame_consumes=0,chx_collections=0)
    def _live(self):
        need(threading.get_ident()==self._owner and not self._failed and not self._closed,'owner closed or poisoned')
    def _boundary(self):
        self._live();need(self._pending is None and self._ns.prepared is None,'publication boundary')
    def _clock(self):
        need(self.position==self.observed+self.commits==self._api.spine_tick(self._ns.s),'byte clock mismatch')
    @property
    def frame(self):
        self._live();need(self._pending is not None,'no active decision');return self._ns.prepared
    @torch.no_grad()
    def admit(self,packet_id,x,code=None):
        self._live();need(self._pending is None and type(packet_id) is int and packet_id>self._last_id,'ingress boundary or duplicate');self._bytes(x)
        if code is not None:need(isinstance(code,torch.Tensor) and code.device.type=='cpu' and code.dtype==torch.float32 and code.shape==(1,128) and torch.isfinite(code).all(),'ingress code')
        data=bytes(x[0].tolist())
        try:
            self._clock();super().admit(packet_id,x,code)
            # A discarded neural ticket leaves an immutable native frame. The next
            # observed byte can consume it; no domain mutation occurs beforehand.
            if self._ns.prepared is not None:
                self._ns.commit(data[0]);data=data[1:];self.stats['ingress_frame_consumes']+=1
            for i in range(0,len(data),4096):self._ns.feed(data[i:i+4096])
            self._clock()
        except BaseException:self._failed=True;raise
    def issue_chx(self,packet,*,defer=False):
        self._boundary();need(not self._chx_pending and type(packet) is bytes and len(packet)==32,'CHX packet geometry or pending work')
        try:
            self._chx_origin+=1;o=self._chx_origin;self._ns.advance(2,o)
            need(self._api.r10b_issue_cog(self._ns.b,o,(C.c_uint8*32).from_buffer_copy(packet))==1,'CHX issue')
            res=self._ns.work(2,self._native.CB());need(res.success==1 and res.key.epoch==self._ns.epoch and res.key.domain==2 and res.key.origin==o and res.key.byte_origin==self.position,'CHX lineage')
            self._chx_pending=True
            if not defer:self.collect_chx()
        except BaseException:self._failed=True;raise
    def collect_chx(self):
        self._boundary();need(self._chx_pending,'no pending CHX')
        try:
            self._ns.collect(2,1);self._chx_pending=False;self.stats['chx_collections']+=1
        except BaseException:self._failed=True;raise
    def invalidate_chx(self):
        self._boundary();need(not self._chx_pending,'pending CHX')
        try:need(self._api.r10b_invalidate(self._ns.b,2)==1,'CHX invalidate')
        except BaseException:self._failed=True;raise
    @torch.no_grad()
    def prepare(self):
        self._live();need(self._h is not None and self._pending is None,'prepare boundary')
        try:
            self._clock()
            if self._ns.prepared is None:self._ns.prepare();self.stats['frames']+=1
            else:self.stats['discard_reuses']+=1
            raw=self._ns.prepared;f=self._native.Frame.from_buffer_copy(raw);coord=self._native.coordinates(raw)
            need(f.protocol.base.tick==self.position and f.protocol.base.epoch==self._ns.epoch,'prepared frame identity')
            if coord[0]:
                need(self._last_temp is not None and bytes(f.lineage[0])==bytes(self._last_temp.key),'TEMP admitted lineage');self.stats['temp_frames']+=1
            if f.availability&4:self.stats['chx_frames']+=1
            ticket,l=super().prepare()
            p=l.log_softmax(-1);self._pressure=float(-(p.exp()*p).sum()/math.log(256));need(math.isfinite(self._pressure) and 0<=self._pressure<=1.000001,'pressure')
            self._pressure=min(1.,self._pressure)
            # Only the experimental fixture changes decisions. Pressure is always
            # measured from the unconditioned current execution profile.
            if self._mode=='frame_fixture' and any(coord):
                m=self.core.backbone;h=self._h;v=h.new_tensor(coord)@m.walsh
                h=h+.125*h.square().mean(-1,keepdim=True).sqrt()*v
                c=m.get(self._s,0) if self._has_code else None
                l=self.core.decision(h,self.profile,c);need(torch.isfinite(l).all(),'conditioned logits')
            return ticket,l.clone()
        except BaseException:self._failed=True;raise
    def discard(self,ticket):
        self._live();super().discard(ticket);self._pressure=None
    def _advance_temp(self,p):
        if self._callback is None:return
        self._history.append(struct.unpack('<f',struct.pack('<f',p))[0])
        if len(self._history)<512:return
        self._temp_origin+=1;o=self._temp_origin;self.stats['origins']+=1
        body=struct.pack('<512f',*self._history);need(self._prev_history is None or self._prev_history[4:]==body[:-4],'history overlap');self._prev_history=body
        self._ns.advance(1,o);need(self._api.r10b_issue_temp(self._ns.b,o,(C.c_float*512).from_buffer_copy(body))==1,'TEMP issue')
        res=self._ns.work(1,self._callback);fresh=int((o-1)%8==0)
        need(res.success==1 and res.fresh==fresh and res.age==(o-1)%8 and res.key.origin==o and res.key.epoch==self._ns.epoch and res.key.domain==1 and res.key.byte_origin==self.position,'TEMP result lineage')
        self._ns.collect(1,1);self._last_temp=res;self.stats['refreshes']+=fresh;self.stats['reuses']+=1-fresh
    @torch.no_grad()
    def commit(self,ticket,b):
        self._live();need(ticket is not None and ticket is self._pending,'stale commit');self._bytes(b);need(b.shape[1]==1 and self._pressure is not None,'commit geometry')
        try:
            self._clock();p=self._pressure;super().commit(ticket,b);self._ns.commit(int(b[0,0]));self._pressure=None;self._clock();self._advance_temp(p)
        except BaseException:self._failed=True;raise
    def close(self):
        self._boundary();need(not self._chx_pending,'pending CHX');self._clock();self._ns.done();self._closed=True
