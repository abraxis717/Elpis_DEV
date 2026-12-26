"""Matched immutable-frame replay; one implementation per timed arm, no oracle in timer."""
import time,torch
from incremental_live import Incremental
from live_slots import Slots
from coexist import mixed_forward
import diagnostic as diag
from original_science import need
MODES=('original','slots','incremental')
ORDER=(MODES,tuple(reversed(MODES)))
def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)
class TimedCache:
    def __init__(self,mode,model,chain,w,proj,context):
        need(mode in MODES,'timing mode');self.mode=mode;self.model=model;self.chain=chain;self.w=w;self.proj=proj;self.device=w.device;self.closed=False
        self.cache=Incremental(model,w,proj,context) if mode=='incremental' else Slots(model,chain,w,proj,context) if mode=='slots' else None
    @torch.no_grad()
    def forward(self,b,coords,sem,key):
        need(not self.closed,'closed timing cache');sync(self.device)
        start_event=end_event=None
        if self.device.type=='cuda':start_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
        start=time.monotonic_ns()
        if start_event is not None:start_event.record()
        if self.mode=='original':
            logits=mixed_forward(self.model,self.chain,b,coords,self.w,self.proj,sem)[0] if sem is not None else diag.forward(self.model,self.chain,b,torch.tensor([coords],device=self.device),self.w,.25);meta=dict(passes=5)
        else:logits,meta=self.cache.forward(b,coords,sem,key)
        if end_event is not None:end_event.record()
        sync(self.device);elapsed=time.monotonic_ns()-start;device_ms=start_event.elapsed_time(end_event) if start_event is not None else None
        need(bool(torch.isfinite(logits).all()),'nonfinite measured logits');token=int(logits.argmax())
        return logits,dict(meta=meta,token=token,wall_ns=elapsed,cuda_ms=device_ms)
    def close(self):
        if self.cache is not None:self.cache.close()
        self.closed=True
    def cleared(self):
        c=self.cache
        if self.mode=='incremental':return self.closed and c.closed and c.n==0 and c.key is None and not c.prefix and not any(bool(t.any()) for t in (c.kv,c.boundary,c.last))
        if self.mode=='slots':return self.closed and c.closed and c.count==0 and c.key is None and not bool(c.slots.any())
        return self.closed

def batch(t,device):
    p=t['kv']['prefix'];lp=t['kv']['meta']['lp'];n=len(p);ids=torch.tensor([p],device=device)
    return dict(input_ids=ids,attention_mask=torch.ones_like(ids),latent_positions=torch.tensor([lp],device=device),answer_position=torch.tensor([n-1],device=device),seq_lengths=torch.tensor([n],device=device))

def run_trial(mode,model,chain,w,proj,context,worlds,device):
    need(1<=len(worlds)<=4,'world cap');events=[];prompts=[];cache=None;sync(device);start=time.monotonic_ns()
    try:
        for wi,world in enumerate(worlds):
            need(4<=len(world['trace'])<=72 and len(world['trace'])%4==0,'trace cap')
            for ti,t in enumerate(world['trace']):
                if t['token_index']==0:
                    need(cache is None,'prior prompt not disposed');sync(device);ts=time.monotonic_ns();cache=TimedCache(mode,model,chain,w,proj,context);sync(device);alloc=time.monotonic_ns()-ts
                b=batch(t,device);logits,ev=cache.forward(b,t['coords'],t['semantic'],tuple(t['authority']));need(ev['token']==t['token'],'matched argmax changed');events.append(dict(world=wi,index=ti,**ev))
                if t['token_index']==3:
                    sync(device);ts=time.monotonic_ns();cache.close();sync(device);dispose=time.monotonic_ns()-ts;need(cache.cleared(),'cache disposal');cache=None;prompts.append(dict(world=wi,index=ti-3,allocation_ns=alloc,disposal_ns=dispose))
        need(cache is None,'unterminated replay')
    finally:
        if cache is not None:cache.close()
    sync(device);return dict(mode=mode,wall_ns=time.monotonic_ns()-start,events=events,prompts=prompts)

@torch.no_grad()
def matched_panel(model,chain,w,proj,context,worlds,device,orders=ORDER):
    need(1<=len(orders)<=2,'trial cap');warm=[dict(trace=worlds[0]['trace'][:4])]
    for mode in MODES:run_trial(mode,model,chain,w,proj,context,warm,device)
    out=[]
    for i,order in enumerate(orders):
        need(set(order)==set(MODES) and len(order)==3,'trial order')
        for mode in order:
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            baseline=(torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device)) if device.type=='cuda' else (None,None)
            row=run_trial(mode,model,chain,w,proj,context,worlds,device);row.update(repeat=i,start_allocated_bytes=baseline[0],start_reserved_bytes=baseline[1],peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None);out.append(row)
    return out
