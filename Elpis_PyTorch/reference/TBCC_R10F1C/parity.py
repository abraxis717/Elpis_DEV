"""One incremental candidate, one slot oracle, one original readout; all on one owner frame."""
import torch
from incremental_live import Incremental
from live_slots import Slots,TOL
from coexist import mixed_forward
import diagnostic as diag
from original_science import need

class Pair:
    def __init__(self,model,chain,w,proj,context):
        self.model=model;self.chain=chain;self.w=w;self.proj=proj
        self.inc=Incremental(model,w,proj,context)
        try:self.old=Slots(model,chain,w,proj,context)
        except BaseException:self.inc.close();raise
    def close(self):
        self.inc.close();self.old.close()
    def cleared(self):
        a=self.inc;o=self.old
        return a.closed and o.closed and a.n==o.count==0 and a.key is None and o.key is None and not a.prefix and not o.prefix and not a.lp and not o.lp and not any(bool(t.any()) for t in (a.kv,a.last,a.boundary,o.slots))
    @torch.no_grad()
    def forward(self,b,coords,sem,key):
        try:
            got,m=self.inc.forward(b,coords,sem,key);old,om=self.old.forward(b,coords,sem,key)
            ref=mixed_forward(self.model,self.chain,b,coords,self.w,self.proj,sem)[0] if sem is not None else diag.forward(self.model,self.chain,b,torch.tensor([coords],device=self.w.device),self.w,.25)
            need(got.shape==old.shape==ref.shape and got.ndim==2 and got.shape[0]==1 and all(bool(torch.isfinite(t).all()) for t in (got,old,ref)),'full vocabulary geometry')
            a,r,e=int(got.argmax()),int(ref.argmax()),int(old.argmax());er=float((got-ref).abs().max());eo=float((got-old).abs().max());so=float((old-ref).abs().max())
            need(a==r==e and max(er,eo,so)<=TOL and m['reason']==om['reason'],f'live incremental parity: {m}, errors={(er,eo,so)}, argmax={(a,r,e)}')
            need(not bool(self.inc.kv[:,:,:,self.inc.n:,:].any()),'stale cache tail')
            n=m['n'];return got,dict(meta=m,slot=om,error=er,e1_error=eo,slot_original_error=so,cached_argmax=a,reference_argmax=r,e1_argmax=e,prefix=b['input_ids'][0,:n].tolist(),suffix_zero_checked=True)
        except BaseException:self.close();raise
