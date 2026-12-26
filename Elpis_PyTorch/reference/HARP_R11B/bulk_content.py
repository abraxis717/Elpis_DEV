"""R8H: vectorized initial posting publication, exact frozen geometry."""
import torch
from lean_content import LeanHARP
from path_content import make_variant
from backend import need

class BulkHARP(LeanHARP):
    def __init__(self,capacity,centers,depth=8):
        super().__init__(capacity,centers,depth)
        self.stats.update(bulk_initial_pages=0,bulk_initial_buckets=0,singleton_byte_checks=0)
    def _bytes(self,x,one=False):
        if not one:return super()._bytes(x,one)
        need(isinstance(x,torch.Tensor) and x.device==self.raw.device and x.dtype==torch.long and x.shape==(1,1),'byte geometry')
        need(0<=int(x[0,0])<=255,'byte geometry')
        self.stats['singleton_byte_checks']+=1
    def _parents(self,ids):
        if self.started or len(ids)<=1:return super()._parents(ids)
        need(self.v.watermark==0 and bool((self.membership==-1).all()) and bool((self.counts==0).all()),'initial state')
        dest=[]
        for j in range(0,len(ids),4096):
            chunk=ids[j:j+4096];keys=self.routing_keys(chunk);self.scalar[chunk]=keys[:,self.coord];dest.append(self.assign(keys))
        dest=torch.cat(dest);n=len(ids)
        order=torch.argsort(ids,stable=True)
        order=order[torch.argsort(self.scalar[ids[order]],stable=True)]
        order=order[torch.argsort(dest[order],stable=True)]
        a=ids[order];bs=dest[order]
        counts=torch.bincount(bs,minlength=self.k);starts=counts.cumsum(0)-counts
        self.counts.copy_(counts);self.membership[a]=bs;self.slot[a]=torch.arange(n,device=a.device)-starts[bs]
        for l,off in enumerate(self.offset):
            m=4**(l+1);self.occupancy[off:off+m]=counts.reshape(m,-1).sum(1)
        s=self.scalar[a];same=bs[1:]==bs[:-1];self.boundary[a]=0.
        self.boundary[a[1:][same]]=(s[1:][same].double()+s[:-1][same].double())*.5
        sizes=torch.where(counts>0,counts.clamp_min(4),counts);offsets=sizes.cumsum(0)-sizes
        arena=torch.full((int(sizes.sum()),),-1,dtype=torch.long,device=a.device)
        arena[offsets[bs]+self.slot[a]]=a
        nonempty=torch.where(counts>0)[0].tolist();lengths=sizes[sizes>0].tolist()
        for b,p in zip(nonempty,arena.split(lengths)):
            self._buffers[f'post_{b}']=p.clone()
        self.stats['prefix_encodes']+=n;self.stats['assign_scores']+=n*self.depth*4
        self.stats['posting_adds']+=n;self.stats['posting_grows']+=len(nonempty);self.stats['terminal_sorts']+=int((counts>1).sum())
        self.stats['bulk_initial_pages']+=n;self.stats['bulk_initial_buckets']+=len(nonempty)

def make_bulk(cap,base,centers,depth=8):
    h=make_variant(BulkHARP,cap,base,centers,depth);h.bind_graph();return h
