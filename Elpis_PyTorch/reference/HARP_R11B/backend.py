"""R6A trainable PyTorch HARP. One serialized owner, volatile state, no AAC."""
import hashlib, math, time, threading
import torch
from torch import nn
from torch.nn import functional as F
from attention import Attention
from reentry import View, Request, Evidence, Result

def need(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(t): return sha(t.detach().contiguous().cpu().numpy().tobytes())

class HARP(nn.Module):
    page=32; width=32; radix=4
    def __init__(self,capacity=10485760):
        super().__init__();need(type(capacity) is int and capacity>=32 and capacity%32==0,'aligned capacity')
        self.capacity=capacity; self.n=capacity//32
        self.embed=nn.Embedding(256,32)
        self.pos=nn.Parameter(torch.zeros(4,32));self.tree_pos=nn.Parameter(torch.zeros(4,32))
        self.page_att=Attention(32,4);self.tree_att=Attention(32,4)
        self.page_norm=nn.RMSNorm(32);self.tree_norm=nn.RMSNorm(32)
        self.page_ff=nn.Sequential(nn.Linear(32,64,bias=False),nn.SiLU(),nn.Linear(64,32,bias=False))
        self.tree_ff=nn.Sequential(nn.Linear(32,64,bias=False),nn.SiLU(),nn.Linear(64,32,bias=False))
        self.query_proj=nn.Linear(128,32,bias=False);self.code_proj=nn.Linear(32,128,bias=False)
        self.register_buffer('raw',torch.zeros(capacity,dtype=torch.uint8),persistent=False)
        self.register_buffer('source',torch.zeros(capacity,dtype=torch.int64),persistent=False)
        self.register_buffer('tags',torch.full((self.n,),-1,dtype=torch.int64),persistent=False)
        self.level_names=[];n=self.n
        while True:
            i=len(self.level_names);name=f'level_{i}';self.level_names.append(name)
            self.register_buffer(name,torch.zeros(n,32),persistent=False)
            self.register_buffer(f'valid_{i}',torch.zeros(n,dtype=torch.bool),persistent=False)
            if n==1:break
            n=(n+3)//4
        self.v=View(0,0,0,0,0);self.started=False;self.poison=False;self.owner=threading.get_ident();self.sources={};self.source_order=[];self.source_head=0
        self.stats=dict(full_prefill=0,external_appends=0,committed_appends=0,page_encodes=0,parent_encodes=0,seals=0,queries=0,scored_nodes=0,read_pages=0)
        self._version=None
    def _live(self):
        need(threading.get_ident()==self.owner and not self.poison,'owner poisoned or wrong thread')
        if self.started:need(self._version==tuple(p._version for p in self.parameters()),'weights changed; new explicit context required')
    def bank(self,i):return getattr(self,self.level_names[i])
    def valid(self,i):return getattr(self,f'valid_{i}')
    def _pool(self,t,mask,tree=False):
        pos=self.tree_pos if tree else self.pos;norm=self.tree_norm if tree else self.page_norm;att=self.tree_att if tree else self.page_att;ff=self.tree_ff if tree else self.page_ff
        # All rows supplied here have at least one valid child. Mask keys; mask output aggregation.
        z=t+pos;u=norm(z);z=z+att(u,u,mask[:,None,None,:]);z=z+ff(norm(z));return (z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
    def encode_page(self,ids,mask):
        x=self.embed(ids.long()).reshape(-1,4,8,32);m=mask.reshape(-1,4,8);t=(x*m[...,None]).sum(2)/m.sum(2,keepdim=True).clamp_min(1)
        return self._pool(t,m.any(2))
    def compose(self,children,mask):return self._pool(children,mask,True)
    def project_query(self,z):return F.normalize(self.query_proj(z),dim=-1,eps=1e-8)
    def encode_evidence(self,ids):
        need(ids.ndim==2 and 0<ids.shape[1]<=32,'evidence geometry');n=ids.shape[1];m=torch.arange(32,device=ids.device)[None,:]<n;m=m.expand(len(ids),-1)
        return self.code_proj(self.encode_page(F.pad(ids,(0,32-n)),m)).tanh()
    def _bytes(self,x,one=False):
        need(isinstance(x,torch.Tensor) and x.device==self.raw.device and x.dtype==torch.long and x.ndim==2 and x.shape[0]==1 and 0<x.numel()<=self.capacity and (not one or x.numel()==1) and ((x>=0)&(x<=255)).all(),'byte geometry')
    def _parents(self,ids):
        for level in range(1,len(self.level_names)):
            ids=(ids//4).unique(sorted=True);child=ids[:,None]*4+torch.arange(4,device=ids.device);safe=child.clamp_max(len(self.bank(level-1))-1);m=(child<len(self.bank(level-1)))&self.valid(level-1)[safe]
            # every changed parent remains live under append-only/page eviction
            need(m.any(1).all(),'empty parent');
            for k in range(0,len(ids),4096):
                j=ids[k:k+4096];a=safe[k:k+4096];v=m[k:k+4096];self.bank(level)[j]=self.compose(self.bank(level-1)[a],v);self.valid(level)[j]=True
            self.stats['parent_encodes']+=len(ids)
    @torch.no_grad()
    def _append(self,x,external,initial=False):
        self._live();self._bytes(x,not external);need(initial== (not self.started),'prefill boundary');old=self.v;start=old.watermark;end=start+x.numel();rev=old.revision+int(external)
        # Whole-page eviction: at most 31 extra old bytes retired to avoid two absolute pages sharing a slot.
        floor=max(0,((end+31)//32-self.n)*32);sid=rev if external else -1
        try:
            if external:self.sources[sid]=(start,end,digest(x.to(torch.uint8)));self.source_order.append(sid)
            # At most capacity bytes in an append; write only new byte range (wrap permitted).
            p=start%self.capacity;a=min(x.numel(),self.capacity-p);flat=x.reshape(-1).to(torch.uint8)
            self.raw[p:p+a]=flat[:a];self.source[p:p+a]=sid
            if a<len(flat):self.raw[:len(flat)-a]=flat[a:];self.source[:len(flat)-a]=sid
            first=max(start//32,floor//32);last=(end-1)//32
            absolute=torch.arange(first,last+1,device=x.device);physical=absolute%self.n
            # Physical bytes beyond end of the new tail belong to evicted generation; clear them.
            if end%32:
                tail=end%self.capacity;stop=min(self.capacity,tail+32-end%32);self.raw[tail:stop]=0;self.source[tail:stop]=0
            for i in range(0,len(physical),4096):
                j=physical[i:i+4096];ap=absolute[i:i+4096];m=ap[:,None]*32+torch.arange(32,device=x.device)<end
                self.bank(0)[j]=self.encode_page(self.raw.view(-1,32)[j],m);self.valid(0)[j]=True;self.tags[j]=ap
            self.stats['page_encodes']+=len(physical);self._parents(physical)
            while self.source_head<len(self.source_order):
                s=self.source_order[self.source_head]
                if self.sources[s][1]>floor:break
                del self.sources[s];self.source_head+=1
            # Bound metadata without a full history sweep on queries. Compaction is amortized on external append only.
            if external and self.source_head>=1024 and self.source_head*2>=len(self.source_order):
                self.source_order=self.source_order[self.source_head:];self.source_head=0
            self.v=View(old.epoch+1,end,floor,rev,end%32);self.started=True;self._version=tuple(p._version for p in self.parameters())
            self.stats['full_prefill' if initial else 'external_appends' if external else 'committed_appends']+=1
            return self.v
        except BaseException:self.poison=True;raise
    def full_prefill(self,x):return self._append(x,True,True)
    def append_external(self,x):return self._append(x,True)
    def append_committed(self,b):return self._append(b,False)
    def snapshot(self):self._live();return self.v
    def seal(self):
        self._live();need(self.started,'not started');v=self.v;self.v=View(v.epoch+1,v.watermark,v.floor,v.revision,0);self.stats['seals']+=1;return self.v
    def read_exact(self,a,b):
        # Independent audit accessor; never used to select an address.
        self._live();v=self.v
        if not (v.floor<=a<b<=v.watermark and b-a<=32):return None
        p=torch.arange(a,b,device=self.raw.device);i=p%self.capacity
        if not torch.equal(self.tags[(p//32)%self.n],p//32):return None
        return bytes(self.raw[i].tolist()),self.source[i].clone()
    def _source(self,s):return 'generated' if s==-1 else f'external:{s}'
    @torch.no_grad()
    def query(self,q):
        self._live();v=self.v;self.stats['queries']+=1;n=0;pages=0;clock=time.perf_counter()
        def result(status,e=None):return Result(status,q.serial,v,n,pages,1 if n else 0,e)
        if q.view!=v:return result('REVOKED')
        if not self.started:return result('MISS')
        if q.remaining_pages<1 or q.remaining_bytes<q.length or q.remaining_injection<512 or not 0<q.length<=32 or q.remaining_ms<=0:return result('BUDGET')
        z=q.query_state;need(z.shape==(1,128) and z.dtype==torch.float32 and z.device==self.raw.device and torch.isfinite(z).all(),'query geometry');key=self.project_query(z).reshape(-1);idx=0
        # Greedy radix-4 descent. No target access, no dense score array, no full-history sweep.
        for level in range(len(self.level_names)-2,-1,-1):
            c=torch.arange(idx*4,min(idx*4+4,len(self.bank(level))),device=key.device);c=c[self.valid(level)[c]]
            if not len(c):return result('MISS')
            if n+len(c)>q.remaining_nodes or (time.perf_counter()-clock)*1000>=q.remaining_ms:return result('BUDGET')
            n+=len(c);self.stats['scored_nodes']+=len(c);scores=F.normalize(self.bank(level)[c],dim=-1,eps=1e-8)@key;idx=int(c[scores.argmax()])
        if len(self.level_names)==1:
            if q.remaining_nodes<1:return result('BUDGET')
            n=1;self.stats['scored_nodes']+=1
        a=int(self.tags[idx])*32;b=min(a+32,v.watermark);pages=1;self.stats['read_pages']+=1
        pair=self.read_exact(a,b)
        if pair is None:return result('EVICTED')
        data,ids=pair
        # Return the latest homogeneous provenance run in the selected page, bounded by length.
        sid=int(ids[-1]);j=len(data)-1
        while j>0 and int(ids[j-1])==sid:j-=1
        a=b-min(q.length,len(data)-j);payload=data[a-(b-len(data)):]
        code=self.encode_evidence(torch.tensor([list(payload)],device=key.device)).float().cpu().contiguous();e=Evidence(self._source(sid),v.revision,a,b,'generated' if sid==-1 else 'external',payload,sha(payload),code,digest(code))
        if (time.perf_counter()-clock)*1000>=q.remaining_ms:return result('BUDGET')
        return result('FOUND',e)
    @torch.no_grad()
    def validate(self,view,e):
        self._live()
        if view!=self.v or type(e) is not Evidence or e.revision!=view.revision or not 0<e.end-e.start<=32:return False
        x=self.read_exact(e.start,e.end)
        if x is None:return False
        payload,ids=x;sid=int(ids[0]);kind='generated' if sid==-1 else 'external'
        if sid==0 or not bool((ids==sid).all()) or e.source!=self._source(sid) or e.kind!=kind or e.payload!=payload or e.digest!=sha(payload):return False
        if sid!=-1:
            info=self.sources.get(sid)
            if info is None or not info[0]<=e.start<e.end<=info[1]:return False
        if not isinstance(e.code,torch.Tensor) or e.code.shape!=(1,128) or e.code.dtype!=torch.float32 or e.code.device.type!='cpu' or not torch.isfinite(e.code).all():return False
        want=self.encode_evidence(torch.tensor([list(payload)],device=self.raw.device)).float().cpu()
        return e.code_digest==digest(e.code) and torch.equal(want,e.code)
    def tensor_bytes(self):return sum(t.numel()*t.element_size() for t in self.buffers())
