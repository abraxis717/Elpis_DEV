"""Single byte-native inference core. No HARP, TBCC worker or teacher invocation."""
import copy, math
import torch
from torch import nn
from torch.nn import functional as F
WIDTH=128
def need(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def classes():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from elpis_tower.config import Geometry
    from elpis_tower.components.ersa import Block,State
    from elpis_tower.components.substrate import Dense
    from elpis_tower.components.ersa.kernel import ERSAMixer,delta_step,read_cells
    class PartitionedMixer(ERSAMixer):
        # Reserved columns 0,1,2 are absent from every recurrent key/query.
        def signals(self,x,tail):
            q,k,v,r,e,w,o,t=super().signals(x,tail)
            def active(z):
                z=torch.cat((torch.zeros_like(z[...,:3]),z[...,3:]),-1);return z/z.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            return active(q),active(k),v,r,e,w,o,t
        def forward(self,x,state,tail):
            active=torch.cat((torch.zeros_like(state[...,:3]),state[...,3:]),-1)
            y,c,t=super().forward(x,active,tail)
            return y,torch.cat((state[...,:3],c[...,3:]),-1),t
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.g=Geometry(dim=WIDTH,layers=1,heads=4,key=32,value=32,conv=4,local_width=256,expert_width=128,vocab=256,chunk=64);self.embed=nn.Embedding(256,WIDTH);self.blocks=nn.ModuleList([Block(self.g)]);self.blocks[0].ersa=PartitionedMixer(WIDTH,heads=4,key_dim=32,value_dim=32,conv_kernel=4,kernel='chunked',scan_block=64);self.writer=nn.Sequential(nn.LayerNorm(2*WIDTH),nn.Linear(2*WIDTH,128),nn.Tanh());self.qatt=nn.Linear(WIDTH,1,bias=False);self.query=nn.Sequential(nn.LayerNorm(2*WIDTH),nn.Linear(2*WIDTH,128),nn.Tanh());self.apra=nn.Sequential(nn.RMSNorm(WIDTH+256),nn.Linear(WIDTH+256,256),nn.SiLU(),nn.Linear(256,WIDTH,bias=False));self.norm=nn.RMSNorm(WIDTH);self.substrate=Dense(WIDTH,256);self.final=nn.RMSNorm(WIDTH)
            nn.init.normal_(self.embed.weight,std=.02);m=self.blocks[0].ersa;nn.init.zeros_(m.gates.bias);m.gates.bias.data.view(4,-1)[:,0]=-1.5;m.og.bias.data.fill_(2.);m.conv.weight.data[:,0,-1].add_(1.)
            self.register_buffer('walsh',torch.tensor([[(-1. if ((i & (k+1)).bit_count() & 1) else 1.) for i in range(WIDTH)] for k in range(6)])/math.sqrt(6),persistent=False)
        def new_state(self,b=1):return State(self,b)
        def encode(self,x,s):
            need(x.ndim==2 and 0<x.shape[1]<=64 and x.shape[0]==s.batch,'byte geometry');z=self.embed(x);z,c,t=self.blocks[0](z,s.cells[0],s.tails[0]);s.cells=[c];s.tails=[t];s.position+=x.shape[1];return z
        def write(self,p):
            h=self.encode(p,self.new_state(len(p)));return self.writer(torch.cat((h.mean(1),h[:,-1]),-1))
        def orient(self,x,s):
            h=self.encode(x,s);a=self.qatt(F.layer_norm(h,(WIDTH,))).softmax(1);return h[:,-1],self.query(torch.cat((h.mean(1),(a*h).sum(1)),-1))
        def decide(self,h,q,c,coords,hops=2):
            # Same train/inference operator; a transient native direction precedes recurrence.
            z=h+.125*h.square().mean(-1,keepdim=True).sqrt()*(coords@self.walsh)
            for _ in range(hops):z=z+.5*self.apra(torch.cat((z,c,c*q),-1))
            return F.linear(self.final(z+self.substrate(self.norm(z))),self.embed.weight)
        def put(self,s,i,c):
            need(i in (0,1,2) and c.shape==(s.batch,128),'reserved address');a=s.cells[0];k=a.new_zeros(s.batch,4,32);k[...,i]=1;g=a.new_ones(s.batch,4);s.cells=[delta_step(a,k,c.reshape(s.batch,4,32),retain=g,erase=g,write=g)]
        def get(self,s,i):
            a=s.cells[0];k=a.new_zeros(s.batch,4,32);k[...,i]=1;return read_cells(a,k).reshape(s.batch,128)
        def reset_active(self,s):
            # Explicit new-request boundary; not a claim of uninterrupted stream retention.
            c=s.cells[0];s.cells=[torch.cat((c[...,:3],torch.zeros_like(c[...,3:])),-1)];s.tails=[torch.zeros_like(s.tails[0])];s.position=0
    return Model

class Core(nn.Module):
    """One module; first hop always, optional learned bounded correction."""
    def __init__(self):
        super().__init__();self.backbone=classes()();self.correction=copy.deepcopy(self.backbone.apra)
    def read(self,z):
        m=self.backbone;return F.linear(m.final(z+m.substrate(m.norm(z))),m.embed.weight)
    def decision(self,h,profile,code=None):
        need(profile in ('one','fixed'),'profile');m=self.backbone
        c=torch.zeros_like(h) if code is None else code
        q=torch.zeros_like(h) if code is None else m.query(torch.cat((h,h),-1))
        z=h+.5*m.apra(torch.cat((h,c,c*q),-1))
        if profile=='fixed':
            d=.5*self.correction(torch.cat((z,z,z),-1));rms=lambda x:x.square().mean(-1,keepdim=True).clamp_min(1e-20).sqrt();ratio=rms(d)/rms(z);z=z+d*(.125/ratio).clamp(max=1.)
        return self.read(z)

class Session:
    """Serialized owner. Ingress only at explicit boundaries; generated bytes never use it.
    Caller owns returned logits, but not state or ticket internals. No crash atomicity claim.
    """
    def __init__(self,core,batch=1,profile='one'):
        need(not core.training and all(not p.requires_grad for p in core.parameters()),'frozen eval core');need(batch>0 and profile in ('one','fixed'),'session geometry')
        self.core=core;self.profile=profile;self._s=core.backbone.new_state(batch);self._h=None;self._pending=None;self._last_id=-1;self._has_code=False;self.admissions=0;self.observed=0;self.commits=0;self.corrections=0;self.discards=0
    @property
    def position(self):return self._s.position
    def _clone(self):
        s=copy.copy(self._s);s.cells=[x.clone() for x in self._s.cells];s.tails=[x.clone() for x in self._s.tails];return s
    def _bytes(self,x):
        need(isinstance(x,torch.Tensor) and x.device.type=='cpu' and x.dtype==torch.long and x.ndim==2 and x.shape[0]==self._s.batch and x.shape[1]>0 and ((x>=0)&(x<256)).all(),'byte packet')
    @torch.no_grad()
    def admit(self,packet_id,x,code=None):
        need(self._pending is None and type(packet_id) is int and packet_id>self._last_id,'ingress boundary or duplicate');self._bytes(x)
        if code is not None:need(isinstance(code,torch.Tensor) and code.device.type=='cpu' and code.dtype==torch.float32 and code.shape==(self._s.batch,128) and torch.isfinite(code).all(),'ingress code')
        s=self._clone();m=self.core.backbone
        for i in range(0,x.shape[1],64):h=m.encode(x[:,i:i+64],s)[:,-1]
        if code is not None:
            # Exact protected storage, not repeated encoding or retrieval.
            s.cells[0][...,0]=code.reshape(self._s.batch,4,32)
        need(s.position==self.position+x.shape[1] and torch.isfinite(s.cells[0]).all() and torch.isfinite(h).all(),'admission state')
        self._s=s;self._h=h;self._last_id=packet_id;self._has_code=self._has_code or code is not None;self.admissions+=1;self.observed+=x.shape[1]
    @torch.no_grad()
    def prepare(self):
        need(self._h is not None and self._pending is None,'prepare boundary');c=self.core.backbone.get(self._s,0) if self._has_code else None
        l=self.core.decision(self._h,self.profile,c);need(torch.isfinite(l).all(),'finite logits');ticket=object();self._pending=ticket;self.corrections+=int(self.profile=='fixed');return ticket,l.clone()
    def discard(self,ticket):
        need(ticket is not None and ticket is self._pending,'stale discard');self._pending=None;self.discards+=1
    @torch.no_grad()
    def commit(self,ticket,b):
        need(ticket is not None and ticket is self._pending,'stale commit');self._bytes(b);need(b.shape[1]==1,'one committed byte')
        s=self._clone();h=self.core.backbone.encode(b,s)[:,-1];need(s.position==self.position+1 and torch.isfinite(h).all() and torch.isfinite(s.cells[0]).all(),'commit state');need(torch.equal(s.cells[0][...,:3],self._s.cells[0][...,:3]),'protected columns');self._s=s;self._h=h;self._pending=None;self.commits+=1
    def state_bytes(self):return self._s.nbytes()+(0 if self._h is None else self._h.numel()*self._h.element_size())
