"""Full-cue static auxiliary address candidate. No semantic or mutable authority."""
import sys,time
from dataclasses import replace
import torch
from residual_r10a import need,sha,digest,make_bulk,req
from reentry import Evidence,Result
from task_r10c import MAX_GROUP,us
MASK=(1<<64)-1
C=(0x517cc1b727220a95,0x2545f4914f6cdd1d,0x369dea0f31a53f85)

def fingerprint(cue):
    need(type(cue) is bytes and len(cue)==24,'fingerprint cue geometry')
    k=0
    for i,c in enumerate(C):k^=(int.from_bytes(cue[i*8:i*8+8],'little')*c)&MASK
    return k if k<1<<63 else k-(1<<64)

def keys(prefix):
    need(sys.byteorder=='little' and prefix.dtype==torch.uint8 and prefix.ndim==2 and prefix.shape[1]==24,'fingerprint tensor geometry')
    w=prefix.contiguous().view(torch.int64)
    return ((w[:,0]*C[0])^(w[:,1]*C[1])^(w[:,2]*C[2])).contiguous()

class TaskTable:
    """Owner-serialized, static full pages only. Table is owned by h's buffers.
    Fingerprint all three ordered 8-byte words; exact verification uses all 24 bytes.
    No unbounded collision search; no read on incomplete/ambiguous cue.
    """
    @torch.no_grad()
    def __init__(self,h):
        self.h=h;self.v=h.snapshot();need(self.v.floor==0 and self.v.watermark==h.capacity and self.v.tail==0,'static full archive')
        p=h.raw.reshape(-1,32)[:,:24].contiguous();k=keys(p)
        order=torch.argsort(k,stable=True)
        for name,t in [('task_key',k[order].contiguous()),('task_prefix',p[order].contiguous()),('task_slot',order.contiguous())]:h.register_buffer(name,t,persistent=False)
        self.names=('task_key','task_prefix','task_slot','raw','source','tags')
        self.guard=tuple((name,h._buffers[name],h._buffers[name]._version) for name in self.names)
        self.n=len(order);self.bytes=sum(h._buffers[k].numel()*h._buffers[k].element_size() for k in self.names[:3]);self.max_group=MAX_GROUP
    def live(self):
        h=self.h;h._live()
        return h.v==self.v and all(h._buffers.get(k) is t and t._version==v for k,t,v in self.guard)
    @torch.no_grad()
    def read(self,q,cue):
        h=self.h;t=time.perf_counter_ns();n=pages=0
        def result(status,e=None):return Result(status,q.serial,h.v,n,pages,1 if pages else 0,e)
        if not self.live() or q.view!=self.v or q.byte_position!=self.v.watermark:return result('REVOKED')
        if type(cue) is not bytes or len(cue)!=24:return result('MISS')
        # Reserve worst-case search and collision verification work before executing.
        bound=self.n.bit_length()+2*MAX_GROUP+1
        if q.remaining_nodes<bound or q.remaining_pages<1 or q.remaining_bytes<16 or q.remaining_injection<512 or q.length!=16 or q.remaining_ms<=0:return result('BUDGET')
        key=fingerprint(cue)
        j=int(torch.searchsorted(h.task_key,key));n=self.n.bit_length()
        hi=min(j+MAX_GROUP+1,self.n);ks=h.task_key[j:hi];n+=len(ks)
        count=int((ks==key).sum())
        if count==0:return result('MISS')
        if count>MAX_GROUP:return result('BUDGET') # no scanning oversized group
        # All full prefix comparisons counted, metadata not additional raw page reads.
        u=torch.frombuffer(bytearray(cue),dtype=torch.uint8);match=(h.task_prefix[j:j+count]==u).all(1);n+=count
        if int(match.sum())!=1:return result('MISS') # ambiguous or absent, never arbitrary choice
        slot=int(h.task_slot[j+int(match.to(torch.int64).argmax())]);a=slot*32;end=a+32;pages=1
        pair=h.read_exact(a,end)
        if pair is None:return result('EVICTED')
        data,origin=pair;sid=int(origin[-1])
        if data[:24]!=cue or sid<=0 or not bool((origin==sid).all()):return result('REVOKED')
        payload=data[-16:];code=h.encode_evidence(torch.tensor([list(payload)],dtype=torch.long)).float().cpu().contiguous()
        e=Evidence(h._source(sid),q.view.revision,end-16,end,'external',payload,sha(payload),code,digest(code))
        # Independent actual HARP validator, under this owner's frozen evidence authority.
        if not h.validate(q.view,e) or not self.live():return result('REVOKED')
        return result('BUDGET') if us(t)>=q.remaining_ms*1000 else result('FOUND',e)


def collision(i,desired=0):
    # Deliberate algebraic collisions, not claims of cryptographic resistance.
    a=i; b=0; d=((desired^((a*C[0])&MASK))*pow(C[2],-1,1<<64))&MASK
    return b''.join(x.to_bytes(8,'little') for x in (a,b,d))

def stress(base,centers):
    a=b'A'*24+b'x'*8; b=[collision(i)+b'y'*8 for i in range(1,6)];c=b'Q'*24+b'w'*8
    # Small same-fingerprint group with unique full prefixes; absent collision must MISS.
    t=[collision(i,7)+b'z'*8 for i in (11,12)]
    raw=a+a+b''.join(b)+c+b''.join(t);h=make_bulk(len(raw),base,centers);v=h.full_prefill(torch.tensor([list(raw)],dtype=torch.long));tab=TaskTable(h);q=req(h,torch.zeros(1,128),target=-999,length=16,nodes=40,pages=1)
    need(tab.read(q,a[:24]).status=='MISS','duplicate');need(tab.read(q,b[0][:24]).status=='BUDGET','overflow');need(tab.read(q,b'N'*24).status=='MISS','absent');need(tab.read(q,c[:23]).status=='MISS','partial');need(tab.read(replace(q,remaining_nodes=0),c[:24]).status=='BUDGET','node budget');need(tab.read(replace(q,remaining_pages=0),c[:24]).status=='BUDGET','page budget');need(tab.read(replace(q,view=replace(v,revision=v.revision+1)),c[:24]).status=='REVOKED','stale view');need(tab.read(q,c[:24]).status=='FOUND','unique')
    x=tab.read(q,t[1][:24]);need(x.status=='FOUND' and x.evidence.end==len(raw),'bounded collision exact verification');need(tab.read(q,collision(13,7)).status=='MISS','absent colliding prefix')
    h.task_prefix[0,0]^=1;need(tab.read(q,c[:24]).status=='REVOKED','table mutation')
    h2=make_bulk(len(raw),base,centers);h2.full_prefill(torch.tensor([list(raw)],dtype=torch.long));tab2=TaskTable(h2);h2.append_committed(torch.tensor([[65]],dtype=torch.long));q2=req(h2,torch.zeros(1,128),target=-999,length=16,nodes=40,pages=1);need(tab2.read(q2,c[:24]).status=='REVOKED','archive append invalidation')
    return 12
