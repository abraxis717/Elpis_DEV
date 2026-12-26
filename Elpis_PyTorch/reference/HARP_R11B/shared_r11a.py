"""Owner-serialized, bounded shared access to ONE existing HARP.
No threads, device-specific code, residual writer, model replacement or new semantic authority.
The owner supplies committed observation prefixes; a read never publishes one.
"""
from dataclasses import dataclass, replace
from time import perf_counter_ns

ROLES=("Observe","Orient","Decide","Act")
MAX_LANES=4
MAX_READY=4

@dataclass(frozen=True,eq=False)
class Lane:
    scope:int
    branch:int
    view:object

@dataclass(frozen=True)
class Intent:
    role:str
    lane:Lane
    minimum:int
    frontier:int
    mode:str
    request:object

@dataclass(frozen=True)
class Reply:
    status:str
    basis:int
    result:object=None

class SharedAccess:
    def __init__(self,h,capture,literal=None):
        self.h=h
        self.capture=capture
        self.literal=literal
        self.view=h.snapshot()
        self.lanes={}
        self.active=None
        self.counts=dict(publications=0,captures=0,native_calls=0,literal_calls=0,
                         groups=0,logical_reads=0,fanout_saved=0,deferrals=0,revocations=0)

    def sync(self):
        v=self.h.snapshot()
        if v!=self.view:
            self.view=v
            self.lanes.clear()
            self.active=None
        return v

    def open(self,scope,branch):
        v=self.sync()
        if type(scope) is not int or type(branch) is not int:
            raise ValueError("lane identity")
        if len(self.lanes)>=MAX_LANES:
            raise ValueError("lane capacity")
        if any(s.scope==scope for s in self.lanes):
            raise ValueError("scope already open")
        s=Lane(scope,branch,v)
        self.lanes[s]=()
        return s

    def close(self,s):
        self.sync()
        if s not in self.lanes:
            return False
        del self.lanes[s]
        if self.active is not None and self.active[0] is s:
            self.active=None
        return True

    def publish(self,s,cue):
        self.sync()
        if s not in self.lanes or s.view!=self.view or type(cue) is not bytes or not 1<=len(cue)<=24:
            return False
        old=self.lanes[s]
        if old and (len(cue)<=len(old[-1]) or not cue.startswith(old[-1])):
            return False
        # Bound retained observation bases; not a new archive or persistent index.
        self.lanes[s]=(old+(cue,))[-2:]
        self.counts["publications"]+=1
        return True

    def _ready(self,i):
        q=i.request
        if i.role not in ROLES or i.mode not in ("native","literal"):
            return Reply("INVALID",0),None
        if i.lane not in self.lanes or i.lane.view!=self.view or q.view!=self.view or q.byte_position!=self.view.watermark:
            self.counts["revocations"]+=1
            return Reply("REVOKED",0),None
        if not (type(i.minimum) is int and type(i.frontier) is int and 1<=i.minimum<=i.frontier<=24):
            return Reply("INVALID",0),None
        if q.target!=-999 or q.length!=16:
            return Reply("INVALID",0),None
        if (q.remaining_nodes<1 or q.remaining_pages<1 or q.remaining_bytes<16 or
                q.remaining_injection<512 or not 0<q.remaining_ms< float("inf")):
            return Reply("BUDGET",0),None
        if i.mode=="literal" and self.literal is None:
            return Reply("UNAVAILABLE",0),None
        if i.mode=="literal" and not self.literal.live():
            self.counts["revocations"]+=1
            return Reply("REVOKED",0),None
        minimum=max(i.minimum,24 if i.mode=="literal" else 1)
        cue=next((x for x in reversed(self.lanes[i.lane]) if minimum<=len(x)<=i.frontier),None)
        if cue is None:
            self.counts["deferrals"]+=1
            return Reply("DEFERRED",0),None
        # Exact compatibility: no grouping distinct latent identities, views, scope,
        # basis, query mode or budget. Never wait for new work to form a batch.
        key=(i.lane,i.mode,cue,id(q.query_state),q.length,q.remaining_nodes,
             q.remaining_pages,q.remaining_bytes,q.remaining_injection,q.remaining_ms)
        return None,key

    def read_many(self,intents):
        start=perf_counter_ns()
        self.sync()
        intents=tuple(intents)
        if not 1<=len(intents)<=MAX_READY:
            raise ValueError("ready set bound")
        if len({i.request.serial for i in intents})!=len(intents):
            raise ValueError("duplicate serial")
        self.counts["logical_reads"]+=len(intents)
        out=[None]*len(intents)
        groups={}
        for j,i in enumerate(intents):
            reply,key=self._ready(i)
            if reply is not None:out[j]=reply
            else:groups.setdefault(key,[]).append(j)
        for key,js in groups.items():
            first=intents[js[0]]
            q=first.request
            cue=key[2]
            basis=len(cue)
            elapsed=(perf_counter_ns()-start)/1e6
            if elapsed>=q.remaining_ms:
                for j in js:out[j]=Reply("BUDGET",basis)
                continue
            self.counts["groups"]+=1
            self.counts["fanout_saved"]+=len(js)-1
            # Only one consumer route per exact compatible group; a new observation
            # on another lane does not trigger a capture for an unrelated ready read.
            if first.mode=="native":
                if self.active is None or self.active[:2]!=(first.lane,cue) or not self.h.carrier_valid(self.active[2]):
                    self.active=(first.lane,cue,self.capture(cue))
                    self.counts["captures"]+=1
                remaining=q.remaining_ms-(perf_counter_ns()-start)/1e6
                if remaining<=0:
                    for j in js:out[j]=Reply("BUDGET",basis)
                    continue
                self.counts["native_calls"]+=1
                r=self.h.query_carrier(replace(q,remaining_ms=remaining),self.active[2],"cue",beam_width=1)
            else:
                self.counts["literal_calls"]+=1
                r=self.literal.read(replace(q,remaining_ms=q.remaining_ms-elapsed),cue)
            # All delivered groups preserve the actual backend result and validator.
            if r.view!=self.h.snapshot() or r.view!=self.view or r.serial!=q.serial:
                raise ValueError("backend lineage")
            if not (0<=r.nodes<=q.remaining_nodes and 0<=r.pages<=q.remaining_pages):
                raise ValueError("backend budget")
            if r.status=="FOUND":
                e=r.evidence
                if e is None or not 0<len(e.payload)<=q.length or not self.h.validate(self.view,e):
                    raise ValueError("independent evidence validator")
            elif r.evidence is not None:
                raise ValueError("rejected evidence")
            for j in js:
                # Isolate all consumers, including the first; no cache of delivered evidence.
                e=r.evidence
                if e is not None:e=replace(e,code=e.code.clone().contiguous())
                out[j]=Reply(r.status,basis,replace(r,serial=intents[j].request.serial,evidence=e))
        # The complete ready-set deadline applies to every delivery, not a per-role
        # amortized latency. Late work is charged via its actual result counters.
        elapsed=(perf_counter_ns()-start)/1e6
        for j,i in enumerate(intents):
            if out[j].result is not None and elapsed>=i.request.remaining_ms:
                r=out[j].result
                out[j]=Reply("BUDGET",out[j].basis,replace(r,status="BUDGET",evidence=None))
        return tuple(out)
