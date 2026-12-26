"""Standard-library mock tests. No PyTorch authority or latency claim."""
from dataclasses import dataclass,replace
from types import SimpleNamespace
import hashlib,copy
from shared_r11a import Intent,ROLES
from resident_r11b import ResidentAccess
import harp_r11b as launch

def sha(b):return hashlib.sha256(b).hexdigest()
@dataclass(frozen=True)
class View:
    epoch:int=1
    watermark:int=32
    floor:int=0
    revision:int=1
@dataclass(frozen=True)
class Request:
    serial:int
    view:object
    query_state:object
    byte_position:int
    target:int=-999
    length:int=16
    remaining_nodes:int=40
    remaining_pages:int=2
    remaining_bytes:int=16
    remaining_injection:int=1024
    remaining_ms:float=1000
class Code:
    shape=(1,128);dtype='torch.float32';device=SimpleNamespace(type='cpu')
    def __init__(self):self.data=b'a'*512
    def clone(self):
        c=Code();c.data=self.data;return c
    def contiguous(self):return self
@dataclass(frozen=True)
class Evidence:
    source:str
    revision:int
    start:int
    end:int
    kind:str
    payload:bytes
    digest:str
    code:object
    code_digest:str
@dataclass(frozen=True)
class Result:
    status:str
    serial:int
    view:object
    nodes:int=1
    pages:int=1
    beam:int=1
    evidence:object=None
class Fake:
    training=False;student_enabled=True
    def __init__(self):
        self.v=View();self.c=None;self.calls=0;self.validations=0
        self.raw=SimpleNamespace(_version=0);self.source=SimpleNamespace(_version=0);self.tags=SimpleNamespace(_version=0)
        self.student=SimpleNamespace(training=False)
    def snapshot(self):return self.v
    def capture(self,c):self.c=(c,object(),self.v.revision);return self.c
    def carrier_valid(self,c):return c is self.c and c[2]==self.v.revision
    def query_carrier(self,q,c,mode,beam_width):
        assert self.carrier_valid(c) and mode=='cue'
        self.calls+=1;code=Code();payload=c[0][-16:]
        return Result('FOUND',q.serial,self.v,evidence=Evidence('external:1',1,0,16,'external',payload,sha(payload),code,sha(code.data)))
    def validate(self,v,e):
        self.validations+=1
        return v==self.v and e.code.data==b'a'*512
    def append(self,external=False):
        self.v=replace(self.v,epoch=self.v.epoch+1,watermark=self.v.watermark+1,revision=self.v.revision+int(external))
        self.raw._version+=1;self.source._version+=1;self.tags._version+=1

def reject(f):
    try:f()
    except (ValueError,RuntimeError,KeyError):return
    raise AssertionError("expected rejection")

def test():
    h=Fake();p=ResidentAccess(h,h.capture,lambda c:sha(c.data));z=object();n=0
    def intents(l,roles=ROLES):
        nonlocal n
        a=[]
        for role in roles:
            n+=1;a.append(Intent(role,l,24,24,'native',Request(n,h.v,z,h.v.watermark)))
        return a
    l=p.open(1,0);assert p.publish(l,b'a'*24)
    ii=intents(l);t=p.issue(ii);assert h.calls==h.validations==1
    assert not p.admit(t,0,ii[1],t.replies[0])
    assert not p.admit(t,0,ii[0],replace(t.replies[0]))
    t.replies[0].result.evidence.code.data=b'bad'
    assert not p.admit(t,0,ii[0],t.replies[0])
    assert all(p.admit(t,j,ii[j],t.replies[j]) for j in (1,2,3))
    assert not p.admit(t,1,ii[1],t.replies[1]);reject(lambda:p.issue(intents(l)))
    assert p.finish(t) and not p.admit(t,2,ii[2],t.replies[2])
    ii=intents(l);t=p.issue(ii);h.raw._version+=1
    assert not p.admit(t,0,ii[0],t.replies[0]);assert p.finish(t)
    ii=intents(l);t=p.issue(ii);h.append()
    assert not p.admit(t,0,ii[0],t.replies[0])
    l2=p.advance_committed(l);assert l not in p.lanes and p.carriers_retained==1
    assert not p.admit(t,0,ii[0],t.replies[0])
    c=p.counts['captures'];ii=intents(l2);t=p.issue(ii)
    assert p.counts['captures']==c and p.admit(t,0,ii[0],t.replies[0]);p.finish(t)
    h.append(external=True);reject(lambda:p.advance_committed(l2));assert not p.lanes
    print('PASS mock: one exact validator per group, cloned receipt identity/hash, replay and version fences, compatible committed-byte cue carry, external revision rejection')

def parent_test():
    g={**{k:False for k in launch.P_FAIL},**{f'pass{i}':True for i in range(14)}}
    p=dict(phase='HARP_R11A_SHARED_STATE_ACCESS',status='PASS_SHARED_STATE_DIAGNOSTIC_RETAIN_BULK',worker_exit=0,blocker=None,diagnostic_completed=True,authenticated_pins=2077,parent_authenticated=True,post_pins_unchanged=True,source_files_unchanged=True,canonical_core_session_executed=True,full_capacity_harp_executed=True,selected_base='bulk',gates=g,archive_sha256=launch.ARCHIVE,sources=dict(launch.SOURCE_PINS),**{k:False for k in ('candidate_adopted','canonical_mutation','performance_qualified','actual_parallel_execution','actual_session_executed','actual_scheduler_executed','predictive_utility_pass','production_evidence_abi_qualified','shared_screen_pass')})
    launch.disposition(p,set(g))
    for k,v in [('worker_exit',1),('authenticated_pins',2076),('candidate_adopted',True),('sources',{}),('gates',{})]:
        bad=copy.deepcopy(p);bad[k]=v;reject(lambda:launch.disposition(bad,set(g)))
    print('PASS receipt-derived parent disposition and five negative controls')
if __name__=='__main__':test();parent_test()
