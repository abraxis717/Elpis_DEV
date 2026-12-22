"""Two-layer real miniature, live native CHX identities and guard fail-stop controls."""
import sys,torch,ctypes as C
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1]);sys.path.insert(2,sys.argv[2])
from native import API,Session,Frame,coordinates,packet,CB
from live_slots import live_key
from parity import Pair
from incremental_live import Incremental
from retained import append
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
torch.manual_seed(9);torch.set_num_threads(2);m=GPT2CoconutModel(GPT2CoconutConfig(64,32,2,12,768),latent_token_id=63).eval().requires_grad_(False);w=torch.randn(6,768);p=torch.randn(8,768)
b=dict(input_ids=torch.tensor([[1,2,63,3,63,4,63,5,63,6,7]]),attention_mask=torch.ones(1,11,dtype=torch.long),latent_positions=torch.tensor([[2,4,6,8]]),answer_position=torch.tensor([10]),seq_lengths=torch.tensor([11]))
api=API(Path(sys.argv[3]));s=Session(api,81000)
@CB
def unused(ctx,x,q):raise AssertionError('no TEMP forecast in CHX-only control')
def pub(origin):
    s.advance(2,origin);assert api.r10b_issue_cog(s.b,origin,(C.c_uint8*32).from_buffer_copy(packet(9)))==1
    r=s.work(2,unused);assert r.success;s.collect(2,1)
def frame():
    raw=s.prepare();f=Frame.from_buffer_copy(raw);s.commit(7);return coordinates(raw),live_key(f,None,None)
def rejected(fn,match):
    try:fn()
    except RuntimeError as e:assert match in str(e),(match,str(e))
    else:raise AssertionError('guard accepted '+match)
a=Pair(m,chain,w,p,32)
with torch.no_grad():
    pub(1);v,k=frame();got,ev=a.forward(b,v,None,k);assert ev['meta']['reason']=='cold'
    v2,k2=frame();assert v2==v and k2==k;got,ev=a.forward(b,v2,None,k2);assert ev['meta']['query_rows']==0 and ev['meta']['reason']=='hit'
    pub(2);v2,k2=frame();assert v2==v and k2!=k;got,ev=a.forward(b,v2,None,k2);assert ev['meta']['reason']=='conditioning_reset' and ev['meta']['retained_rows']==6
    assert api.r10b_invalidate(s.b,2)==1;v3,k3=frame();assert v3==(0.,)*6 and k3!=k2;got,ev=a.forward(b,v3,None,k3);assert ev['meta']['reason']=='conditioning_reset'
    pub(3);v4,k4=frame();assert v4==v;got,ev=a.forward(b,v4,None,k4);assert ev['meta']['reason']=='conditioning_reset'
    s.advance(2,8);v5,k5=frame();assert v5==(0.,)*6;got,ev=a.forward(b,v5,None,k5);assert ev['meta']['reason']=='conditioning_reset'
    # Same absent coordinates, revision change still invalidates.
    assert api.r10b_invalidate(s.b,2)==1;v6,k6=frame();assert v6==v5 and k6!=k5;got,ev=a.forward(b,v6,None,k6);assert ev['meta']['reason']=='conditioning_reset'
    b2=append(b,1);got,ev=a.forward(b2,v6,None,k6);assert ev['meta']['query_rows']==1
    b3={**b2,'input_ids':b2['input_ids'].clone()};b3['input_ids'][0,0]=2;got,ev=a.forward(b3,v6,None,k6);assert ev['meta']['reason']=='prefix_reset' and ev['meta']['retained_rows']==0
    a.close();assert a.cleared();rejected(lambda:a.forward(b,v6,None,k6),'closed cache');assert a.cleared()
    a=Incremental(m,w,p,11);a.forward(b,v6,None,k6);rejected(lambda:a.forward(b2,v6,None,k6),'cache geometry');assert a.closed and not bool(a.kv.any())
    a=Incremental(m,w,p,32);a.forward(b,v6,None,k6);rejected(lambda:a.forward(b,v6,None,(1,1,1)),'live lineage geometry');assert a.closed and not bool(a.kv.any())
    a=Incremental(m,w,p,32);a.forward(b,v6,None,k6);w.add_(.01);rejected(lambda:a.forward(b,v6,None,k6),'frozen state changed');assert a.closed and not bool(a.kv.any())
s.done();print('PASS two-layer nonadjacent latent positions; real CHX same-value new identity, invalidation, expiry, absent revision, zero-row repeat, append, prefix reset, closed/cap/synthetic-key/mutation fail-stop')
