import sys,json,ctypes as C
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1]);sys.path.insert(2,sys.argv[2])
from stream import *
from coexist import carrier_defs
from native import API,CB
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
class Tok:
    eos_token_id=62;base_vocab_size=63
    def __init__(self):self.base_tokenizer=self;self.raw={}
    def encode_question(self,q):self.raw[1]=q.encode()+b'\n';return [1]
    def decode_single_token_bytes(self,i):return self.raw.get(i,b'\xc3\xa9')
def builder(tok,examples,**kw):
    n=len(examples);a=torch.tensor([[1,2,63,63,63,63,5,6]]*n);return dict(input_ids=a,attention_mask=torch.ones_like(a),latent_positions=torch.tensor([[2,3,4,5]]*n),answer_position=torch.tensor([7]*n),seq_lengths=torch.tensor([8]*n))
torch.set_num_threads(2);torch.manual_seed(42);device=torch.device('cpu');model=GPT2CoconutModel(GPT2CoconutConfig(64,32,1,12,768),latent_token_id=63).eval().requires_grad_(False)
ns=carrier_defs(sys.argv[3],device,sha(Path(sys.argv[3]).read_bytes()));lib=Path(sys.argv[4]);api=API(lib);legacy=ns['NativeClock'](lib/'libpublication.so');calls=[]
@CB
def cb(ctx,x,q):
    calls.append(sha(C.string_at(x,2048)))
    for i in range(16):q[3*i]=.5;q[3*i+1]=.7;q[3*i+2]=.9
    return 1
n=4 if '--full' in sys.argv else 1
with torch.no_grad():
    counts,rows=stream_panel(model,chain,builder,Tok(),32,walsh(device),torch.randn(8,768),legacy,ns,api,cb,device,[7,8,9],worlds()[:n])
    stress_counts,stress_rows=stream_panel(model,chain,builder,Tok(),32,walsh(device),torch.randn(8,768),legacy,ns,api,cb,device,[7,8,9],worlds()[:1],overload=True)
assert counts['issued']==counts['collected']==18*n and counts['forecast_refreshes']==2*n and counts['policy_reuses']==7*n and counts['committed_tokens']==72*n and counts['workers_joined']==2*n and len(calls)==2*n+1
from adjudicate import summarize
r=json.loads(json.dumps(dict(rows=rows,counts=counts)));summary=summarize(r,n);assert summary['verified_byte_ledger']
s=json.loads(json.dumps(dict(rows=stress_rows,counts=stress_counts)));stress_summary=summarize(s,1,True);assert stress_summary['verified_byte_ledger']
import copy
for original,stress,key,value in ((r,False,'tick',1),(r,False,'domain_clocks',[2,2]),(s,True,'keys',[1,0])):
    x=copy.deepcopy(original);x['rows'][0]['trace'][0][key]=value
    try:summarize(x,1 if stress else n,stress)
    except RuntimeError:pass
    else:raise AssertionError('mutated trace accepted '+key)
x=copy.deepcopy(s);x['rows'][0]['rejected']['arrival']=3
try:summarize(x,1,True)
except RuntimeError:pass
else:raise AssertionError('mutated rejection accepted')
from adjudicate_live import cache_summary
cs=cache_summary(r);ss=cache_summary(s)
for key,value in [('authority',['x','y','z']),('error',1.),('cache',dict(reason='hit',reused=4,passes=1,slot_bytes=12288)),('reference_argmax',-1),('frame_hex','00'*632)]:
    x=copy.deepcopy(r);x['rows'][0]['trace'][0][key]=value
    try:cache_summary(x)
    except RuntimeError:pass
    else:raise AssertionError('mutated cache trace accepted '+key)
print(json.dumps(dict(cache=cs,overload_cache=ss,cache_negative_controls=5,normal=counts,stress=stress_counts,rejection=stress_summary['worlds'][0]['rejected'],negative_controls=4)))
