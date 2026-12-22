"""CPU local miniature with recovered COCONUT, rebuilt native libraries and deterministic forecast stub."""
import sys,json,ctypes as C,copy,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1]);sys.path.insert(2,sys.argv[2])
from stream import stream_panel,worlds
from orchestrate import run_live
from coexist import carrier_defs
from fresh import walsh,sha
from native import API,CB
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
from adjudicate_e3 import summarize
class Tok:
    eos_token_id=62;base_vocab_size=63;latent_token_id=63
    def __init__(self):self.base_tokenizer=self;self.raw={}
    def encode_question(self,q):self.raw[1]=q.encode()+b'\n';return [1]
    def decode_single_token_bytes(self,i):return self.raw.get(i,b'\xc3\xa9')
    def decode_bytes(self,ids):return b''.join(self.raw.get(i,b'\xc3\xa9') for i in ids)
def builder(tok,examples,**kw):
    n=len(examples);a=torch.tensor([[1,2,63,63,63,63,5,6]]*n);return dict(input_ids=a,attention_mask=torch.ones_like(a),latent_positions=torch.tensor([[2,3,4,5]]*n),answer_position=torch.tensor([7]*n),seq_lengths=torch.tensor([8]*n))
torch.set_num_threads(2);torch.manual_seed(42);device=torch.device('cpu');model=GPT2CoconutModel(GPT2CoconutConfig(64,32,1,12,768),latent_token_id=63).eval().requires_grad_(False)
ns=carrier_defs(sys.argv[3],device,sha(Path(sys.argv[3]).read_bytes()));lib=Path(sys.argv[4]);api=API(lib);legacy=ns['NativeClock'](lib/'libpublication.so');calls=[]
@CB
def cb(ctx,x,q):
    calls.append(sha(C.string_at(x,2048)))
    for i in range(16):q[3*i]=.5;q[3*i+1]=.7;q[3*i+2]=.9
    return 1
# Original E1 miniature and D2 use independent projection draws. Production uses one fixed W/proj.
w=walsh(device);proj=torch.randn(8,768);tok=Tok()
from timing import matched_panel,MODES
from natural import natural_panel
from adjudicate_timing import matched_summary,natural_summary
with torch.no_grad():
    counts,rows=stream_panel(model,chain,builder,tok,32,w,proj,legacy,ns,api,cb,device,[7,8,9],worlds()[:1])
    rows=json.loads(json.dumps(rows))
    trials=matched_panel(model,chain,w,proj,32,rows,device,(MODES,tuple(reversed(MODES))))
    trials=json.loads(json.dumps(trials))
    natural=natural_panel(model,chain,builder,tok,32,w,proj,legacy,ns,api,cb,device,[7,8,9],worlds()[:1])
    natural=json.loads(json.dumps(natural))
    a=matched_summary(trials,rows,False,(MODES,tuple(reversed(MODES))));b=natural_summary(natural,False,1,63,62)
    import time
    @CB
    def slow(ctx,x,q):
        time.sleep(2);return cb(ctx,x,q)
    stress=natural_panel(model,chain,builder,tok,32,w,proj,legacy,ns,api,slow,device,[7,8,9],worlds()[:1]);stress=json.loads(json.dumps(stress));c=natural_summary(stress,False,1,63,62);assert c['admitted_origins']==1 and stress['counts']['overload_rejected']==1
# Controlled terminal test uses actual miniature forward then forces EOS, outside any timing claim.
from timing import TimedCache
original_forward=TimedCache.forward
def force_eos(self,b,coords,sem,key):
    logits,e=original_forward(self,b,coords,sem,key);logits=logits.clone();logits[0,62]=logits.max()+10;e['token']=62;return logits,e
TimedCache.forward=force_eos
try:
    with torch.no_grad():term=natural_panel(model,chain,builder,tok,32,w,proj,legacy,ns,api,cb,device,[7,8,9],worlds()[:1])
finally:TimedCache.forward=original_forward
term=json.loads(json.dumps(term));ts=natural_summary(term,False,1,63,62);assert term['counts']['committed_tokens']==0 and term['rows'][0]['terminal']['kind']=='eos' and not ts['schedule_complete']
controls=[(trials,lambda x: x[0]['events'][0].__setitem__('token',999),lambda x:matched_summary(x,rows,False,(MODES,tuple(reversed(MODES))))),(trials,lambda x:x[2]['events'][0]['meta'].__setitem__('query_rows',0),lambda x:matched_summary(x,rows,False,(MODES,tuple(reversed(MODES))))),(trials,lambda x:x[0].__setitem__('wall_ns',1),lambda x:matched_summary(x,rows,False,(MODES,tuple(reversed(MODES))))),(natural,lambda x:x['rows'][0]['trace'][0].__setitem__('tick',-1),lambda x:natural_summary(x,False,1,63,62)),(stress,lambda x:x['rows'][0]['rejected'].__setitem__('final_tick',999),lambda x:natural_summary(x,False,1,63,62))]
for obj,mut,check in controls:
    x=copy.deepcopy(obj);mut(x)
    try:check(x)
    except RuntimeError:pass
    else:raise AssertionError('forgery accepted')
print(json.dumps(dict(scope='CPU miniature, actual recovered COCONUT, rebuilt native ABI, fixture tokenizer and stub forecast',matched_trials=len(trials),matched_tokens=sum(len(t['events']) for t in trials),natural_tokens=natural['counts']['committed_tokens'],natural_schedule_complete=b['schedule_complete'],slow_stub_overload=stress['counts']['overload_rejected'],negative_controls=len(controls),controlled_eos_disposal=True),sort_keys=True))
