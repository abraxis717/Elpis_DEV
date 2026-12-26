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
with torch.no_grad():
    result=run_live(model,chain,builder,tok,32,w,proj,legacy,ns,api,cb,device,[7,8,9],worlds())
r=json.loads(json.dumps(result))
assert r['token_bytes_reconciled']==300
assert len(calls)==16
s=summarize(r,4,1,32,63)
# Independent adjudicator negative tests: mutate one raw record each, not a precomputed summary.
controls=[('kv rows',lambda t:t['rows'][0]['trace'][0]['kv']['meta'].__setitem__('query_rows',0)),('fake hit',lambda t:t['rows'][0]['trace'][0]['kv']['meta'].__setitem__('reason','hit')),('argmax',lambda t:t['rows'][0]['trace'][0]['kv'].__setitem__('e1_argmax',-1)),('error',lambda t:t['rows'][0]['trace'][0]['kv'].__setitem__('error',1.)),('raw frame',lambda t:t['rows'][0]['trace'][0].__setitem__('frame_hex','00'*632)),('authority',lambda t:t['rows'][0]['trace'][0]['authority'].__setitem__(0,'x')),('prefix',lambda t:t['rows'][0]['trace'][1]['kv']['prefix'].__setitem__(-1,0)),('terminal bytes',lambda t:t['terminal']['rows'][1]['rows'][0].__setitem__('bytes_hex','00')),('terminal disposal',lambda t:t['terminal']['rows'][1].__setitem__('cache_disposed',False)),('suffix evidence',lambda t:t['rows'][0]['trace'][0]['kv'].__setitem__('suffix_zero_checked',False)),('overload advance',lambda t:t['stress']['rows'][0]['rejected'].__setitem__('final_tick',999)),('capacity',lambda t:t['rows'][0]['trace'][0]['kv']['meta'].__setitem__('kv_bytes',1)),('terminal semantic key',lambda t:t['terminal']['rows'][2]['rows'][0]['authority'].__setitem__(2,''))]
for name,mutate in controls:
    x=copy.deepcopy(r);mutate(x)
    try:summarize(x,4,1,32,63)
    except RuntimeError:pass
    else:raise AssertionError('forged evidence accepted: '+name)
print(json.dumps(dict(scope='CPU miniature, actual recovered source, locally rebuilt ABI, stub forecasts, fake tokenizer',forecast_stub_calls=len(calls),negative_controls=[n for n,_ in controls],incremental=s['incremental'],overload=s['overload_incremental'],terminal=s['terminal_incremental'],terminal_emits=s['terminal']['actual_emitted_tokens'],terminal_controls=s['terminal']['controlled_terminal_decisions'],wrapper_rejections=s['terminal']['wrapper_rejections'],native_rejections=s['terminal']['native_rejections']),sort_keys=True))
