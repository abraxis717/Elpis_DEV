import sys,json,ctypes as C
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1]);sys.path.insert(2,sys.argv[2])
from stream import *
from lifecycle import panel,decision
from coexist import carrier_defs
from native import API,CB
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
class Tok:
    eos_token_id=62;base_vocab_size=63;latent_token_id=63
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
with torch.no_grad():
    rows=panel(model,chain,builder,Tok(),32,walsh(device),torch.randn(8,768),legacy,ns,api,cb,device,[7,8,9])
from adjudicate_terminal import summarize
r=json.loads(json.dumps(dict(rows=rows,tokenizer=dict(base=63,eos=62,latent=63))));summary=summarize(r);assert len(calls)==7 and summary['verified_byte_ledger']
import copy
for idx,key,value in ((0,'after_tick',1),(1,'bytes_hex','00'),(6,'keys',[1,2]),(2,'semantic',2),(1,'selected',5)):
    x=copy.deepcopy(r);x['rows'][idx]['rows'][-1][key]=value
    try:summarize(x)
    except RuntimeError:pass
    else:raise AssertionError('mutated trace accepted '+key)
print(json.dumps(dict(summary=summary,negative_controls=5)))
