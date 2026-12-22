import sys,torch,json,copy,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1])
from observability import run,Map
from coexist import carrier_defs
from fresh import sha
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
from adjudicate_observability import summarize
class Tok: pass
def builder(tok,examples,**kw):
    q=examples[0]['question'];x=1+int(hashlib.sha256(q.encode()).hexdigest()[:8],16)%60;a=torch.tensor([[x,2,63,63,63,63,5,6]]);return dict(input_ids=a,attention_mask=torch.ones_like(a),latent_positions=torch.tensor([[2,3,4,5]]),answer_position=torch.tensor([7]),seq_lengths=torch.tensor([8]))
torch.set_num_threads(2);torch.manual_seed(42);device=torch.device('cpu');model=GPT2CoconutModel(GPT2CoconutConfig(64,32,1,12,768),latent_token_id=63).eval().requires_grad_(False)
ns=carrier_defs(sys.argv[2],device,sha(Path(sys.argv[2]).read_bytes()));api=ns['NativeClock'](Path(sys.argv[3]));proj=torch.randn(8,768)
# Known linear synthetic recovery: distinct from the nonlinear miniature test.
x=torch.eye(768)[:3];y=torch.roll(x,10,dims=1);m=Map(x,y);assert torch.allclose(m(x[0]),y[0]/1.01,atol=1e-6);assert not bool(m(torch.zeros(768)).any());m.clear();assert not bool(m.x.any()) and not bool(m.a.any())
rows=json.loads(json.dumps(run(model,chain,builder,Tok(),32,proj,api,ns,device,[7,8,9],fit_groups=4,test_groups=8)));s=summarize(rows,(7,8,9),4,8);assert s['n']==24 and s['analog_n']==24 and s['fit_rows']==36
for mutate in (lambda x:x['meta']['fit_nonces'].__setitem__(0,x['cases'][0]['nonce']),lambda x:x['meta']['map'].__setitem__('bytes',1),lambda x:x['cases'][0].__setitem__('donor_source',x['cases'][0]['source']),lambda x:x['cases'][0].__setitem__('revoked',False),lambda x:x['analog'][0]['geometry'].__setitem__('cosine',2),lambda x:x['cases'][0]['scores'].pop('mapped')):
    x=copy.deepcopy(rows);mutate(x)
    try:summarize(x,(7,8,9),4,8)
    except RuntimeError:pass
    else:raise AssertionError('forgery accepted')
print(json.dumps(dict(local_scope='CPU miniature recovered COCONUT code and rebuilt publication ABI, fixture tokenizer/builder, random frozen weights; no actual model utility',linear_selftest=True,negative_controls=6,summary=s),sort_keys=True))
