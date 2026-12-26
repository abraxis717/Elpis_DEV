import sys,torch,json,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1])
from recurrence import run,State,stats,residual,bounded,probe
from coexist import carrier_defs
from fresh import walsh,sha
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
from adjudicate_recurrence import summarize
class Tok: pass
def builder(tok,examples,**kw):
    a=torch.tensor([[1,2,63,63,63,63,5,6]]);return dict(input_ids=a,attention_mask=torch.ones_like(a),latent_positions=torch.tensor([[2,3,4,5]]),answer_position=torch.tensor([7]),seq_lengths=torch.tensor([8]))
torch.set_num_threads(2);torch.manual_seed(42);device=torch.device('cpu');model=GPT2CoconutModel(GPT2CoconutConfig(64,32,1,12,768),latent_token_id=63).eval().requires_grad_(False)
ns=carrier_defs(sys.argv[2],device,sha(Path(sys.argv[2]).read_bytes()));api=ns['NativeClock'](Path(sys.argv[3]));w=walsh(device);proj=torch.randn(8,768);frames=[dict(coords=[1,.25,-1,1,-1,1],frame_sha256='0'*64)]*8
rows=json.loads(json.dumps(run(model,chain,builder,Tok(),32,w,proj,api,ns,device,[7,8,9],frames,groups=1)));s=summarize(rows,frames,(7,8,9),1);assert s['updates']==12 and s['scope_exact']==12
for mutate in (lambda x:x[0]['events'][0]['transition']['after'].__setitem__('rms',9),lambda x:x[0]['events'][1]['transition'].__setitem__('before',x[0]['acquisition']['state']),lambda x:x[0]['final'].__setitem__('donor_state',x[0]['final']['state']),lambda x:x[0]['revocation'].__setitem__('zero',False),lambda x:x[0]['events'][0].__setitem__('clock',99)):
    x=copy.deepcopy(rows);mutate(x)
    try:summarize(x,frames,(7,8,9),1)
    except RuntimeError:pass
    else:raise AssertionError('forgery accepted')
print(json.dumps(dict(local_scope='CPU miniature actual COCONUT and rebuilt native publication ABI; fixture tokenizer/builder, random frozen weights; no science claim',updates=12,actual_legacy_admissions=3,negative_controls=5,summary=s),sort_keys=True))
