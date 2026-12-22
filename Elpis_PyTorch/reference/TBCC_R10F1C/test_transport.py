import sys,torch,json,copy,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1])
from transport_diagnostic import run
from coexist import carrier_defs
from fresh import sha
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
from adjudicate_transport import summarize
from recurrence import run as run_f0
from fresh import walsh
class Tok: pass
def builder(tok,examples,**kw):
    q=examples[0]['question'];x=1+int(hashlib.sha256(q.encode()).hexdigest()[:8],16)%60;a=torch.tensor([[x,2,63,63,63,63,5,6]]);return dict(input_ids=a,attention_mask=torch.ones_like(a),latent_positions=torch.tensor([[2,3,4,5]]),answer_position=torch.tensor([7]),seq_lengths=torch.tensor([8]))
torch.set_num_threads(2);torch.manual_seed(42);device=torch.device('cpu');model=GPT2CoconutModel(GPT2CoconutConfig(64,32,1,12,768),latent_token_id=63).eval().requires_grad_(False)
ns=carrier_defs(sys.argv[2],device,sha(Path(sys.argv[2]).read_bytes()));api=ns['NativeClock'](Path(sys.argv[3]));w=walsh(device);proj=torch.randn(8,768);frames=[dict(coords=[1,.25,-1,1,-1,1],frame_sha256='0'*64)]*8
# Actual F0 miniature execution supplies a locally generated predecessor, rather than a synthetic summary.
prior=json.loads(json.dumps(run_f0(model,chain,builder,Tok(),32,w,proj,api,ns,device,[7,8,9],frames,groups=1)))
rows=json.loads(json.dumps(run(model,chain,builder,Tok(),32,proj,api,ns,device,[7,8,9],prior,groups=1)));s=summarize(rows,prior,(7,8,9),1);assert s['n']==6 and s['actual_f0_replay'] and s['max_f0_static_replay_error']<=.002
for mutate in (lambda x:x[0]['events'][0].__setitem__('clock',99),lambda x:x[0]['acquisition']['stage3'].__setitem__('rms',9),lambda x:x[0]['events'][0].__setitem__('donor_stage2',x[0]['acquisition']['stage2']),lambda x:x[0]['events'][0]['scores']['s3_to_s2_f0']['scores'].__setitem__(0,100),lambda x:x[0]['acquisition']['roundtrip_errors'].__setitem__(0,1),lambda x:x[0]['events'][1]['scores'].pop('direct')):
    x=copy.deepcopy(rows);mutate(x)
    try:summarize(x,prior,(7,8,9),1)
    except RuntimeError:pass
    else:raise AssertionError('forgery accepted')
print(json.dumps(dict(local_scope='CPU miniature, actual COCONUT code and rebuilt publication ABI, fixture tokenizer/builder, random frozen weights; no actual model utility',actual_legacy_admissions=3,predecessor_miniature_admissions=3,replayed_static=6,negative_controls=6,summary=s),sort_keys=True))
