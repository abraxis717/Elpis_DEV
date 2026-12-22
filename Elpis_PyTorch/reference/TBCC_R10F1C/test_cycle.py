import sys,torch,json,copy,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1])
from recurrent_transport import run as previous
from cycle_diagnostic import run
from coexist import carrier_defs
from fresh import sha
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
from adjudicate_cycle import summarize,singular
class Tok: pass
def builder(tok,examples,**kw):
    q=examples[0]['question'];x=1+int(hashlib.sha256(q.encode()).hexdigest()[:8],16)%60;a=torch.tensor([[x,2,63,63,63,63,5,6]]);return dict(input_ids=a,attention_mask=torch.ones_like(a),latent_positions=torch.tensor([[2,3,4,5]]),answer_position=torch.tensor([7]),seq_lengths=torch.tensor([8]))
torch.set_num_threads(2);torch.manual_seed(42);device=torch.device('cpu');model=GPT2CoconutModel(GPT2CoconutConfig(64,32,1,12,768),latent_token_id=63).eval().requires_grad_(False)
ns=carrier_defs(sys.argv[2],device,sha(Path(sys.argv[2]).read_bytes()));api=ns['NativeClock'](Path(sys.argv[3]));proj=torch.randn(8,768)

for i in range(10):
    a=torch.randn(3,3,dtype=torch.float64);assert max(abs(x-y) for x,y in zip(singular(a.tolist()),torch.linalg.svdvals(a).tolist()))<1e-9
prior=json.loads(json.dumps(previous(model,chain,builder,Tok(),32,proj,api,ns,device,[7,8,9],groups=1)))
rows=json.loads(json.dumps(run(model,chain,builder,Tok(),32,proj,api,ns,device,[7,8,9],prior=prior,groups=1)));s=summarize(rows,prior,1);assert s['replay_transitions']==18 and s['jacobian_sites']==6
for mutate in (lambda x:x['cases'][0]['replay']['events'][0]['after'].__setitem__('rms',.9),lambda x:x['cases'][0]['decomposition'][0].__setitem__('radial',2),lambda x:x['cases'][0]['jacobians'][0]['matrices'][0][0].__setitem__(0,float('nan')),lambda x:x['cases'][0]['jacobians'].pop(),lambda x:x['meta']['map'].__setitem__('bytes',1)):
    x=copy.deepcopy(rows);mutate(x)
    try:summarize(x,prior,1)
    except RuntimeError:pass
    else:raise AssertionError('forgery accepted')
print(json.dumps(dict(local_scope='CPU miniature random weights; exact F1 analog replay, finite differences and independent accounting; no actual checkpoint utility',negative_controls=5,svd_checks=10,summary=s),sort_keys=True))
