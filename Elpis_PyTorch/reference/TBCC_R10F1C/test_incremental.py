import sys,json,torch,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1])
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
from incremental import panel,Incremental,prepare,append
from adjudicate_kv import summarize
class Tok:
    eos_token_id=62;base_vocab_size=63;latent_token_id=63

def builder(tok,examples,**kw):
    n=len(examples);a=torch.tensor([[1,2,63,63,63,63,5,6]]*n);return dict(input_ids=a,attention_mask=torch.ones_like(a),latent_positions=torch.tensor([[2,3,4,5]]*n),answer_position=torch.tensor([7]*n),seq_lengths=torch.tensor([8]*n))
torch.set_num_threads(2);torch.manual_seed(42);d=torch.device('cpu');m=GPT2CoconutModel(GPT2CoconutConfig(64,32,1,12,768),latent_token_id=63).eval().requires_grad_(False);w=torch.randn(6,768);p=torch.randn(8,768);rows=[dict(case=str(i),coords=[(1.,i/16,1.,-1.,1.,-1.)]) for i in range(8)]
r=panel(m,chain,builder,Tok(),32,w,p,rows,d);print(json.dumps(summarize(r)))
b=prepare(builder,Tok(),32,'x',d);c=Incremental(m,w,p,32);c.forward(b,rows[0]['coords'][0],None,(1,1,0));w.add_(.01)
try:c.forward(b,rows[0]['coords'][0],None,(1,1,0))
except RuntimeError as e:assert str(e)=='frozen state changed'
else:raise AssertionError('mutated projection accepted')
c.close();c=Incremental(m,w,p,8);c.forward(b,rows[0]['coords'][0],None,(1,1,0))
try:c.forward(append(b,1),rows[0]['coords'][0],None,(1,1,0))
except RuntimeError as e:assert str(e)=='cache geometry'
else:raise AssertionError('overflow accepted')
c.close()
for key,value in [('query_rows',0),('error',1.),('cached_argmax',-1),('kv_bytes',1)]:
    rr=copy.deepcopy(r);rr[0]['trace'][2][key]=value
    try:summarize(rr)
    except RuntimeError:pass
    else:raise AssertionError('forged evidence '+key)
print('PASS projection mutation, capacity, four evidence negative controls')
