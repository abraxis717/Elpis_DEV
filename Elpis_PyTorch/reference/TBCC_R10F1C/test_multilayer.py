import sys, torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(1,sys.argv[1])
from holodiff.gpt2 import GPT2CoconutModel,GPT2CoconutConfig
import holodiff.v5_chain_forward as chain
from incremental import Incremental,append
from retained import Slots
import diagnostic as diag
from coexist import mixed_forward
torch.manual_seed(9);torch.set_num_threads(2);m=GPT2CoconutModel(GPT2CoconutConfig(64,32,2,12,768),latent_token_id=63).eval().requires_grad_(False);w=torch.randn(6,768);p=torch.randn(8,768)
b=dict(input_ids=torch.tensor([[1,2,63,3,63,4,63,5,63,6,7]]),attention_mask=torch.ones(1,11,dtype=torch.long),latent_positions=torch.tensor([[2,4,6,8]]),answer_position=torch.tensor([10]),seq_lengths=torch.tensor([11]))
v=(1.,.25,1.,-1.,1.,-1.);a=Incremental(m,w,p,32);e=Slots(m,chain,w,p,32)
with torch.no_grad():
 for i,(sem,k,reason,retain) in enumerate([(2,(1,1,1),'cold',0),(2,(1,1,1),'hit',11),(None,(1,1,0),'conditioning_reset',6),(None,(2,1,0),'conditioning_reset',6),(None,(2,1,0),'hit',12)]):
  if i==4:b=append(b,1)
  got,info=a.forward(b,v,sem,k);old,_=e.forward(b,v,sem,k);ref=mixed_forward(m,chain,b,v,w,p,sem)[0] if sem else diag.forward(m,chain,b,torch.tensor([v]),w,.25)
  assert info['reason']==reason and info['retained_rows']==(11 if i==4 else retain),(i,info)
  assert float((got-ref).abs().max())<=.002 and int(got.argmax())==int(old.argmax())==int(ref.argmax())
  assert not bool(a.kv[:,:,:,a.n:,:].any())
a.close();e.close();assert not bool(a.kv.any());print('PASS two-layer nonadjacent slots, zero-row same-prefix hit, identity-only reset, stale tail zeroed')
