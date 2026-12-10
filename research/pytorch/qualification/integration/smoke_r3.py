"""Bounded CPU migration qualification; no checkpoints or learned competence claims."""
import os, sys, importlib, pkgutil, resource, json
from pathlib import Path
import torch
import elpis_tower
from elpis_tower.config import Geometry
from elpis_tower.architectures.hybrid import Tower
from elpis_tower.components.hqr.core import conditional_attention, retrieve_message, project_address, hard_rollout, rollout_nll
from elpis_tower.interfaces.candidates import Candidates, PAGE
from elpis_tower.components.exact_selection import gather_pages
from elpis_tower.training.objectives import forward_episode, loss, EvidenceLabels
from elpis_tower.runtime.session import Session

torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(7)

def check(ok,msg):
    if not bool(ok):raise AssertionError(msg)
def report(k,v='PASS'):print(f'{k}={v}',flush=True)
def finite(x):return bool(torch.isfinite(x).all())
def grad(m,prefix):
    p=[v.grad for n,v in m.named_parameters() if n.startswith(prefix) and v.grad is not None]
    check(p and all(finite(v) for v in p) and any(bool(v.abs().max()>0) for v in p),'gradient '+prefix)

root=Path(elpis_tower.__file__).resolve().parent
for info in pkgutil.walk_packages(elpis_tower.__path__,elpis_tower.__name__+'.'):
    mod=importlib.import_module(info.name)
    check(Path(mod.__file__).resolve().is_relative_to(root),'external package resolution')
check(not any(x.split('.')[0] in ('elpis_torch','elpis_g4','hqr_core') for x in sys.modules),'legacy import')
report('IMPORT_CLOSURE')
# HQR arithmetic against direct tensor reference, not a learned retrieval benchmark.
h=torch.randn(1,3,4,8);k=torch.randn(1,3,4,4);q=torch.randn(1,4);v=torch.randn(1,3,4,4);w=torch.randn(8,4,requires_grad=True)
a=conditional_attention(h,k,q,lambda h:h@w);ref=torch.einsum('brtd,bd->brt',k+h@w,q)/2
check(torch.allclose(a,ref.softmax(-1),atol=1e-6),'attention parity');msg=retrieve_message(a,v);check(torch.allclose(msg,torch.einsum('brt,brtd->brd',a,v),atol=1e-6),'message parity');out=project_address(msg,torch.eye(4));check(torch.allclose(out.norm(dim=-1),torch.ones(1,3),atol=1e-6),'projection norm');out.square().sum().backward();check(w.grad is not None and finite(w.grad),'HQR grad');report('HQR_NATIVE_ARITHMETIC')
archive=torch.arange(4*PAGE).reshape(1,-1)%97+32;query=torch.tensor([[41,42,43,44,45,46,47,48,49]])
ids=torch.arange(4)*PAGE;t,valid=gather_pages(ids,archive.numel(),lambda pos:archive[0,pos]);c=Candidates(ids,t,valid)
for width,depth,mode in [(16,1,'DENSE_ACTIVE'),(32,2,'SPARSE'),(48,2,'HYBRID'),(64,3,'DENSE_50M')]:
    g=Geometry(dim=width,layers=depth,heads=2,key=4,value=4,conv=2,local_width=32,expert_width=16,chunk=8)
    m=Tower(g,mode=mode,target=300000,seed=3);n=Tower(g,mode=mode,target=300000,seed=3)
    check(all(torch.equal(v,n.state_dict()[k]) for k,v in m.state_dict().items()),'seed parity');del n
    m.train();z=m(query[:,:8],m.new_state(),language_only=True);check(z.shape==(1,8,259) and finite(z),'language');z.square().mean().backward();grad(m,'blocks.');m.zero_grad(set_to_none=True)
    logits,trace=m.evidence_episode(query,c,archive_end=archive.numel(),hops=4)
    check(len(trace['path'])==4 and set(trace['path'])==set(ids.tolist()),'distinct hard path');check(trace['proof_status']=='UNVERIFIED','proof claim');check(finite(logits),'evidence logits');logits.square().mean().backward();grad(m,'interpretation.');m.zero_grad(set_to_none=True)
    # No oracle: compare hard inference to straight-through forward on the same weights.
    m.eval()
    with torch.no_grad():
        s=m.new_state();z=None
        for part in query.split(g.chunk,1):z=m.encode(part,s)
        hard,ht=m.interpret(z[:,-1:],lambda seed,visited:c,archive.numel()+query.numel(),hops=4)
    check(ht['path']==trace['path'] and torch.allclose(hard,logits.detach(),atol=2e-5,rtol=2e-4),'soft/hard parity')
    m.train();pred,tr,stats=forward_episode(m,archive,query,torch.tensor([[65,66]]),hops=4)
    check(pred.shape==(1,3,259) and finite(pred) and stats['bank_builds']==1 and stats['provider_calls']==12 and stats['encoded_positions']==11,'episode counters')
    # Supervision external to forward; fixed labels independent of picked trace.
    total,parts,metrics=loss(m,pred,tr,torch.tensor([[65,66,67]]),EvidenceLabels((0,32),5,1),archive_positions=archive.numel())
    check(finite(total) and metrics['counts']['retrieval']>=1,'joint loss');total.backward();grad(m,'addressing.');grad(m,'interpretation.');grad(m,'embed.');grad(m,'blocks.');check(all(finite(p.grad) for p in m.parameters() if p.grad is not None),'finite grads');m.zero_grad(set_to_none=True)
    yy,tt=m.address_episode(archive,query,hops=3);check(yy.shape==(1,1,259) and len(tt['path'])==3,'address_episode import path')
    report('FRESH_CONFIG',json.dumps(dict(width=width,layers=depth,mode=mode,parameters=sum(p.numel() for p in m.parameters()),hops=4,loss=float(total.detach()),supervised_counts=metrics['counts'])))
    del m,yy,tt,total,parts,pred,tr,logits,trace,hard,ht,z,s
report('FRESH_SCALE_AND_JOINT_GRADIENTS')
# Smallest supported capacity; tiny actual archive. No large context stress run.
m=Tower(Geometry(dim=16,layers=1,heads=2,key=4,value=4,conv=2,local_width=32,expert_width=16,chunk=8),mode='DENSE_ACTIVE',target=300000,seed=3).eval()
with torch.no_grad():
    s=Session(m,archive,query,capacity=1048576,hops=3,instruction_positions=32)
    check(len(s.trace['path'])==3 and finite(s.initial),'session initial');check(s.s.position==32+query.numel(),'prefill count');before=s.raw.position
    pred=s.pred;y=s.consume(torch.tensor([[pred]]),'GENERATED');check(s.raw.position==before+1 and finite(y),'serial decode')
    s.ingest(torch.full((1,32),77,dtype=torch.long),'TOOL');check(s.seal_archive()>=1,'seal archive');check(s.scroll_archive(64)==1,'scroll archive');check(s.raw.oldest==64 and s.pin_end==32 and s.pred is None,'scroll state');y=s.ingest(query,'USER');check(finite(y) and all(a<32 or a>=64 for a in s.trace['path']),'post scroll path');s.close()
report('SESSION_PIN_SEAL_SCROLL_DECODE')
report('PEAK_RSS_KIB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
report('DISPOSITION','PASS_BOUNDED_FRESH_TOWER_QUALIFICATION')
