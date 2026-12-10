"""Bounded parameter planning and configurable addressing; no learned claims."""
import json, resource
import torch
from elpis_tower.config import Geometry, SubstrateSpec, AddressGeometry
from elpis_tower.architectures.hybrid.tower import Tower
from elpis_tower.architectures.hybrid.budget import parameter_plan, fit_substrate
from elpis_tower.components.embeddings import TokenEmbedding
from elpis_tower.components.heads import TiedReadout
from elpis_tower.training.objectives import forward_episode, loss, EvidenceLabels
from elpis_tower.runtime.session import Session
from elpis_tower.interfaces.candidates import PAGE

torch.set_num_threads(1);torch.set_num_interop_threads(1)
def check(b,m):
    if not b:raise AssertionError(m)
def rejects(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('expected rejection')
archive=torch.arange(4*PAGE).reshape(1,-1)%97+32
query=torch.tensor([[41,42,43,44,45,46,47,48,49]])
for width,depth,mode in [(16,1,'DENSE'),(32,2,'SPARSE'),(48,2,'HYBRID'),(64,3,'DENSE')]:
    g=Geometry(dim=width,layers=depth,heads=2,key=4,value=4,conv=2,local_width=32,expert_width=16,chunk=8)
    ag=AddressGeometry(2,32,12,48,64)
    cap=100000
    args=dict(mode=mode,max_parameters=cap,address_geometry=ag)
    if mode!='DENSE':args['expert_width']=16
    rng=torch.random.get_rng_state().clone();spec,plan=fit_substrate(g,**args)
    check(torch.equal(rng,torch.random.get_rng_state()),'planner RNG side effect')
    unit=3*width if mode=='DENSE' else width*(3*16+1)
    check(0<=cap-plan['total']<unit,'not maximal under cap')
    rejects(lambda:Tower(g,substrate=spec,address_geometry=ag,max_parameters=plan['total']-1))
    rejects(lambda:fit_substrate(g,**dict(args,max_parameters=1)))
    m=Tower(g,substrate=spec,address_geometry=ag,max_parameters=cap,seed=3)
    check(m.parameter_counts()==plan,'registered count mismatch')
    check(m.output_head(m.embed(query),m.embed).shape==(1,9,259),'tied head')
    check(not list(m.output_head.parameters()),'duplicate weights')
    table=m.addressing.table(m.embed);bank=m.addressing.encode_pages(archive,table)
    check(bank.shape==(4,2,12),'custom address geometry')
    check(m.addressing.encode_pages(archive[:,:0],table).shape==(0,2,12),'empty address geometry')
    pred,tr,stats=forward_episode(m,archive,query,torch.tensor([[65,66]]),hops=4)
    total,parts,metrics=loss(m,pred,tr,torch.tensor([[65,66,67]]),EvidenceLabels((0,32),5,1),archive_positions=archive.numel())
    check(torch.isfinite(total).item(),'joint objective');total.backward()
    for prefix in ('addressing.','interpretation.','embed.','blocks.','substrate.'):
        gs=[p.grad for n,p in m.named_parameters() if n.startswith(prefix) and p.grad is not None]
        check(gs and all(torch.isfinite(x).all().item() for x in gs) and any(x.abs().max().item()>0 for x in gs),'gradient '+prefix)
    m.eval()
    with torch.no_grad():
        s=Session(m,archive,query,capacity=1048576,hops=3,instruction_positions=32)
        check(torch.isfinite(s.initial).all().item(),'custom addressing session');s.close()
    print('BUDGET_CASE='+json.dumps(dict(dim=width,mode=mode,width=spec.width,experts=spec.experts,cap=cap,counts=plan,unused=cap-plan['total'])),flush=True)
    del m,pred,tr,stats,total,parts,metrics,table,bank,s
print('EXACT_WHOLE_MODEL_BUDGET=PASS')
print('CUSTOM_ADDRESS_AND_JOINT_GRADIENTS=PASS')
print('TIED_EMBEDDING_READOUT=PASS')
g=Geometry(dim=16,layers=1,heads=2,key=4,value=4,conv=2,local_width=32,expert_width=16,chunk=8)
rejects(lambda:Tower(g,substrate=SubstrateSpec('DENSE',32),address_geometry=AddressGeometry(3)))
rejects(lambda:Tower(Geometry(vocab=1024),substrate=SubstrateSpec('DENSE',32)))
# Large planned count, no actual expert bank allocation.
spec,plan=fit_substrate(g,mode='SPARSE',max_parameters=1_000_000_000,expert_width=256)
check(plan['total']<=1_000_000_000 and 1_000_000_000-plan['total']<16*(3*256+1),'large metadata plan')
print('META_ONLY_1B_PLAN='+json.dumps(dict(experts=spec.experts,parameters=plan['total'])))
print('PEAK_RSS_KIB='+str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
print('DISPOSITION=PASS_BOUNDED_EXACT_BUDGET_AND_COMPONENT_DECOUPLING')
