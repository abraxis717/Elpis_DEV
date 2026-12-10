"""Independent import, budget, state, and derivative parity for extracted language paths."""
import sys,json,resource
import torch
from elpis_tower.config import Geometry, SubstrateSpec, AddressGeometry
from elpis_tower.architectures.dense import build_dense
from elpis_tower.architectures.moe import build_moe
from elpis_tower.architectures.language import language_parameter_plan, LanguageTower

torch.set_num_threads(1);torch.set_num_interop_threads(1)
for name in ('apra','hqr','harp','addressing','evidence'):
    assert not any(n.startswith('elpis_tower.components.'+name) for n in sys.modules),name
assert 'elpis_tower.architectures.hybrid.tower' not in sys.modules
print('INDEPENDENT_IMPORT_CLOSURE=PASS')
from elpis_tower.architectures.hybrid import Tower
for mode,dim,layers in [('DENSE',16,1),('SPARSE',32,2),('HYBRID',48,2)]:
    g=Geometry(dim=dim,layers=layers,heads=2,key=4,value=4,conv=2,local_width=32,chunk=8)
    spec=SubstrateSpec(mode,16,1 if mode=='DENSE' else 4)
    rng=torch.random.get_rng_state().clone(); plan=language_parameter_plan(g,spec)
    assert torch.equal(rng,torch.random.get_rng_state())
    try:LanguageTower(g,substrate=spec,max_parameters=plan['total']-1)
    except ValueError:pass
    else:raise AssertionError('cap rejection')
    if mode=='DENSE':m=build_dense(g,width=16,max_parameters=plan['total'],seed=41)
    else:m=build_moe(g,width=16,experts=4,shared=mode=='HYBRID',max_parameters=plan['total'],seed=41)
    full=Tower(g,substrate=spec,address_geometry=AddressGeometry(2,32,12,48,64),seed=41)
    assert m.parameter_counts()==plan
    assert set(m.state_dict())=={n for n in full.state_dict() if not n.startswith(('addressing.','interpretation.'))}
    for n,p in m.state_dict().items():assert torch.equal(p,full.state_dict()[n]),n
    x=torch.tensor([[41,42,43,44,45,46,47,48],[11,12,13,14,15,16,17,18]])
    a,b=m.new_state(2),full.new_state(2)
    y=torch.cat([m(t,a) for t in x.split(4,1)],1)
    z=torch.cat([full(t,b,language_only=True) for t in x.split(4,1)],1)
    assert torch.equal(y,z) and a.position==b.position==8
    for u,v in zip(a.cells,b.cells):assert torch.equal(u,v)
    y.square().mean().backward();z.square().mean().backward()
    count=0
    for n,p in m.named_parameters():
        q=dict(full.named_parameters())[n]
        if p.grad is None:assert q.grad is None;continue
        assert torch.equal(p.grad,q.grad) and torch.isfinite(p.grad).all(),n
        count+=1
    assert count>0
    m.eval();full.eval()
    with torch.no_grad():
        a,b=m.new_state(2),full.new_state(2)
        for t in x.split(1,1):assert torch.equal(m(t,a),full(t,b,language_only=True))
        assert a.position==b.position==8
    print('COMPOSITION_CASE='+json.dumps(dict(mode=mode,dim=dim,layers=layers,language_parameters=plan['total'],hybrid_parameters=full.parameter_counts()['total'],gradient_tensors=count,parity='EXACT')))
# Independent language token vocabulary, not a tokenizer or evidence-session claim.
g=Geometry(dim=16,layers=1,heads=2,key=4,value=4,conv=2,local_width=32,chunk=8,vocab=1024)
m=build_dense(g,width=16,max_parameters=100000)
y=m(torch.tensor([[0,1023]]),m.new_state());assert y.shape==(1,2,1024);y.square().mean().backward()
print('LANGUAGE_VOCAB_1024=PASS')
print('PEAK_RSS_KIB='+str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
print('DISPOSITION=PASS_BOUNDED_INDEPENDENT_LANGUAGE_COMPOSITION')
