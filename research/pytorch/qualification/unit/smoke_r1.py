"""Bounded CPU migration smoke; not original architecture qualification."""
import importlib, pkgutil
import torch
import elpis_tower
from elpis_tower.config import Geometry
from elpis_tower.architectures.hybrid import Tower
from elpis_tower.components.ersa import ERSAMixer
from elpis_tower.components.harp import Index
from elpis_tower.components.experts import PackedBank
from elpis_tower.components.memory import TokenHistory
from elpis_tower.components.ngram import PLEConfig,NgramAddresser
from elpis_tower.components.ple import PLE
from elpis_tower.interfaces.model_config import ModelConfig
from elpis_tower.components.exact_selection import exact_topk
from elpis_tower.components.addressing import Addressing

torch.set_num_threads(1)
torch.manual_seed(7)
for mod in pkgutil.walk_packages(elpis_tower.__path__, elpis_tower.__name__+'.'):
    importlib.import_module(mod.name)
print('IMPORT_CLOSURE=PASS')
for width in (16,32):
    g=Geometry(dim=width,layers=1,heads=2,key=4,value=4,conv=2,local_width=32,expert_width=16,chunk=8)
    for mode in ('DENSE_ACTIVE','HYBRID','SPARSE'):
        m=Tower(g,mode=mode,target=20000,seed=3)
        x=torch.tensor([[1,2,3,4]])
        y=m(x,m.new_state(),language_only=True)
        assert y.shape==(1,4,259) and torch.isfinite(y).all()
        y.square().mean().backward()
        assert m.embed.weight.grad is not None and torch.isfinite(m.embed.weight.grad).all()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
print('FRESH_LANGUAGE_FORWARD_BACKWARD=PASS_6_CONFIGURATIONS')
bank=PackedBank(16,8,4); y=bank(torch.randn(4,16));assert torch.isfinite(y).all();y.square().mean().backward();assert bank.up.grad is not None
print('STANDALONE_PACKED_BANK=PASS')
e=ERSAMixer(16,heads=2,key_dim=4,value_dim=4); x=torch.randn(1,4,16,requires_grad=True); y,_,_=e(x,e.new_state(1));y.square().mean().backward();assert torch.isfinite(x.grad).all()
print('STANDALONE_ERSA=PASS')
x=torch.arange(64).reshape(1,-1); idx=Index(x,1048576); ids,_=idx.select(x[:,:8],x[:,:0]);assert 0 in ids.tolist()
assert exact_topk(torch.tensor([2.,2.,1.]),torch.ones(3,dtype=torch.bool),2).tolist()==[0,1]
print('HARP_AND_EXACT_SELECTION=PASS_BOUNDED')
h=TokenHistory(1,64);h.append(x);assert torch.equal(h.read(0,8).long(),x[:,:8])
print('TOKEN_HISTORY=PASS')
p=PLEConfig(orders=(2,3),heads=2,rows=11,head_dim=4);a=NgramAddresser(p,259);t=x[:,:8]; hist=a.new_history(1); ids=a.addresses(t,hist);assert torch.equal(ids[:,:4],a.addresses(t[:,:4],hist));assert torch.equal(ids[:,4:],a.addresses(t[:,4:],a.next_history(t[:,:4],hist)))
m=PLE(ModelConfig(259,16,1,1,64),p,torch.float32);out=m(torch.randn(1,8,16),ids);out.square().mean().backward();assert m.table.weight.grad.is_sparse
print('NGRAM_STREAM_PARITY_AND_PLE_GRAD=PASS')
print('HQR_APRA_HOPS=NOT_RUN_MISSING_SOURCE')
