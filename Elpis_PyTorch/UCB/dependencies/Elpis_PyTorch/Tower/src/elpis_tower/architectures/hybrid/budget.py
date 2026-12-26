"""Exact registered-parameter planning without allocating learned tensors."""
import torch
from torch import nn
from elpis_tower.config import AddressGeometry, SubstrateSpec
from elpis_tower.components.ersa import Block
from elpis_tower.components.apra import Interpretation
from elpis_tower.components.addressing import Addressing
from elpis_tower.components.embeddings import TokenEmbedding

def parameter_plan(g, substrate, address_geometry=None):
    if not isinstance(substrate,SubstrateSpec):raise TypeError('SubstrateSpec required')
    if g.vocab!=259:raise ValueError('canonical hybrid requires byte vocabulary 259')
    ag=address_geometry if address_geometry is not None else AddressGeometry()
    # Meta tensors have no backing storage; preserve caller RNG state.
    with torch.device('meta'):
        modules={'embed':TokenEmbedding(g.vocab,g.dim),'blocks':nn.ModuleList(Block(g) for _ in range(g.layers)),
                 'refine_norm':nn.RMSNorm(g.dim,eps=1e-6),'final_norm':nn.RMSNorm(g.dim,eps=1e-6),
                 'interpretation':Interpretation(g.dim,g.vocab,torch.float32,torch.device('meta')),'addressing':Addressing(g.dim,ag)}
    counts={name:sum(p.numel() for p in module.parameters()) for name,module in modules.items()}
    counts['substrate']=3*g.dim*substrate.width if substrate.mode=='DENSE' else substrate.experts*(3*g.dim*substrate.width+g.dim)
    counts['output_head']=0
    counts['total']=sum(counts.values())
    counts['trainable']=counts['total']-sum(p.numel() for module in modules.values() for p in module.parameters() if not p.requires_grad)
    return counts

def fit_substrate(g, *, mode, max_parameters, expert_width=None, address_geometry=None):
    """Largest integer width (dense) or number of fixed-width experts under cap."""
    if type(max_parameters) is not int or max_parameters<1:raise ValueError('positive cap required')
    if mode=='DENSE':
        if expert_width is not None:raise ValueError('dense fit does not accept expert_width')
        unit=3*g.dim; minimum=SubstrateSpec(mode,1)
    else:
        minimum=SubstrateSpec(mode,expert_width,2);unit=3*g.dim*expert_width+g.dim
    plan=parameter_plan(g,minimum,address_geometry)
    fixed=plan['total']-plan['substrate'];n=(max_parameters-fixed)//unit
    if n<(1 if mode=='DENSE' else 2):raise ValueError('budget below minimum model geometry')
    spec=SubstrateSpec(mode,n) if mode=='DENSE' else SubstrateSpec(mode,expert_width,n)
    return spec,parameter_plan(g,spec,address_geometry)
