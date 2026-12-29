"""Growing a model (§29): copy a checkpoint's weights into a new, usually larger, model wherever names match.

Identical shapes are reused; a tensor that only grew keeps the source in its leading block (so every existing expert
keeps its weights when experts are added); anything else starts fresh. This is a warm start, not a function-preserving
expansion: new experts can win routing, and the report measures how often each router still chooses the same expert."""
from __future__ import annotations

from pathlib import Path

import torch

from . import checkpoint as ckpt

PROBES = 512


def warm_start(model, source: str | Path) -> dict:
    weights = {k[len('model/'):]: v for k, v in ckpt.tensors(source) if k.startswith('model/')}
    if not weights:
        raise ValueError(f'{source} holds no model weights')
    state = model.modules.state_dict()
    rows = {k: {'tensors': 0, 'parameters': 0} for k in ('reused', 'expanded', 'incompatible', 'new', 'unused')}

    def count(category, tensor):
        rows[category]['tensors'] += 1
        rows[category]['parameters'] += tensor.numel()
    with torch.no_grad():
        for name, target in state.items():
            value = weights.get(name)
            if value is None:
                count('new', target)
            elif value.shape == target.shape:
                target.copy_(value)
                count('reused', target)
            elif value.dim() == target.dim() and all(n >= o for n, o in zip(target.shape, value.shape)):
                target[tuple(slice(0, o) for o in value.shape)] = value.to(target.device)
                count('expanded', target)
            else:
                count('incompatible', target)
        for name, value in weights.items():
            if name not in state:
                count('unused', value)
    routing, gen = {}, torch.Generator().manual_seed(0)
    for name, target in state.items():
        value = weights.get(name)
        if not name.endswith('.router.weight') or value is None or value.shape[1] != target.shape[1]:
            continue
        probe = torch.randn(PROBES, value.shape[1], generator=gen, device='cpu')
        before = (probe @ value.float().cpu().T).argmax(-1)
        after = (probe @ target.float().cpu().T).argmax(-1)
        routing[name[:-len('.router.weight')]] = {'experts_before': value.shape[0], 'experts_after': target.shape[0],
                                                  'same_expert': round(float((before == after).float().mean()), 4)}
    summary = {k: v['parameters'] for k, v in rows.items()}
    return {'source': str(source), 'source_config': ckpt.read_manifest(source).get('config'), 'summary': summary,
            'categories': rows, 'routing': routing, 'function_preserving': False}
