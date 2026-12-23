#!/usr/bin/env python3
"""Build the unified tower from a fresh initialization and run one forward pass.

    python -B examples/fresh_init.py

No external asset is needed. Fresh weights are not a historical checkpoint.
"""
from __future__ import annotations


def main() -> int:
    import torch

    from elpis_unified import ExpertConfig, TowerConfig, UnifiedTower, parameter_inventory

    configs = {'default': TowerConfig(), 'full (evidence + lexical)': TowerConfig.full(),
               'full + experts': TowerConfig.full(experts=ExpertConfig(sites=('orient', 'cross', 'decode')))}
    x = torch.tensor([list(b'hello, tower')])
    for label, config in configs.items():
        tower = UnifiedTower(config).eval()
        report = parameter_inventory(tower)
        with torch.no_grad():
            logits, _, state = tower(x)
        print(f'{label:28s} parameters={report["total_parameters"]:>9,}  logits={tuple(logits.shape)}  '
              f'state position={state.position}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
