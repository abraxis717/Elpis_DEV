#!/usr/bin/env python3
"""R12J: accelerator readiness of the relational substrate, routers, proposals and packed state.

The CPU side checks placement; where a CUDA device exists the same comparison runs
against the CPU reference within a tolerance. Without one, every accelerator gate
is BLOCKED and no accelerator property is claimed.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()
TOLERANCE = 1e-3
GATES = ('cuda_relational_forward_parity', 'cuda_relational_serving_parity', 'cuda_sparse_expert_batching',
         'cuda_frozen_training_step', 'cuda_kernel_latency', 'cuda_memory', 'blackwell_24gb_qualification')


def build(torch, device: str, substrate: str = 'dense'):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(substrate=substrate))).eval().requires_grad_(False)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in tower.relational.named_parameters():
            if 'heads' in name:
                p.add_(torch.randn(p.shape, generator=g) * 0.02)
        tower.relational.faculties['orient'].heads['orient_route'].bias.fill_(1.0)
    tower.to(device)
    tower.authority.capture()
    return tower


def outputs(torch, tower, device: str):
    """Batched forward logits and one relational serving action for two drones."""
    from elpis_unified.relational import fixtures, forward
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    ep = fixtures.lookup(3, rows=2)
    moved = type(ep)(**{f: (getattr(ep, f).to(device) if hasattr(getattr(ep, f), 'to') else getattr(ep, f))
                        for f in ep.__dataclass_fields__})
    with torch.no_grad():
        logits = forward.selected_logits(tower, forward.run(tower, moved, decisions='hard'))
    runtime = RelationalSwarmRuntime(tower)
    ids = runtime.create_many([dict(pages=ep.pages[r], prefix=ep.x[r, :1].to(torch.uint8)) for r in range(2)])
    requests = [runtime.propose(i, 'relational') for i in ids]
    runtime.run(requests)
    serving = torch.cat([r.result()[1] for r in requests])
    register = runtime.drones[ids[0]].session.register.value
    placement = {'logits': logits.device.type, 'serving': serving.device.type, 'register': register.device.type}
    runtime.close()
    return logits.cpu(), serving.cpu(), placement


def main() -> int:
    import torch
    torch.set_num_threads(1)
    suite = Suite('q12_device', 'R12', seed=40001)
    for substrate in ('dense', 'sparse'):
        logits, serving, placement = outputs(torch, build(torch, 'cpu', substrate), 'cpu')
        suite.check(set(placement.values()) == {'cpu'} and torch.isfinite(logits).all()
                    and torch.isfinite(serving).all(), f'cpu: {substrate} relational outputs and register placed with '
                    'the tower', placement=placement)
        if torch.cuda.is_available():
            clogits, cserving, cplacement = outputs(torch, build(torch, 'cuda', substrate), 'cuda')
            suite.check(set(cplacement.values()) == {'cuda'}, f'cuda: {substrate} placement', placement=cplacement)
            suite.check(float((clogits - logits).abs().max()) <= TOLERANCE, f'cuda: {substrate} forward parity',
                        max_error=float((clogits - logits).abs().max()))
            suite.check(float((cserving - serving).abs().max()) <= TOLERANCE, f'cuda: {substrate} serving parity',
                        max_error=float((cserving - serving).abs().max()))
    tower = build(torch, 'cpu')
    outputs(torch, tower, 'cpu')
    started = time.perf_counter()
    outputs(torch, tower, 'cpu')
    suite.metric('cpu_two_drone_admission_and_action_seconds', round(time.perf_counter() - started, 4))
    if not torch.cuda.is_available():
        for gate in GATES:
            suite.block(gate, 'no CUDA device on this host (target: RTX PRO 4000 Blackwell 24 GB)')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
