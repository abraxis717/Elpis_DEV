#!/usr/bin/env python3
"""R11K: the accelerator entry points, runnable on the CPU reference and on CUDA when present.

    python -B tools/device_entry.py                      # CPU reference; CUDA entries BLOCKED without a device
    python -B tools/device_entry.py --device cuda        # on the target (RTX PRO 4000 Blackwell 24 GB)
                                                          # -> evidence/R11/device_readiness.json

Entry points: ``exactness`` (segmented against contiguous storage on the device, through the runtime),
``memory`` (shared and private bytes; CUDA allocator figures), ``latency`` (single drone), ``throughput``
(batched), ``divergence`` (appends and private bytes), ``conservation`` (device outputs against the CPU
reference within a stated tolerance: bit equality across devices is not expected).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src',
                                        'qualification', 'qualification/suites', 'tools')]
ENTRIES = ('exactness', 'memory', 'latency', 'throughput', 'divergence', 'conservation')
TOLERANCE = 1e-3                        # logits: device arithmetic against the CPU reference


def tower(config: str, device: str):
    import q10_swarm as q
    t = q.frozen(q.configs()[config])
    t.to(device)
    t.authority.capture()
    return t


def runtime(config: str, device: str, context: str = 'segmented'):
    from elpis_unified.swarm.exact import self_check
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    import torch
    exact = self_check(torch.float32, device)['ok']
    return SwarmRuntime(tower(config, device), RuntimeConfig(context=context, exact=exact))


def pages(n: int, seed: int = 100):
    import q10_swarm as q
    return q.context(seed, n)


def sync(device: str) -> None:
    if device == 'cuda':
        import torch
        torch.cuda.synchronize()


def play(rt, ids, steps: int, base) -> list:
    policies = ('direct', 'recurrent', 'refined', 'adaptive')
    out = []
    for i in range(steps):
        requests = []
        for k, d in enumerate(ids):
            policy = policies[(i + k) % 4]
            kwargs = {'prefix': base[(i + k) % len(base), :24]} if policy in ('refined', 'adaptive') else {}
            requests.append(rt.act(d, policy, byte=32 + (i * 7 + k) % 90, **kwargs))
        rt.run(requests)
        out += [(r.result()[1].cpu(), r.result()[2]) for r in requests]
        if i % 4 == 1:
            rt.run([rt.observe(ids[0], bytes(range(32, 96)))])
    return out


def exactness(device: str) -> dict:
    """On one device the segmented storage equals the contiguous storage bit for bit."""
    import torch
    base = pages(600)
    logs = {}
    for context in ('contiguous', 'segmented'):
        rt = runtime('full', device, context)
        ids = rt.create_many([dict(pages=base, prefix=base.reshape(-1)[:40 + k]) for k in range(4)])
        logs[context] = play(rt, ids, 12, base)
        product = rt.pool.product.modes if context == 'segmented' else None
        rt.close()
    equal = all(torch.equal(a[0], b[0]) and a[1] == b[1] for a, b in zip(logs['contiguous'], logs['segmented']))
    return {'equal': equal, 'actions': len(logs['segmented']),
            'bank_product_modes': {f'{k[1]}@{k[0]}': v for k, v in (product or {}).items()}}


def memory(device: str) -> dict:
    import torch
    out = {}
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    rt = runtime('evidence', device)
    base = pages(4096)
    ids = rt.create_many([dict(pages=base, prefix=base.reshape(-1)[:64])] * 16)
    for d in ids:
        rt.drones[d].session.materialize_evidence()
    if device == 'cuda':
        out['allocated_after_16_drones'] = torch.cuda.memory_allocated() - before
        out['peak_allocated'] = torch.cuda.max_memory_allocated()
    import divergent_scaling as D
    out['ownership'] = {k: v for k, v in D.ownership(rt, ids).items() if k != 'per_drone'}
    rt.close()
    return out


def latency(device: str) -> dict:
    rt = runtime('full', device)
    base = pages(1024)
    d = rt.create(base, base.reshape(-1)[:64])
    out = {}
    for policy in ('direct', 'recurrent'):
        samples = []
        for i in range(60):
            start = time.perf_counter()
            rt.run([rt.act(d, policy)])
            sync(device)
            if i >= 10:
                samples.append(time.perf_counter() - start)
        samples.sort()
        out[policy] = {'p50_ms': round(statistics.median(samples) * 1e3, 3),
                       'p99_ms': round(samples[int(.99 * len(samples))] * 1e3, 3)}
    rt.close()
    return out


def throughput(device: str) -> dict:
    rt = runtime('core', device)
    base = pages(32)
    ids = rt.create_many([dict(pages=base, prefix=base.reshape(-1)[:64])] * 256)
    for _ in range(3):
        rt.run([rt.act(d) for d in ids])
    start = time.perf_counter()
    for _ in range(10):
        rt.run([rt.act(d) for d in ids])
    sync(device)
    rate = 10 * len(ids) / (time.perf_counter() - start)
    rt.close()
    return {'drones': 256, 'bytes_per_second': round(rate, 1)}


def divergence(device: str) -> dict:
    import divergent_scaling as D
    rt = runtime('evidence', device)
    base = pages(8192)
    ids = rt.create_many([dict(pages=base, prefix=base.reshape(-1)[:64])] * 8)
    for d in ids:
        rt.drones[d].session.materialize_evidence()
    before = D.ownership(rt, ids)['private_mean']
    for k, d in enumerate(ids):
        rt.run([rt.observe(d, D.own_bytes(k, 0, 64))])
    after = D.ownership(rt, ids)['private_mean']
    rt.close()
    return {'private_bytes_added_per_drone_by_64B': after - before}


def conservation(device: str) -> dict:
    import torch
    base = pages(256)
    runs = {}
    for name in ('cpu', device):
        rt = runtime('full', name)
        ids = rt.create_many([dict(pages=base, prefix=base.reshape(-1)[:40 + k]) for k in range(4)])
        runs[name] = play(rt, ids, 16, base)
        rt.close()
    errors = [float((a[0] - b[0]).abs().max()) for a, b in zip(runs['cpu'], runs[device])]
    routes = all(a[1] == b[1] for a, b in zip(runs['cpu'], runs[device]))
    top1 = sum(int(a[0].argmax() == b[0].argmax()) for a, b in zip(runs['cpu'], runs[device]))
    del torch
    return {'max_logit_error': max(errors), 'within_tolerance': max(errors) <= TOLERANCE, 'tolerance': TOLERANCE,
            'routes_equal': routes, 'top1_agreement': top1 / len(errors), 'actions': len(errors)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--entries', default=','.join(ENTRIES))
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'device_readiness.json'))
    args = parser.parse_args(argv)
    import torch
    from harness import environment, git_head
    report = {'schema': 'elpis-device-readiness/1', 'environment': environment(), 'git': git_head(),
              'target': 'NVIDIA RTX PRO 4000 Blackwell 24 GB', 'cuda_available': torch.cuda.is_available(),
              'entries': {}}
    selected = args.entries.split(',')
    devices = ['cpu'] if args.device == 'cpu' else ['cpu', 'cuda']
    for device in devices:
        if device == 'cuda' and not torch.cuda.is_available():
            break
        report['entries'][device] = {name: globals()[name](device) for name in selected}
    if 'cuda' not in report['entries']:
        report['entries']['cuda'] = {name: {'status': 'BLOCKED', 'reason': 'no CUDA device on this host'}
                                     for name in selected}
    report['device_contract'] = {
        'host': ['context pages', 'cue directories', 'lexical postings', 'admission overlays', 'tail and recent bytes',
                 'scheduler queues and keys', 'accounting queues and tallies (CPU execution)'],
        'device': ['parameters', 'page keys', 'byte code table', 'address table', 'address bank group tensors and '
                   'appended rows', 'encoding cache arenas', 'recurrent state', 'device accounting tallies'],
        'transfers': ['each admission chunk or appended batch to the device once, to be encoded',
                      'per hop: at most 32 candidate windows (32 x 34 tokens) to the device, and the same tokens back '
                      'to the host to key the encoding cache',
                      'no transfer of a complete context after admission'],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({d: {k: v.get('status', 'ok') for k, v in e.items()} for d, e in report['entries'].items()}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
