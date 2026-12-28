"""Which experts run for each byte, and what routing costs (R21 §40: expert traces and overhead).

    python -B tools/r21_traces.py --out evidence/R21/EXPERT_TRACES.json

Untrained weights, the scripted ``multi`` sequence of ``r21_perf.py`` (recall, two observations, two refinements,
answer), one CPU thread. A trace lists the calls of one byte in order as ``[bank, expert ids]``; ``routing_share`` is
the time spent choosing experts (the router) as a part of the time inside the banks."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import r21_perf
from elpis_unified.scale import factory, training
from elpis_unified.scale.corpus import context_pages
from elpis_unified.scale.experts import ExpertLayer


def trace(model, bytes_: int) -> dict:
    layers = {name: m for name, m in model.tower.relational.r21.named_modules() if isinstance(m, ExpertLayer)}
    calls, spent, handles = [], {'router': 0.0, 'banks': 0.0}, []
    for name, layer in layers.items():
        def route(x, name=name, choose=layer.route):
            started = time.perf_counter()
            index, weight, probs = choose(x)
            spent['router'] += time.perf_counter() - started
            calls.append([name, sorted(set(index.reshape(-1).tolist()))])
            return index, weight, probs
        layer.route = route
        started = []
        handles.append(layer.register_forward_pre_hook(lambda m, a, s=started: s.append(time.perf_counter())))
        handles.append(layer.register_forward_hook(
            lambda m, a, o, s=started: spent.__setitem__('banks', spent['banks'] + time.perf_counter() - s.pop())))
    marks = []
    teacher = lambda env: r21_perf.Scripted(env, r21_perf.SCRIPTS['multi'])                   # noqa: E731
    training.generate(model, r21_perf.PROMPT, bytes_, budget=len(r21_perf.SCRIPTS['multi']), teacher=teacher,
                      on_byte=lambda: marks.append(len(calls)))
    for h in handles:
        h.remove()
    for layer in layers.values():
        del layer.route
    per_byte = [calls[a:b] for a, b in zip([0, *marks], marks)][len(r21_perf.PROMPT):]
    ran = {(name, e) for byte in per_byte for name, ids in byte for e in ids}
    return {'banks': {n: len(m.experts) for n, m in layers.items()}, 'bytes': len(per_byte), 'traces': per_byte,
            'bank_calls_per_byte': max(len(b) for b in per_byte),
            'distinct_experts_over_bytes': len(ran), 'experts_total': sum(len(m.experts) for m in layers.values()),
            'routing_share': round(spent['router'] / max(spent['banks'], 1e-9), 4),
            'router_parameters': sum(m.router.weight.numel() for m in layers.values())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--models', default='5M,elpis-200m')
    p.add_argument('--bytes', type=int, default=3)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    r21_perf.HIT_KEY = context_pages(r21_perf.PROMPT)[0, 8:24].long()[None]
    out = {'script': r21_perf.SCRIPTS['multi'], 'note': 'untrained weights; operations scripted; CPU only', 'models': {}}
    for name in a.models.split(','):
        model = factory.build_elpis(**({'preset': name} if name.startswith('elpis-') else {'target_parameters': name}))
        out['models'][name] = trace(model, a.bytes)
        r = out['models'][name]
        print(name, 'calls/byte', r['bank_calls_per_byte'], 'distinct', r['distinct_experts_over_bytes'], '/',
              r['experts_total'], 'routing share', r['routing_share'], flush=True)
    a.out.write_text(json.dumps(out) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
