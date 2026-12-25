#!/usr/bin/env python3
"""R14J: the memory's second retrieval path, measured on trained weights (evaluation only).

    python -B tools/r14_value_retrieval.py --cache R14_CACHE --runs memory:mem_exact,integrated_calibration \
        --out evidence/R14/value_retrieval.json

A write whose value source is ``retrieved`` reads a resident page without a retrieval hop, so neither the hop cost
nor the hop accounting sees it. For each run and held-out entry, in hard serving: retrievals per position by the
route (hops) and by such writes, and, per scored kind, how often each happens at that kind's positions and the
accuracy there. The same entries are scored with the retrieved source unavailable (those writes blocked).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402

ENTRIES = ('lookup', 'chain', 'memory_mixed', 'register_lookup', 'delayed', 'local', 'lookup_64')


def measure(tower, seed: int, entries, blocked: bool, rates=None) -> dict:
    import torch

    from elpis_unified.relational import fixtures14, forward
    from elpis_unified.relational import memory_forward as mf
    from elpis_unified.relational.memory_control import VALUE_SOURCES
    retrieved = VALUE_SOURCES.index('retrieved')
    original = mf.value_table

    def without_retrieved(tower_, config, x, emb, found):
        values, present = original(tower_, config, x, emb, found)
        present = present.clone()
        present[..., retrieved] = 0
        return values * present[..., None], present

    if blocked:
        mf.value_table = without_retrieved
    out = {}
    try:
        for name in entries:
            totals: dict = {}
            positions = hops = value_reads = correct = scored = 0
            for ep in fixtures14.heldout(name, seed, fixtures14.INTEGRATED_EVALUATION):
                with torch.no_grad():
                    trace, record = mf.run(tower, ep, routes=forward.Routes(), decisions='hard', mode='hard',
                                           rates=rates, generator=torch.Generator().manual_seed(seed + 97))
                    logits = tower_logits(tower, trace)
                plan = trace.plan()
                pick = torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0]
                right = pick.argmax(-1) == ep.y
                write = (record.props.write > 0.5) & (record.props.write_value.argmax(-1) == retrieved) \
                    & (record.present[..., retrieved] > 0.5)
                positions += plan.numel()
                hops += int(plan.sum())
                value_reads += int(write.sum())
                correct += int(right[ep.mask].sum())
                scored += int(ep.mask.sum())
                for kind in ep.kind[ep.mask].unique().tolist():
                    at = ep.mask & (ep.kind == kind)
                    row = totals.setdefault(fixtures14.KINDS[kind], [0, 0, 0, 0])
                    row[0] += int(right[at].sum())
                    row[1] += int(at.sum())
                    row[2] += int((plan[at] > 0).sum())
                    row[3] += int(write[at].sum())
            out[name] = {'accuracy': correct / max(1, scored),
                         'hop_retrievals_per_position': hops / positions,
                         'value_retrievals_per_position': value_reads / positions,
                         'kinds': {k: {'accuracy': v[0] / v[1], 'n': v[1], 'route_hop_rate': v[2] / v[1],
                                       'retrieved_write_rate': v[3] / v[1]} for k, v in totals.items()}}
    finally:
        mf.value_table = original
    return out


def tower_logits(tower, trace):
    from elpis_unified.relational import memory_training as mt
    return mt._logits(tower, trace)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--runs', default='memory:mem_exact', help='study[:label], comma separated')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'value_retrieval.json'))
    parser.add_argument('--entries', default=','.join(ENTRIES))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import torch
    from harness import environment, git_head, sha256_file
    torch.set_num_threads(1)
    cache, out = Path(args.cache), Path(args.out)
    report = json.loads(out.read_text()) if out.is_file() else {'runs': {}}
    report.update(schema='elpis-r14-value-retrieval/1', environment=environment(), git=git_head(),
                  note='evaluation only; weights from the R14 runs (not published), identified by their digests; '
                       'held-out entries of fixtures14.INTEGRATED_EVALUATION at each run seed')
    for spec in args.runs.split(','):
        study, _, label = spec.partition(':')
        runs = json.loads((ROOT / 'evidence' / 'R14' / 'runs' / f'{study}.json').read_text())['runs']
        for run in runs:
            config = run['config']
            if run.get('error') or (label and config['label'] != label) or not config.get('save'):
                continue
            if config.get('relational', {}).get('memory') is None:
                continue
            path = cache / config['save']
            tower = r12.build_tower(config, cache)
            tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            tower.seal_inference()
            entries = args.entries.split(',')
            rates = tuple(run.get('training', {}).get('spec', {}).get('random_rates') or ()) or None
            record = {'study': study, 'label': config['label'], 'seed': config['seed'],
                      'weights_sha256': sha256_file(path), 'served': measure(tower, config['seed'], entries, False, rates),
                      'retrieved_source_blocked': measure(tower, config['seed'], entries, True, rates)}
            report['runs'][config['name']] = record
            summary = {n: (round(v['accuracy'], 3), round(v['value_retrievals_per_position'], 3),
                           round(v['hop_retrievals_per_position'], 3),
                           round(record['retrieved_source_blocked'][n]['accuracy'], 3))
                       for n, v in record['served'].items()}
            print(config['name'], json.dumps(summary), flush=True)
            out.write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
