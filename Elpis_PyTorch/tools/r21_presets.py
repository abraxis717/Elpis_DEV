"""R21 preset evidence: for each size preset (and one arbitrary target) the plan, exact meta-device count, ownership,
active-parameter scenarios, FLOPs and the training-memory estimate against the declared Ouroboros profile.

    python -B tools/r21_presets.py --out FILE"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from elpis_unified.scale import accounting as acc
from elpis_unified.scale import factory, memory
from elpis_unified.scale.hardware import PROFILES
from elpis_unified.scale.planner import parse_count, plan_architecture
from elpis_unified.scale.presets import SIZES, preset

OPTIONS = {'gpu_adamw': ('cuda:0', 'adamw'), 'gpu_adamw_host': ('cuda:0', 'adamw-host'),
           'gpu_adafactor': ('cuda:0', 'adafactor'), 'cpu_adamw': ('cpu', 'adamw'), 'cpu_adafactor': ('cpu', 'adafactor')}


def record(plan) -> dict:
    cfg = plan.config
    meta = factory.build_elpis(config=cfg, device='meta')
    owners = {}
    for row in meta.inventory():
        owners[row['owner']] = owners.get(row['owner'], 0) + row['numel']
    experts = {o: None if s is None else {'experts': s.experts, 'hidden': s.hidden, 'width': s.width,
                                          'layers': s.layers, 'active': s.active}
               for o, s in (('si', cfg.si), ('observe', cfg.observe), ('orient', cfg.orient), ('decide', cfg.decide),
                            ('act', cfg.act))}
    card = PROFILES['ouroboros']['devices'][0]['memory_gib']
    host = PROFILES['ouroboros']['host_memory_gib']
    hardware = {}
    for name, (device, optimizer) in OPTIONS.items():
        found = memory.choose_microbatch(cfg, length=64, budget=4, precision='bf16' if device != 'cpu' else 'fp32',
                                         optimizer=optimizer, device=device, capacity_gib=card, host_gib=host)
        streams, length, checkpointing = found or (1, 64, True)
        e = memory.estimate(cfg, streams=streams, length=length, budget=4, optimizer=optimizer, device=device,
                            checkpointing=checkpointing)
        check = memory.feasibility(e, device=device, capacity_gib=card, host_gib=host)
        hardware[name] = {'streams': streams, 'length': length, 'checkpointing': checkpointing,
                          'device_peak_gib': e['device_peak_gib'], 'host_peak_gib': e['host_peak_gib'],
                          'components_gib': e['gib'], 'feasible': check['feasible'],
                          'margins': {k: v for k, v in check.items() if k != 'feasible'}}
    return {'name': cfg.name, 'target': plan.target, 'total': plan.counts['total'],
            'error_percent': round(100 * plan.error, 4), 'frozen': plan.counts['frozen'],
            'trainable': plan.counts['trainable'], 'meta_trainable': meta.trainable(),
            'meta_matches': meta.trainable() == plan.counts['trainable'], 'by_owner': owners,
            'width': cfg.width, 'blocks': cfg.blocks, 'heads': cfg.heads, 'kv_heads': cfg.kv_heads,
            'context': None if cfg.context is None else vars(cfg.context), 'banks': experts,
            'weight_storage_gib_fp32': round(4 * plan.counts['total'] / 1024 ** 3, 3),
            'active': {d: a['per_event'] for d, a in plan.active.items()},
            'always_active': max(a['always'] for a in plan.active.values()),
            'active_budget': plan.active_budget,
            'scenarios': {name: acc.scenario(cfg, events) for name, events in acc.SCENARIOS.items()},
            'context_flops_per_byte': acc.context_flops(cfg),
            'memory_traffic_bytes_per_event': {d: acc.memory_traffic(cfg, d) for d in ('observe', 'decide', 'act')},
            'ouroboros': hardware, 'notes': plan.notes}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    report = {'frozen_parameters': acc.FROZEN_PARAMETERS, 'profile': PROFILES['ouroboros'],
              'estimates': 'upper bounds; CUDA execution has not been run', 'presets': {}}
    for name in SIZES:
        report['presets'][name] = record(preset(name))
    report['arbitrary_750M'] = record(plan_architecture(parse_count('750M')))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, default=str) + '\n')
    for name, r in [*report['presets'].items(), ('750M', report['arbitrary_750M'])]:
        best = [k for k, v in r['ouroboros'].items() if v['feasible']]
        print(name, r['total'], r['error_percent'], 'active', max(r['active'].values()), 'feasible', best)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
