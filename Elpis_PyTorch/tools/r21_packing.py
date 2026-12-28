"""Time one expert bank in both execution modes (R21 §40: packed path).

    python -B tools/r21_packing.py --out evidence/R21/PACKING.json

Bank geometry is each preset's observe bank; rows are the number of positions dispatched in one call. ``reference``
already batches all rows of an expert in one multiplication; ``packed`` stacks the selected experts' weights into one
batched multiplication, which copies them on every call."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch

from elpis_unified.scale.experts import ExpertLayer, initialize
from elpis_unified.scale.presets import preset

MODES = ('reference', 'packed')


def measure(cfg, rows: int) -> dict:
    bank = cfg.observe
    layer = ExpertLayer(cfg.width, bank.experts, bank.hidden, bank.active)
    initialize(layer, 1)
    torch.nn.init.normal_(layer.router.weight, std=1.0)          # spread the routing so that rows use many experts
    x = torch.randn(rows, cfg.width)
    out, times = {}, {}
    with torch.no_grad():
        for mode in MODES:
            layer.mode = mode
            out[mode] = layer(x)
            samples = []
            for _ in range(max(3, 40 // rows)):
                started = time.perf_counter()
                layer(x)
                samples.append(time.perf_counter() - started)
            times[mode] = sorted(samples)[len(samples) // 2]
    chosen = layer.route(layer.norm(x))[0]
    return {'width': cfg.width, 'experts': bank.experts, 'hidden': bank.hidden, 'active': bank.active, 'rows': rows,
            'experts_used': int(torch.unique(chosen).numel()),
            'median_us': {m: round(1e6 * times[m]) for m in MODES},
            'packed_speedup': round(times['reference'] / times['packed'], 3),
            'max_difference': float((out['reference'] - out['packed']).abs().max())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--presets', default='elpis-200m,elpis-500m,elpis-1b')
    p.add_argument('--rows', default='1,8,64,512')
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    runs = []
    for name in a.presets.split(','):
        cfg = preset(name).config
        for rows in (int(r) for r in a.rows.split(',')):
            runs.append({'preset': name, **measure(cfg, rows)})
            print(name, rows, runs[-1]['median_us'], runs[-1]['packed_speedup'], flush=True)
    a.out.write_text(json.dumps({'device': 'cpu', 'threads': 1, 'torch': torch.__version__,
                                 'machine': platform.machine(), 'runs': runs}, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
