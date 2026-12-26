#!/usr/bin/env python3
"""R11B: the segment geometry, measured: sharing granularity against scoring cost.

    python -B tools/geometry_study.py          # -> evidence/R11/segment_geometry.json

A geometry is (pages per block, admitted blocks per cue directory, admitted 512-page chunks per bank and
posting group). Each runs in its own process over 32768 pages with address banks, and measures:

* what a second admission that differs only in its first page cannot share;
* a 64-byte append (private bytes per drone);
* the bank product ``bank @ q`` at 1 and 4 threads, one recurrent step, and eviction of a quarter;
* bit-exact agreement of the recurrent logits with contiguous storage.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import segmented_study as st                                                    # noqa: E402

PAGES = 32768
GEOMETRIES = ((512, 1, 1), (512, 4, 4), (512, 8, 8), (512, 32, 32), (2048, 8, 8))      # default: (512, 8, 8)


def worker(cfg: dict) -> dict:
    import torch

    from elpis_unified.swarm import segmented, segmented_evidence
    block, directory, group = cfg['geometry']
    segmented.SegmentPool.__init__.__kwdefaults__.update(block_pages=block, group_blocks=directory)
    segmented_evidence.GROUP_SEGMENTS = group
    rt, reference = st.make_runtime('segmented'), st.make_runtime('contiguous')
    base = st.context(PAGES)
    other = base.clone()
    other[0] += 1                                                    # uint8 wraps
    a, b = (rt.create(pages, pages.reshape(-1)[:64]) for pages in (base, other))
    c = reference.create(base, base.reshape(-1)[:64])
    for runtime, drone in ((rt, a), (rt, b), (reference, c)):
        runtime.drones[drone].session.materialize_evidence()
    owned = st.ownership(rt, [a, b])
    out: dict = {'config': cfg, 'pool_blocks': rt.pool.note().get('blocks'),
                 'first_page_differs': {'private_mean': owned['private_mean'], 'shared_bytes': owned['shared_bytes']}}
    payload = st.own_bytes(a, 64)
    for runtime, drone in ((rt, a), (reference, c)):
        st.run_one(runtime, runtime.observe(drone, payload))
    out['append_64_private'] = st.ownership(rt, [a, b])['private'][a] - owned['private'][a]

    session = rt.drones[a].session
    bank = session._evidence_bank()
    v = torch.nn.functional.normalize(torch.randn(64, generator=torch.Generator().manual_seed(1)), dim=-1)
    for threads in (1, 4):
        torch.set_num_threads(threads)
        samples = []
        for _ in range(40):
            start = time.perf_counter()
            bank.provider.bank @ v
            samples.append(time.perf_counter() - start)
        out[f'bank_product_{threads}t_us'] = round(statistics.median(samples) * 1e6, 1)

    steps, equal = [], True
    for _ in range(12):
        requests = [runtime.act(drone, 'recurrent') for runtime, drone in ((rt, a), (reference, c))]
        start = time.perf_counter()
        rt.run([requests[0]])
        steps.append(time.perf_counter() - start)
        reference.run([requests[1]])
        (x, p, _), (y, q, _) = (r.result() for r in requests)
        equal &= x == y and torch.equal(p, q)
    out['recurrent_step_p50_ms'] = round(statistics.median(steps[2:]) * 1e3, 3)
    out['exact_against_contiguous'] = bool(equal)
    start = time.perf_counter()
    session.evict_oldest(PAGES // 4)
    out['evict_quarter_ms'] = round((time.perf_counter() - start) * 1e3, 3)
    out['materializations'] = rt.pool.product.materializations
    return out


def run(cfg: dict) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps(cfg)], capture_output=True,
                          text=True, cwd=str(ROOT), timeout=1800)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'segment_geometry.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        print(json.dumps(worker(json.loads(args.worker))))
        return 0
    from harness import environment, git_head
    runs: dict = {g: [] for g in GEOMETRIES}
    for k in range(args.repeats):                                 # rotating order: host drift hits all alike
        shift = k % len(GEOMETRIES)
        for geometry in GEOMETRIES[shift:] + GEOMETRIES[:shift]:
            runs[geometry].append(run({'geometry': geometry}))
    rows = []
    for geometry, results in runs.items():
        good = [r for r in results if 'error' not in r]
        if not good:
            rows.append(results[0])
            print(json.dumps({'geometry': geometry, 'error': results[0]['error'][-500:]}), flush=True)
            continue
        row = dict(good[0])
        for key in ('bank_product_1t_us', 'bank_product_4t_us', 'recurrent_step_p50_ms', 'evict_quarter_ms'):
            row[key] = round(statistics.median(r[key] for r in good), 3)
        row['exact_against_contiguous'] = all(r['exact_against_contiguous'] for r in good)
        row['runs'] = len(good)
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k != 'config'} | {'geometry': geometry}), flush=True)
    report = {'schema': 'elpis-segment-geometry/1', 'environment': environment(), 'git': git_head(),
              'pages': PAGES, 'default': [512, 8, 8], 'geometries': rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
