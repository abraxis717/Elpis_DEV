#!/usr/bin/env python3
"""R11E: the ERSA step and complete bytes, against the R10 commit.

    python -B tools/ersa_study.py          # -> evidence/R11/ersa_specialization.json

* ``kernel``  the ERSA block graph alone, the commit (advance) and decision kernels for 1, 8 and 64 rows
              in eager, traced and (not bit-exact) compiled form, with build times; the two trees alternate and
              the median over repeats is reported;
* ``bytes``   complete bytes of one drone over 128 pages (core and full direct, evidence refined and
              recurrent; 1 and 4 threads), the R10 commit and the current tree in alternating processes.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from scheduler_study import PATHS, R10_COMMIT, make_runtime, specs  # noqa: E402


def timed(fn, reps: int, warm: int = 20) -> dict:
    for _ in range(warm):
        fn()
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    samples.sort()
    def at(q):
        return round(samples[min(len(samples) - 1, int(q * len(samples)))] * 1e6, 1)
    return {'p50_us': round(statistics.median(samples) * 1e6, 1), 'p95_us': at(.95), 'p99_us': at(.99),
            'max_us': at(1.0), 'n': len(samples)}


def worker_kernel(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(cfg.get('threads', 1))
    out: dict = {}
    for graph in ('eager', 'traced', 'compiled'):
        rt = make_runtime({'graph': graph, 'exact': graph != 'compiled'}, 'core')
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if graph != 'eager':
                rt.kernels.warm_up()
        build_s = time.perf_counter() - start
        row: dict = {'build_seconds': round(build_s, 2)}
        tower = rt.tower
        for n in (1, 8, 64):
            state = tower.new_state(n)
            with torch.no_grad():
                tower.encode_bytes(torch.randint(0, 256, (n, 9), generator=torch.Generator().manual_seed(1)), state)
            cells = [state.cells[0][i:i + 1].clone() for i in range(n)]
            tails = [state.tails[0][i:i + 1].clone() for i in range(n)]
            h = torch.randn(n, 128, generator=torch.Generator().manual_seed(2))
            hs = [h[i:i + 1].clone() for i in range(n)]
            reps = 300 if n == 1 else 80
            row[f'advance_{n}'] = timed(lambda: rt.kernels.advance(cells, tails, None, [(65,)] * n, [None] * n), reps)
            row[f'decide_{n}'] = timed(lambda: rt.kernels.decide(hs, 'one'), reps)
            if graph == 'traced' and n == 1:
                block, _ = rt.kernels.traced(1)
                with torch.no_grad():
                    z = tower.core.backbone.embed(torch.tensor([[65]]))
                    row['ersa_graph_alone'] = timed(lambda: block(z, cells[0], tails[0]), 500)
        out[graph] = row
    return out


def worker_bytes(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(cfg['threads'])
    rt = make_runtime(cfg.get('options', {}), cfg['config'])
    if hasattr(rt, 'warm_up'):
        rt.warm_up()
    spec = specs(1, 128)
    ids = rt.create_many(spec)
    route = cfg.get('route', 'direct')
    kwargs = {'prefix': spec[0]['pages'][9, :24]} if route == 'refined' else {}
    act = lambda: rt.run([rt.act(ids[0], route, **kwargs)])                  # noqa: E731
    result = timed(act, cfg.get('bytes', 1500), warm=cfg.get('warm', 100))
    session = rt.drones[ids[0]].session
    s = session._s
    result['private_state_bytes'] = sum(t.numel() * t.element_size() for t in (*s.cells, *s.tails, session._h))
    result['peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return result


WORKERS = {'kernel': worker_kernel, 'bytes': worker_bytes}


def run(section: str, cfg: dict, tree: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(tree / p) for p in PATHS), PYTHONDONTWRITEBYTECODE='1')
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps({'section': section, **cfg})],
                          capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=1800)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
    return {'config': cfg, **json.loads(proc.stdout.strip().splitlines()[-1])}


def medians(rows: list) -> dict:
    """The per-metric median of repeated kernel runs; every run is kept."""
    good = [r for r in rows if 'error' not in r]
    if not good:
        return {'runs': rows}

    def middle(values):
        return round(statistics.median(values), 2)
    out: dict = {}
    for graph in ('eager', 'traced', 'compiled'):
        cells = [r[graph] for r in good]
        out[graph] = {k: ({q: middle([c[k][q] for c in cells]) for q in cells[0][k]}
                          if isinstance(cells[0][k], dict) else middle([c[k] for c in cells]))
                      for k in cells[0]}
    return {**out, 'runs': rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--start', default=None)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'ersa_specialization.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        cfg = json.loads(args.worker)
        print(json.dumps(WORKERS[cfg.pop('section')](cfg)))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification')]
    from harness import environment, git_head
    repository = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], capture_output=True,
                                text=True, check=True).stdout.strip()
    report = {'schema': 'elpis-ersa/1', 'environment': environment(), 'git': git_head(), 'r10_commit': R10_COMMIT}
    with tempfile.TemporaryDirectory() as tmp:
        start = Path(args.start) if args.start else Path(tmp) / 'r10' / ROOT.name
        if not args.start:
            subprocess.run(['git', '-C', repository, 'worktree', 'add', '--detach', str(Path(tmp) / 'r10'),
                            R10_COMMIT], check=True, capture_output=True)
        try:
            kernel: dict = {'r10': [], 'r11': []}
            for k in range(args.repeats):
                for name in (('r10', 'r11') if k % 2 == 0 else ('r11', 'r10')):
                    kernel[name].append(run('kernel', {'threads': 1}, start if name == 'r10' else ROOT))
            report['kernel'] = {name: medians(rows) for name, rows in kernel.items()}
            print(json.dumps({'kernel': {name: {g: v.get('advance_1', {}).get('p50_us') for g, v in cell.items()
                                                if g != 'runs'} for name, cell in report['kernel'].items()}}),
                  flush=True)
            report['bytes'] = {}
            for config, route in (('core', 'direct'), ('full', 'direct'), ('evidence', 'refined'),
                                  ('evidence', 'recurrent')):
                extra = {'bytes': 200, 'warm': 20} if route == 'recurrent' else {}
                for threads in (1, 4):
                    runs: dict = {'r10': [], 'r11': []}
                    for k in range(args.repeats):
                        for name in (('r10', 'r11') if k % 2 == 0 else ('r11', 'r10')):
                            runs[name].append(run('bytes', {'config': config, 'route': route, 'threads': threads,
                                                            **extra}, start if name == 'r10' else ROOT))
                    cell = {name: {**{q: round(statistics.median(r[q] for r in rows), 1)
                                      for q in ('p50_us', 'p95_us', 'p99_us', 'max_us')},
                                   'private_state_bytes': rows[0]['private_state_bytes'], 'runs': rows}
                            for name, rows in runs.items()}
                    key = f'{config}/{route}/{threads}t'
                    report['bytes'][key] = cell
                    print(json.dumps({'bytes': key, **{n: (c['p50_us'], c['p99_us']) for n, c in cell.items()}}),
                          flush=True)
        finally:
            if not args.start:
                subprocess.run(['git', '-C', repository, 'worktree', 'remove', '--force', str(Path(tmp) / 'r10')],
                               capture_output=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
