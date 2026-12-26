#!/usr/bin/env python3
"""R11D: the APRA evidence recurrence against the R10 commit, component costs and exactness.

    python -B tools/recurrence_study.py          # -> evidence/R11/apra_recurrence_performance.json

Latency is measured on a single drone (one recurrent act per step). Every
variant, the R10 commit (from a git worktree) among them, runs alone in its own
process; processes are repeated in rotating order, and speedups compare the
median of the per-process medians. Variants:

* ``reference``      contiguous storage, the Tower's hop, no cache (R10 arithmetic);
* ``fused``          contiguous storage, fused frozen hop, no cache;
* ``fused_cache``    contiguous storage, fused hop, encoding cache;
* ``segmented``      segmented storage, fused hop, no cache;
* ``default``        segmented storage, fused hop, encoding cache (the runtime default).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R10_COMMIT = '66e0c0494eff996288e8efd54ef2c8f36092d9c1'
PATHS = ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')
PAGES = (128, 1024, 8192, 32768)
VARIANTS = {'reference': dict(context='contiguous', fused_hops=False, encoding_cache_bytes=0),
            'fused': dict(context='contiguous', fused_hops=True, encoding_cache_bytes=0),
            'fused_cache': dict(context='contiguous', fused_hops=True),
            'segmented': dict(context='segmented', fused_hops=True, encoding_cache_bytes=0),
            'default': dict(context='segmented', fused_hops=True)}


def tower(config: str = 'full'):
    import torch

    from elpis_unified import ExpertConfig, TowerConfig, UnifiedTower
    from elpis_unified.config import EXPERT_SITES
    configs = {'full': TowerConfig.full(), 'experts': TowerConfig.full(experts=ExpertConfig(sites=EXPERT_SITES))}
    t = UnifiedTower(configs[config]).eval().requires_grad_(False)
    if t.experts is not None:
        with torch.no_grad():
            t.experts.bank.down.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(7))
    t.authority.capture()
    return t


def context(pages: int, seed: int = 100):
    import torch
    return torch.randint(32, 127, (pages, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def act(rt, drone, **kwargs):
    request = rt.act(drone, 'recurrent', **kwargs)
    rt.run([request])
    return request.result()


def summary(samples: list) -> dict:
    s = sorted(samples)
    return {'n': len(s), 'p50_ms': round(statistics.median(s) * 1e3, 3),
            'p99_ms': round(s[min(len(s) - 1, int(0.99 * len(s)))] * 1e3, 3),
            'mean_ms': round(statistics.fmean(s) * 1e3, 3)}


# ----------------------------------------------------------------- workers
def worker_latency(cfg: dict) -> dict:
    import torch

    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    torch.set_num_threads(cfg['threads'])
    t = tower()
    out = {}
    for pages in cfg['pages']:
        built = {}
        for name in cfg['variants']:
            options = {} if name == 'r10' else VARIANTS[name]
            rt = SwarmRuntime(t, RuntimeConfig(**options))
            ctx = context(pages)
            drone = rt.create(ctx, ctx.reshape(-1)[:64])
            for _ in range(5):
                act(rt, drone)
            built[name] = (rt, drone, [])
        steps = cfg['steps'] if pages < 8192 else cfg['steps'] // 2
        for name, (rt, drone, samples) in built.items():
            for _ in range(steps):
                start = time.perf_counter()
                act(rt, drone)
                samples.append(time.perf_counter() - start)
        out[str(pages)] = {name: {'samples': samples, 'cache': rt.note().get('encodings')}
                           for name, (rt, drone, samples) in built.items()}
        for rt, drone, _ in built.values():
            rt.retire(drone)
    return out


def worker_profile(cfg: dict) -> dict:
    """Per-component time of a recurrent step (wrappers around the live functions)."""
    import torch

    import elpis_tower.components.addressing as addressing
    import elpis_unified.evidence as evidence
    import elpis_unified.swarm.drone as drone_module
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    torch.set_num_threads(cfg['threads'])
    t = tower()
    spent: collections.defaultdict = collections.defaultdict(float)

    def wrap(obj, name, label):
        original = getattr(obj, name)

        def timed(*args, **kwargs):
            start = time.perf_counter()
            value = original(*args, **kwargs)
            spent[label] += time.perf_counter() - start
            return value
        setattr(obj, name, timed)
        return original

    wrap(addressing, 'exact_topk', 'provider/candidate_cut')
    wrap(addressing.Addressing, 'score', 'provider/address_scoring')
    wrap(addressing.AddressProvider, '__call__', 'hop/provider')
    wrap(evidence.HopInterpretation, '_hop', 'hop/interpretation')
    wrap(evidence, 'read_page', 'interpretation/read')
    model = t.evidence.interpretation
    wrap(model.encoder, 'forward', 'interpretation/encoder')
    for name, label in (('describe', 'interpretation/describe'), ('fine_keys', 'interpretation/fine_keys'),
                        ('read', 'interpretation/read')):
        wrap(model.head, name, label)
    wrap(drone_module.Recurrence, 'step', 'step/hops')
    out = {}
    for pages in cfg['pages']:
        for name in ('reference', 'default'):
            rt = SwarmRuntime(t, RuntimeConfig(**VARIANTS[name]))
            for kernel, label in (('step', 'step/commit_ersa'), ('finish', 'step/finish')):
                if hasattr(rt.kernels, kernel):
                    wrap(rt.kernels, kernel, label)
            ctx = context(pages)
            drone = rt.create(ctx, ctx.reshape(-1)[:64])
            for _ in range(5):
                act(rt, drone)
            session = rt.drones[drone].session
            provider = session.resident_evidence.provider
            lexical, read_many = provider.lexical, provider.read_many

            def timed_lexical(*args, lexical=lexical):
                start = time.perf_counter()
                value = lexical(*args)
                spent['provider/lexical'] += time.perf_counter() - start
                return value

            def timed_read(*args, read_many=read_many):
                start = time.perf_counter()
                value = read_many(*args)
                spent['provider/read_pages'] += time.perf_counter() - start
                return value
            provider.lexical, provider.read_many = timed_lexical, timed_read
            spent.clear()
            steps, hops = cfg['steps'], 0
            start = time.perf_counter()
            for _ in range(steps):
                act(rt, drone)
                hops += len(session.last_evidence_path)
            total = time.perf_counter() - start
            row = {k: round(v / steps * 1e3, 3) for k, v in sorted(spent.items())}
            row.update({'step_total': round(total / steps * 1e3, 3), 'hops_per_step': round(hops / steps, 2),
                        'runtime_and_publication': round((total - spent['step/hops'] - spent['step/commit_ersa']
                                                          - spent['step/finish']) / steps * 1e3, 3)})
            out[f'{pages}/{name}'] = row
            rt.retire(drone)
    return out


def worker_parity(cfg: dict) -> dict:
    """Recurrent scripts with varying depth on the default runtime against single reference sessions."""
    import torch
    sys.path[:0] = [str(ROOT / 'qualification'), str(ROOT / 'qualification' / 'suites')]
    import q10_swarm as q

    from elpis_unified.swarm.runtime import RuntimeConfig
    out = {}
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        for config, pages, drones, steps in (('full', 32, 6, 30), ('full', 1300, 3, 24), ('experts', 64, 3, 16),
                                             ('full', 10, 2, 16)):
            tc = q.configs()[config]
            specs = q.build_specs(drones, pages=pages, contexts=2)
            scripts = [q.make_script(i, steps, policies=('recurrent', 'recurrent', 'direct'), evict=False)
                       for i in range(drones)]
            references = []
            for i in range(drones):
                reference = q.Reference(tc, specs[i][0], specs[i][1], specs[i][2])
                reference.run(scripts[i])
                references.append(reference)
            swarm = q.SwarmDrones(q.frozen(tc), specs, config=RuntimeConfig())
            logs = swarm.run(scripts)
            problems = [p for i in range(drones) if (p := q.compare_logs(references[i].log, logs[i])
                                                       or q.same_state(references[i].session, swarm.session(i)))]
            note = swarm.runtime.note()['encodings']
            out[f'{threads}t/{config}/{pages}'] = {'problems': problems[:3], 'acts': sum(
                1 for log in logs for e in log if e[0] == 'act'), 'cache': note}
        # variable depth: each drone asks its own number of hops every step
        tc = q.configs()['full']
        ctx = q.context(100, 96)
        references = [q.Reference(tc, ctx, ctx.reshape(-1)[:40 + i]) for i in range(4)]
        swarm = q.SwarmDrones(q.frozen(tc), [(ctx, ctx.reshape(-1)[:40 + i], None) for i in range(4)])
        rng, problems = random.Random(threads), []
        for _ in range(12):
            depths = [rng.randrange(1, 5) for _ in range(4)]
            requests = [swarm.runtime.propose(swarm.ids[i], 'recurrent', hops=depths[i]) for i in range(4)]
            swarm.runtime.run(requests)
            for i, request in enumerate(requests):
                expected_ticket, expected = references[i].session.prepare_recurrent(depths[i])
                ticket, logits, _ = request.result()
                path = swarm.session(i).last_evidence_path
                if not (torch.equal(logits, expected) and path == references[i].session.last_evidence_path
                        and len(path) == depths[i]):
                    problems.append(f'drone {i}: depth {depths[i]} differs')
                byte = int(expected.argmax())
                references[i].session.commit(expected_ticket, torch.tensor([[byte]]))
                swarm.runtime.run([swarm.runtime.commit(swarm.ids[i], ticket, byte)])
        out[f'{threads}t/variable_depth'] = {'problems': problems[:3], 'acts': 48}
    out['conservation'] = q.EXACT.note()
    return out


def worker_swarm(cfg: dict) -> dict:
    """Recurrent throughput of drones sharing one context, with the encoding cache on and off."""
    import torch

    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    torch.set_num_threads(cfg['threads'])
    t = tower()
    ctx = context(cfg['pages'])
    out: dict = {'config': cfg}
    built = {}
    for name, cache in (('cache', 32 << 20), ('no_cache', 0)):
        rt = SwarmRuntime(t, RuntimeConfig(encoding_cache_bytes=cache))
        ids = rt.create_many([dict(pages=ctx, prefix=ctx.reshape(-1)[:64 + 17 * k]) for k in range(cfg['n'])])
        rt.run([rt.act(d, 'recurrent') for d in ids])
        built[name] = (rt, ids, [])
    for k in range(cfg['rounds']):
        for name in (('cache', 'no_cache') if k % 2 == 0 else ('no_cache', 'cache')):
            rt, ids, walls = built[name]
            start = time.perf_counter()
            requests = [rt.act(d, 'recurrent') for d in ids]
            rt.run(requests)
            walls.append(time.perf_counter() - start)
            for r in requests:
                r.result()
    for name, (rt, ids, walls) in built.items():
        out[name] = {'recurrent_actions_per_second': round(cfg['n'] * len(walls) / sum(walls), 1),
                     'cache': rt.note()['encodings']}
    return out


WORKERS = {'latency': worker_latency, 'profile': worker_profile, 'parity': worker_parity, 'swarm': worker_swarm}


def run(section: str, cfg: dict, tree: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(tree / p) for p in PATHS), PYTHONDONTWRITEBYTECODE='1')
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps({'section': section, **cfg})],
                          capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=3600)
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr)[-4000:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def pooled(runs: list) -> dict:
    """``{pages: {variant: summary}}`` over every process's samples, with each process's median and the
    median of those (``p50_of_runs_ms``, robust to a slow process)."""
    out: dict = {}
    for result in runs:
        for pages, variants in result.items():
            for name, row in variants.items():
                entry = out.setdefault(pages, {}).setdefault(name, {'samples': [], 'medians_ms': [], 'cache': None})
                entry['samples'] += row['samples']
                entry['medians_ms'].append(round(statistics.median(row['samples']) * 1e3, 3))
                entry['cache'] = row['cache']
    for pages in out:
        for name, entry in out[pages].items():
            entry.update(summary(entry.pop('samples')))
            entry['p50_of_runs_ms'] = round(statistics.median(entry['medians_ms']), 3)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--start', default=None, help='a checkout of the R10 commit (default: a temporary worktree)')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--threads', default='1,4')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'apra_recurrence_performance.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        cfg = json.loads(args.worker)
        print(json.dumps(WORKERS[cfg.pop('section')](cfg)))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification')] + [str(ROOT / p) for p in PATHS]
    from harness import environment, git_head
    report = {'schema': 'elpis-recurrence/1', 'environment': environment(), 'git': git_head(),
              'r10_commit': R10_COMMIT, 'variants': VARIANTS}
    repository = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], capture_output=True,
                                text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        start = Path(args.start) if args.start else Path(tmp) / 'r10' / ROOT.name
        if not args.start:
            subprocess.run(['git', '-C', repository, 'worktree', 'add', '--detach', str(Path(tmp) / 'r10'),
                            R10_COMMIT], check=True, capture_output=True)
        try:
            report['latency'] = {}
            names = ['r10', *VARIANTS]
            for threads in [int(x) for x in args.threads.split(',')]:
                runs = []
                for k in range(args.repeats):
                    for name in names[k % len(names):] + names[:k % len(names)]:
                        cfg = {'threads': threads, 'pages': PAGES, 'steps': args.steps, 'variants': [name]}
                        runs.append(run('latency', cfg, start if name == 'r10' else ROOT))
                    print(json.dumps({'latency': threads, 'repeat': k + 1}), flush=True)
                table = pooled(runs)
                for pages, rows in table.items():
                    for name, row in rows.items():
                        row['speedup_over_r10'] = round(rows['r10']['p50_of_runs_ms'] / row['p50_of_runs_ms'], 2)
                report['latency'][f'{threads}_threads'] = table
        finally:
            if not args.start:
                subprocess.run(['git', '-C', repository, 'worktree', 'remove', '--force', str(Path(tmp) / 'r10')],
                               capture_output=True)
    report['profile_ms_per_step'] = run('profile', {'threads': 1, 'pages': (128, 1024), 'steps': 60}, ROOT)
    print(json.dumps({'profile': 'done'}), flush=True)
    report['parity'] = run('parity', {}, ROOT)
    print(json.dumps({'parity': {k: v.get('problems') for k, v in report['parity'].items() if 'problems' in v}}),
          flush=True)
    report['swarm'] = [run('swarm', {'threads': threads, 'n': 16, 'pages': 1024, 'rounds': 10}, ROOT)
                       for threads in (1, 4)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    one = report['latency'].get('1_threads', {})
    print(json.dumps({p: {n: (r['p50_of_runs_ms'], r['speedup_over_r10']) for n, r in rows.items()}
                      for p, rows in one.items()}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
