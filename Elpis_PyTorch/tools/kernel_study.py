#!/usr/bin/env python3
"""R10E/H: the execution-variant experiments behind the runtime's kernel choices, rerunnable.

    python -B tools/kernel_study.py                  # -> evidence/R10/kernel_study.json
    python -B tools/kernel_study.py --sections vmap,chunks

Each section runs in a fresh interpreter. Errors are against each row's own
single-drone canonical execution. CPU wall clock on this host.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001


def median_ms(fn, reps: int = 20) -> float:
    for _ in range(2):
        fn()
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return round(sorted(samples)[len(samples) // 2] * 1e3, 3)


def sealed(config=None):
    from elpis_unified import TowerConfig, UnifiedTower
    tower = UnifiedTower(config or TowerConfig()).eval().requires_grad_(False)
    tower.authority.capture()
    return tower


def states(tower, n: int, g):
    import torch
    state = tower.new_state(n)
    with torch.no_grad():
        tower.encode_bytes(torch.randint(0, 256, (n, 9), generator=g), state)
    return state


def error(a, b) -> float:
    return float((a - b).abs().max())


def section_vmap() -> dict:
    """Explicit batching, torch.func.vmap and row-exact batching against per-row execution."""
    import torch
    from torch.func import vmap

    from elpis_unified.swarm.exact import RowExact
    from ooda_dev import specialized
    torch.set_num_threads(4)
    tower = sealed()
    m = tower.core.backbone
    block = m.blocks[0]
    graph = specialized.build_block_graph(block.ersa, block)
    g = torch.Generator().manual_seed(SEED)
    out = {}
    for n in (8, 64, 256):
        s = states(tower, n, g)
        cells, tails = s.cells[0].clone(), s.tails[0].clone()
        h = torch.randn(n, 128, generator=g)
        x = torch.randint(0, 256, (n, 1), generator=g)
        with torch.no_grad():
            decision_rows = torch.cat([tower.core.decision(h[i:i + 1], 'one', None) for i in range(n)])
            encode_rows = torch.cat([graph(m.embed(x[i:i + 1]), cells[i:i + 1], tails[i:i + 1])[1] for i in range(n)])

        def exact(fn):
            def run():
                with RowExact():
                    return fn()
            return run
        plain_decision = lambda: tower.core.decision(h, 'one', None)                                  # noqa: E731
        plain_encode = lambda: graph(m.embed(x), cells, tails)[1]                                     # noqa: E731
        variants = {
            'decision/batched': (plain_decision, decision_rows),
            'decision/vmap': (lambda: vmap(lambda v: tower.core.decision(v[None], 'one', None)[0])(h), decision_rows),
            'decision/row_exact': (exact(plain_decision), decision_rows),
            'ersa/batched': (plain_encode, encode_rows),
            'ersa/vmap': (lambda: vmap(lambda a, c, t: graph(m.embed(a[None]), c[None], t[None])[1][0])(x, cells, tails),
                          encode_rows),
            'ersa/row_exact': (exact(plain_encode), encode_rows),
        }
        for name, (fn, want) in variants.items():
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ms = median_ms(fn)
                got = fn()
            out[f'{name}/n{n}'] = {'ms': ms, 'max_error': error(got, want), 'exact': bool(torch.equal(got, want))}
    return out


def section_single_row() -> dict:
    """One drone, one byte: eager, specialized, traced, frozen, optimized and compiled."""
    import torch

    from ooda_dev import specialized
    out = {}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        tower = sealed()
        m = tower.core.backbone
        block = m.blocks[0]
        graph = specialized.build_block_graph(block.ersa, block)
        s = states(tower, 1, torch.Generator().manual_seed(SEED))
        cells, tails, x = s.cells[0].clone(), s.tails[0].clone(), torch.tensor([[65]])

        def step(x, c, t):
            z, c2, t2 = graph(m.embed(x), c, t)
            return tower.core.decision(z[:, -1], 'one', None), c2, t2

        class Step(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.tower = tower

            def forward(self, x, c, t):
                return step(x, c, t)

        def canonical():
            state = tower.new_state(1)
            state.cells, state.tails = [cells], [tails]
            return tower.core.decision(tower.encode_bytes(x, state)[:, -1], 'one', None)

        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            reference = canonical()
            row = {'canonical_eager': {'ms': median_ms(canonical, 100), 'exact': True}}

            def record(name, build):
                start = time.perf_counter()
                try:
                    fn = build()
                    fn(x, cells, tails)
                except Exception as exc:                       # an unsupported variant is a result
                    row[name] = {'unsupported': f'{type(exc).__name__}: {str(exc)[:200]}'}
                    return
                seconds = time.perf_counter() - start
                got = fn(x, cells, tails)[0]
                row[name] = {'ms': median_ms(lambda: fn(x, cells, tails), 100), 'exact': bool(torch.equal(got, reference)),
                             'max_error': error(got, reference), 'build_seconds': round(seconds, 2)}
            record('specialized_python', lambda: step)
            record('traced', lambda: torch.jit.trace(step, (x, cells, tails), check_trace=False))
            record('traced_frozen', lambda: torch.jit.freeze(
                torch.jit.trace(Step().eval(), (x, cells, tails), check_trace=False)))
            record('optimize_for_inference', lambda: torch.jit.optimize_for_inference(torch.jit.freeze(
                torch.jit.trace(Step().eval(), (x, cells, tails), check_trace=False))))
            record('torch_compile', lambda: torch.compile(step, dynamic=False))
        out[f'threads{threads}'] = row
    return out


def section_single_row_parts() -> dict:
    """Where one drone's ERSA step goes in the runtime's advance kernel."""
    import torch

    from elpis_unified.swarm.ops import Kernels, all_finite
    out = {}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        tower = sealed()
        kernels = Kernels(tower)
        kernels.warm_up()
        encode, _ = kernels.traced(1)
        s = states(tower, 1, torch.Generator().manual_seed(SEED))
        cells, tails = s.cells[0].clone(), s.tails[0].clone()
        parts: dict = {}

        def mark(name, since):
            now = time.perf_counter()
            parts.setdefault(name, []).append(now - since)
            return now
        with torch.no_grad():
            for _ in range(1500):
                a = time.perf_counter()
                tower.authority.check()
                a = mark('authority_check', a)
                x = torch.tensor([[65]], dtype=torch.long)
                a = mark('input_tensor', a)
                z = tower.core.backbone.embed(x)
                a = mark('embed', a)
                z, c, t = encode(z, cells, tails)
                a = mark('traced_ersa_block', a)
                h = tower.expert('orient', z)[:, -1]
                a = mark('orient_site', a)
                (all_finite(h) & all_finite(c)).tolist()
                a = mark('finite_checks', a)
                (c[..., :3] == cells[..., :3]).flatten(1).all(1).tolist()
                a = mark('protected_check', a)
                (h[0:1].clone(), c[0:1].clone(), t[0:1].clone())
                a = mark('row_clones', a)
        row = {f'{k}_us': round(sorted(v[100:])[len(v[100:]) // 2] * 1e6, 1) for k, v in parts.items()}
        row['advance_kernel_us'] = round(median_ms(
            lambda: kernels.advance([cells], [tails], None, [[65]], [None]), 400) * 1e3, 1)
        out[f'threads{threads}'] = row
    torch.set_num_threads(4)
    return out


def section_threads() -> dict:
    """One decision plus one ERSA step for n drones at 1, 2 and 4 intra-op threads, interleaved."""
    import torch

    from elpis_unified.swarm.ops import Kernels
    tower = sealed()
    kernels = Kernels(tower)
    kernels.warm_up()
    g = torch.Generator().manual_seed(SEED)
    out = {}
    for n in (1, 2, 4, 8, 16, 64, 256):
        s = states(tower, n, g)
        cells = [s.cells[0][i:i + 1].clone() for i in range(n)]
        tails = [s.tails[0][i:i + 1].clone() for i in range(n)]
        hs = [torch.randn(1, 128, generator=g) for _ in range(n)]
        data = [[65]] * n

        def run():
            kernels.advance(cells, tails, None, data, [None] * n)
            kernels.decide(hs, 'one')
        samples = {1: [], 2: [], 4: []}
        for _ in range(12 if n >= 64 else 30):
            for threads in samples:
                torch.set_num_threads(threads)
                start = time.perf_counter()
                run()
                samples[threads].append(time.perf_counter() - start)
        out[f'n{n}'] = {f'threads{t}_ms': round(sorted(v)[len(v) // 2] * 1e3, 3) for t, v in samples.items()}
    torch.set_num_threads(4)
    return out


def section_chunks() -> dict:
    """Batched multi-byte chunks against per-row chunks (why exact mode ingests one drone at a time)."""
    import torch

    from elpis_unified.swarm.exact import RowExact
    torch.set_num_threads(4)
    tower = sealed()
    g = torch.Generator().manual_seed(SEED)
    out = {}
    for n, length in ((2, 2), (2, 8), (8, 33), (8, 64)):
        s = states(tower, n, g)
        x = torch.randint(0, 256, (n, length), generator=g)

        def run(rows, mode):
            state = tower.new_state(len(x[rows]))
            state.cells, state.tails = [s.cells[0][rows].clone()], [s.tails[0][rows].clone()]
            with torch.no_grad(), mode:
                h = tower.encode_bytes(x[rows], state)[:, -1]
            return h, state.cells[0]
        singles = [run(slice(i, i + 1), contextlib.nullcontext()) for i in range(n)]
        want = torch.cat([h for h, _ in singles]), torch.cat([c for _, c in singles])
        row = {}
        for name, mode in (('batched', contextlib.nullcontext), ('row_exact', RowExact)):
            got = run(slice(0, n), mode())
            row[name] = {'ms': median_ms(lambda: run(slice(0, n), mode())), 'h_error': error(got[0], want[0]),
                         'cells_error': error(got[1], want[1])}
        row['per_row_ms'] = median_ms(lambda: [run(slice(i, i + 1), contextlib.nullcontext()) for i in range(n)])
        out[f'n{n}_bytes{length}'] = row
    return out


def section_temporal() -> dict:
    """The temporal policy update: per-sample cost, and whether its lag search can batch exactly."""
    import torch

    from elpis_unified.temporal import TemporalChannel
    torch.set_num_threads(4)
    g = torch.Generator().manual_seed(SEED)
    channels = [TemporalChannel(torch.randn(512, generator=g)) for _ in range(64)]
    values = torch.randn(64 * 20, generator=g).tolist()
    start = time.perf_counter()
    for k in range(20):
        for i, channel in enumerate(channels):
            channel.observe(values[k * 64 + i])
    per_sample = (time.perf_counter() - start) / (20 * 64)
    xd = torch.randn(64, 512, generator=g).double()
    lags = torch.arange(8, 65)
    index = 448 - lags[:, None] + torch.arange(64)[None, :]
    batched = lambda: (xd[:, None, 448:512] - xd[:, index]).abs().sum(dim=2)                         # noqa: E731
    single = lambda i: (xd[i, 448:512][None, :] - xd[i][index]).abs().sum(dim=1)                     # noqa: E731
    a = xd[:, 448:511] - xd[:, 448:511].mean(1, keepdim=True)
    dots = torch.stack([a[i] @ a[i] for i in range(64)])
    return {'observe_us_per_sample': round(per_sample * 1e6, 1),
            'lag_search': {'loop_ms': median_ms(lambda: [single(i) for i in range(64)]),
                           'batched_ms': median_ms(batched),
                           'exact': all(torch.equal(batched()[i], single(i)) for i in range(64))},
            'dot_products': {'sum_of_products_exact': bool(torch.equal((a * a).sum(1), dots)),
                             'vecdot_exact': bool(torch.equal(torch.linalg.vecdot(a, a), dots)),
                             'bmm_exact': bool(torch.equal(torch.bmm(a[:, None], a[:, :, None])[:, 0, 0], dots))}}


def section_evidence_encoder() -> dict:
    """The hop's candidate encoder for one drone against several drones' candidates in one call."""
    import torch

    from elpis_tower.interfaces.candidates import OVERLAP, PAGE
    from elpis_unified import EvidenceRefinerConfig, TowerConfig
    from elpis_unified.evidence import ByteView
    torch.set_num_threads(4)
    tower = sealed(TowerConfig(evidence=EvidenceRefinerConfig()))
    encoder = tower.evidence.interpretation.encoder
    view = ByteView(tower.core.backbone.embed.weight, tower.evidence.special)
    g = torch.Generator().manual_seed(SEED)
    out = {}
    for drones in (2, 8):
        tokens = torch.randint(0, 256, (32 * drones, PAGE + OVERLAP), generator=g)
        valid = torch.ones_like(tokens, dtype=torch.bool)

        def encode(lo, hi):
            with torch.no_grad():
                return encoder(view(tokens[lo:hi]), tokens[lo:hi], valid[lo:hi])
        separate = lambda: [encode(32 * i, 32 * (i + 1)) for i in range(drones)]                    # noqa: E731
        together = lambda: encode(0, 32 * drones)                                                   # noqa: E731
        out[f'drones{drones}'] = {'separate_ms': median_ms(separate), 'batched_ms': median_ms(together),
                                  'max_error': error(together(), torch.cat(separate()))}
    return out


def section_heap(freeze: bool) -> dict:
    """256-drone rounds with and without freezing the long-lived heap first."""
    import torch

    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    torch.set_num_threads(4)
    runtime = SwarmRuntime(sealed(), RuntimeConfig(freeze_heap=freeze))
    ctx = torch.randint(32, 127, (32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(SEED))
    ids = runtime.create_many([dict(pages=ctx, prefix=ctx.reshape(-1)[:64])] * 256)
    for _ in range(3):
        runtime.run([runtime.act(i) for i in ids])
    collections_seen = []

    def callback(phase, info):
        if phase == 'start':
            collections_seen.append([info['generation'], time.perf_counter()])
        elif collections_seen:
            collections_seen[-1].append(time.perf_counter())
    gc.callbacks.append(callback)
    rounds = []
    for _ in range(100):
        start = time.perf_counter()
        runtime.run([runtime.act(i) for i in ids])
        rounds.append(time.perf_counter() - start)
    gc.callbacks.remove(callback)
    rounds.sort()
    pauses = [(c[0], c[2] - c[1]) for c in collections_seen if len(c) == 3]
    return {'round_p50_ms': round(rounds[50] * 1e3, 2), 'round_p99_ms': round(rounds[99] * 1e3, 2),
            'round_max_ms': round(rounds[-1] * 1e3, 2),
            'gc_ms_per_round': round(sum(p for _, p in pauses) * 10, 3),
            'max_pause_ms_by_generation': {str(n): round(max([p for g_, p in pauses if g_ == n] or [0]) * 1e3, 2)
                                           for n in (0, 1, 2)},
            'frozen_objects': gc.get_freeze_count()}


SECTIONS = {'vmap': section_vmap, 'single_row': section_single_row, 'single_row_parts': section_single_row_parts,
            'threads': section_threads,
            'chunks': section_chunks, 'temporal': section_temporal, 'evidence_encoder': section_evidence_encoder,
            'heap': lambda: section_heap(False), 'heap_frozen': lambda: section_heap(True)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--sections', default=','.join(SECTIONS))
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R10' / 'kernel_study.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        print(json.dumps(SECTIONS[args.worker]()))
        return 0
    sys.path.insert(0, str(ROOT / 'qualification'))
    from harness import environment, git_head
    out = Path(args.out)
    previous = json.loads(out.read_text()) if out.is_file() else {}
    report = {'schema': 'elpis-kernel-study/1', 'environment': environment(), 'git': git_head(),
              'sections': previous.get('sections', {})}
    failed = []
    for name in args.sections.split(','):
        proc = subprocess.run([sys.executable, '-B', __file__, '--worker', name], capture_output=True, text=True,
                              cwd=str(ROOT), timeout=3600)
        if proc.returncode:
            report['sections'][name] = {'error': (proc.stdout + proc.stderr)[-3000:]}
            failed.append(name)
        else:
            report['sections'][name] = json.loads(proc.stdout.strip().splitlines()[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1) + '\n')
        print(name, 'FAILED' if name in failed else 'done', flush=True)
    print(f'wrote {out}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
