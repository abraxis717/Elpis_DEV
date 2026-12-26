#!/usr/bin/env python3
"""R10D: which components can share one instance, measured.

    python -B tools/component_sharing.py          # -> evidence/R10/COMPONENT_SHARING_MATRIX.json

For every component the same inputs for ``ITEMS`` drones are computed with

    independent  one instance per drone (the reference),
    serial       one shared instance, drones one after another,
    interleaved  one shared instance, drones' operations in shuffled order,
    batched      one shared instance, one batched call (row-exact),
    concurrent   one shared instance, four threads at once (with the default
                 intra-op threads, and with one intra-op thread per worker),

and each mode is compared to the reference for bit equality. Module attributes
that change during execution are recorded (mutable state on shared modules).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = 16
THREADS = 4
PASSES = 25


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, (time.perf_counter() - start)


def equal(a, b) -> bool:
    import torch
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def module_attributes(tower) -> dict:
    """Non-parameter attributes of every module (values summarized)."""
    import torch
    out = {}
    for name, module in tower.named_modules():
        for key, value in vars(module).items():
            if key.startswith('_parameters') or key in ('_modules', '_buffers', '_non_persistent_buffers_set') \
                    or key.startswith('_backward') or key.startswith('_forward') or key.startswith('_state_dict') \
                    or key.startswith('_load'):
                continue
            if isinstance(value, torch.Tensor):
                out[f'{name}.{key}'] = ('tensor', value.data_ptr(), float(value.float().sum()))
            elif isinstance(value, (int, float, bool, str, type(None))):
                out[f'{name}.{key}'] = ('value', value)
            elif isinstance(value, dict):
                out[f'{name}.{key}'] = ('dict', repr(sorted(value))[:200], sum(len(repr(v)) for v in value.values()))
            elif isinstance(value, (list, set, tuple)):
                out[f'{name}.{key}'] = ('sequence', len(value), repr(value)[:80])
            else:
                out[f'{name}.{key}'] = ('object', id(value))
        for key, buffer in module._buffers.items():
            if buffer is not None:
                out[f'{name}.{key}'] = ('buffer', buffer.data_ptr(), float(buffer.float().sum()))
    return out


def measure(reference_towers, shared, fn, items, *, batched=None, interleave_steps=1) -> dict:
    """``fn(tower, item)`` for every item under each sharing mode."""
    import torch
    results = {}
    expected, seconds = timed(lambda: [fn(reference_towers[i % len(reference_towers)], x) for i, x in enumerate(items)])
    results['independent'] = {'exact': True, 'us_per_item': round(seconds / len(items) * 1e6, 1)}
    got, seconds = timed(lambda: [fn(shared, x) for x in items])
    results['serial'] = {'exact': equal(got, expected), 'us_per_item': round(seconds / len(items) * 1e6, 1)}
    order = list(range(len(items)))
    random.Random(1).shuffle(order)
    out = [None] * len(items)
    _, seconds = timed(lambda: [out.__setitem__(i, fn(shared, items[i])) for i in order for _ in range(interleave_steps)])
    results['interleaved'] = {'exact': equal(out, expected), 'us_per_item': round(seconds / len(items) * 1e6, 1)}
    if batched is not None:
        got, seconds = timed(lambda: batched(shared, items))
        results['batched'] = {'exact': equal(got, expected), 'us_per_item': round(seconds / len(items) * 1e6, 1)}
    else:
        results['batched'] = {'exact': None, 'reason': 'no batched kernel'}
    results['concurrent'] = concurrent(shared, fn, items, expected)
    intra = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        results['concurrent_one_intraop_thread'] = concurrent(shared, fn, items, expected)
    finally:
        torch.set_num_threads(intra)
    return results


def concurrent(shared, fn, items, expected) -> dict:
    """Each of ``THREADS`` workers repeatedly computes its items on the shared instance."""
    import torch
    mismatches, errors = [], []

    def worker(k):
        try:
            with torch.no_grad():
                for _ in range(PASSES):
                    for i in range(k, len(items), THREADS):
                        if not equal(fn(shared, items[i]), expected[i]):
                            mismatches.append(i)
        except Exception as exc:       # recorded, not raised: the matrix reports it
            errors.append(f'{type(exc).__name__}: {exc}')

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(THREADS)]
    _, seconds = timed(lambda: [t.start() for t in threads] + [t.join() for t in threads])
    return {'exact': not mismatches and not errors, 'mismatches': len(mismatches), 'calls': PASSES * len(items),
            'errors': errors[:3], 'us_per_item': round(seconds / (PASSES * len(items)) * 1e6, 1)}


def verdict(results) -> str:
    if not results['serial']['exact'] or not results['interleaved']['exact']:
        return 'independent_instance_required'
    if results['batched'].get('exact') and results['concurrent']['exact']:
        return 'shared_batched_and_concurrent'
    if results['batched'].get('exact'):
        return 'shared_batched'
    if results['concurrent']['exact']:
        return 'shared_concurrent'
    return 'shared_serial_only'


def build() -> dict:
    import torch

    from elpis_unified import EvidenceRefinerConfig, ExpertConfig, TowerConfig, UnifiedTower
    from elpis_unified.config import EXPERT_SITES
    from elpis_unified.swarm.context import ContextPool, SharedCarrier
    from elpis_unified.swarm.exact import RowExact
    from elpis_unified.temporal import TemporalChannel
    torch.manual_seed(40001)
    config = TowerConfig.full(evidence=EvidenceRefinerConfig(), experts=ExpertConfig(sites=EXPERT_SITES))

    def sealed():
        tower = UnifiedTower(config).eval().requires_grad_(False)
        with torch.no_grad():
            tower.experts.bank.down.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(7))
        tower.authority.capture()
        return tower
    core = UnifiedTower(TowerConfig()).eval().requires_grad_(False)
    core.authority.capture()
    shared, refs = sealed(), [sealed(), sealed()]
    g = torch.Generator().manual_seed(1)
    states = []
    for i in range(ITEMS):
        s = shared.new_state(1)
        with torch.no_grad():
            shared.encode_bytes(torch.randint(32, 127, (1, 9 + i), generator=g), s)
        states.append(s)
    hs = [torch.randn(1, 128, generator=g) for _ in range(ITEMS)]
    pages = [torch.randint(32, 127, (16, 32), dtype=torch.uint8, generator=g) for _ in range(ITEMS)]
    mask = (torch.arange(32)[None, :] < 24)

    def cat_states(items):
        template = shared.new_state(len(items))
        template.cells = [torch.cat([s.cells[0] for s, _ in items])]
        template.tails = [torch.cat([s.tails[0] for s, _ in items])]
        template.history = torch.cat([s.history for s, _ in items])
        return template

    def clone_state(tower, s):
        state = tower.new_state(1)
        state.cells, state.tails, state.history = [s.cells[0].clone()], [s.tails[0].clone()], s.history.clone()
        return state

    def ersa(tower, item):
        s, byte = item
        state = clone_state(tower, s)
        with torch.no_grad():
            h = tower.encode_bytes(byte, state)[:, -1]
        return h, state.cells[0], state.tails[0]

    def ersa_batched(tower, items):
        state = cat_states(items)
        with torch.no_grad(), RowExact():
            h = tower.encode_bytes(torch.cat([b for _, b in items]), state)[:, -1]
        return [(h[i:i + 1], state.cells[0][i:i + 1], state.tails[0][i:i + 1]) for i in range(len(items))]

    def split(t):
        return [t[i:i + 1] for i in range(len(t))]

    def simple(function, batched_args=lambda items: (torch.cat(items),)):
        def one(tower, item):
            with torch.no_grad():
                return function(tower, *((item,) if not isinstance(item, tuple) else item))

        def batch(tower, items):
            with torch.no_grad(), RowExact():
                return split(function(tower, *batched_args(items)))
        return one, batch

    bytes_in = [torch.randint(32, 127, (1, 1), generator=g) for _ in range(ITEMS)]
    pairs = list(zip(states, bytes_in))
    codes = [torch.tanh(torch.randn(1, 128, generator=g)) for _ in range(ITEMS)]
    signals = [float(x) for x in torch.rand(ITEMS, generator=g) * 2 - 1]

    matrix = {}
    attributes_before = module_attributes(shared)

    def add(name, results, mutable=(), note=''):
        matrix[name] = {'modes': results, 'verdict': verdict(results), 'mutable_attributes': list(mutable),
                        'note': note}

    add('HARP page encoding', measure(refs, shared, lambda t, p: torch.nn.functional.normalize(
        t.harp.encode_page(p.long(), mask.expand_as(p)), dim=-1), pages,
        batched=lambda t, items: list(torch.nn.functional.normalize(t.harp.encode_page(
            torch.cat(items).long(), mask.expand(16 * len(items), 32)), dim=-1).split(16))),
        note='pages of different drones are independent rows of one encoder call')
    one, batch = simple(lambda t, h: t.harp.project_query(h))
    add('HARP query projection', measure(refs, shared, one, hs, batched=batch))

    pool = ContextPool(shared)
    carriers = []
    for i in range(ITEMS):
        c = SharedCarrier(pool)
        c.admit(shared.harp, pages[i % 3], authority=shared.authority)
        carriers.append(c)

    def read(tower, item):
        k, h = item
        carrier = carriers[k]
        try:
            selection, code = carrier.read(tower.harp, pages[k % 3][3, :24], h, generation=carrier.generation,
                                           requested=True)
        except LookupError:
            return -1
        return selection, code

    add('HARP resident retrieval', measure([shared], shared, read, list(enumerate(hs))),
        note='per-drone carrier over shared content; candidate sets are per drone (not batched)')

    from elpis_unified.swarm.segmented import SegmentPool
    segments = SegmentPool(shared)
    chains = []
    for i in range(ITEMS):
        chain = segments.carrier()
        chain.admit(shared.harp, pages[i % 3], authority=shared.authority)
        chains.append(chain)

    def segmented_read(tower, item):
        k, h = item
        try:
            return chains[k].read(tower.harp, pages[k % 3][3, :24], h, generation=chains[k].generation,
                                  requested=True)
        except LookupError:
            return -1
    add('HARP resident retrieval (segmented)', measure([shared], shared, segmented_read, list(enumerate(hs))),
        note='per-drone chain over content-addressed blocks and directories')
    add('ERSA recurrent transition', measure(refs, shared, ersa, pairs, batched=ersa_batched))
    one, batch = simple(lambda t, h: t.latent(h))
    add('APRA decision latent', measure(refs, shared, one, hs, batched=batch))
    one, batch = simple(lambda t, h, c: t.refined_logits(h, c),
                        batched_args=lambda items: (torch.cat([a for a, _ in items]), torch.cat([b for _, b in items])))
    add('APRA anchored refinement', measure(refs, shared, one, list(zip(hs, codes)), batched=batch))
    one, batch = simple(lambda t, z: t.emit(z))
    add('Decode readout', measure(refs, shared, one, hs, batched=batch))

    archive = torch.randint(32, 127, (1, 32 * 8), generator=g)

    def evidence(tower, h):
        with torch.no_grad():
            z, trace = tower.evidence_refine(h, archive, archive[:, :24])
        return z, trace['path']

    add('APRA evidence recurrence', measure(refs, shared, evidence, hs),
        mutable=['EvidenceRefiner.interpretation.hop_transform (was assigned per call; now a context variable)'],
        note='interleaved per hop in the runtime; the block encoder is not batched across drones (measured 1.15-1.25x)')

    def sophontic(tower, item):
        cells, signal = item
        with torch.no_grad():
            state = tower.new_state(1)
            state.cells = [cells.clone()]
            return tower.condition(state, torch.tensor([signal])).cells[0]

    def sophontic_batched(tower, items):
        with torch.no_grad(), RowExact():
            state = tower.new_state(len(items))
            state.cells = [torch.cat([c for c, _ in items])]
            return split(tower.condition(state, torch.tensor([s for _, s in items])).cells[0])

    add('Sophontic conditioning / TBCC coupling', measure(refs, shared, sophontic,
                                                          [(s.cells[0], v) for s, v in zip(states, signals)],
                                                          batched=sophontic_batched))

    def expert(tower, h):
        with torch.no_grad():
            return tower.experts.residual('decide', h)

    def expert_batched(tower, items):
        with torch.no_grad(), RowExact():
            return split(tower.experts.residual('decide', torch.cat(items)))

    shared.experts.reset_usage()
    results = measure(refs, shared, expert, hs, batched=expert_batched)
    expected_rows = ITEMS * 3 + 2 * PASSES * ITEMS
    add('expert substrate', results, mutable=['ExpertSubstrate.usage_by_site (global tallies)',
                                             'ExpertSubstrate.disabled (configuration)'],
        note=f'outputs are exact in every mode; usage tallies counted {shared.experts.usage()["decide"]["rows"]} '
             f'of {expected_rows} rows (R11 defers tallies; appends to the queue are atomic)')

    refiner = shared.evidence
    transforms = [None, lambda z: z * 0.5, lambda z: z + 0.25, lambda z: -z]

    def isolated(tower, item):
        k, h = item
        with torch.no_grad():
            z, trace = refiner.refine(h, tower.core.backbone.embed.weight, archive, archive[:, :24],
                                      transform=transforms[k % len(transforms)])
        return z, trace['path']

    items = list(enumerate(hs))
    add('per-call hop transforms (evidence recurrence)', measure([shared], shared, isolated, items),
        note='each worker passes a different transform; a module-level assignment would leak between threads')

    histories = [torch.randn(512, generator=g) for _ in range(ITEMS)]

    def temp(_, item):
        k, value = item
        channel = TemporalChannel(histories[k])
        out = [channel.observe(value + 0.01 * j) for j in range(10)]
        return [(p.value, p.signal, p.forecast_age) for p in out]

    add('TEMP policy updates', measure([shared], shared, temp, [(k, s) for k, s in enumerate(signals)]),
        note='state is per channel; one shared executor processes all channels in order')

    def forecaster(window):
        return torch.stack([window[-16:] - 0.1, window[-16:], window[-16:] + 0.1], 1)

    def forecast(_, k):
        channel = TemporalChannel(histories[k], forecaster=forecaster)
        out = [channel.observe(0.1 * j) for j in range(10)]
        return [(p.value, p.forecast_age) for p in out]

    add('forecasting interface (stand-in forecaster)', measure([shared], shared, forecast, list(range(ITEMS))),
        note='Chronos weights are unavailable; only the publication interface is measured')

    after = module_attributes(shared)
    changed = sorted(k for k in set(attributes_before) | set(after) if attributes_before.get(k) != after.get(k))
    return {'items': ITEMS, 'threads': THREADS, 'intra_op_threads': torch.get_num_threads(), 'components': matrix,
            'module_attributes_changed_by_execution': changed}


def ooda(result: dict) -> None:
    """The OODA session layer: independent sessions against the swarm, as measured by ``q10_swarm``."""
    receipt = ROOT / 'evidence' / 'R10' / 'q10_swarm.json'
    exact = json.loads(receipt.read_text())['checks_failed'] == 0 if receipt.is_file() else None
    source = {'exact': exact, 'evidence': 'evidence/R10/q10_swarm.json'}
    result['components']['OODA sessions and scheduling'] = {
        'modes': {'independent': source, 'interleaved': source, 'batched': source,
                  'concurrent': {'exact': None, 'reason': 'one executor thread per runtime by design'}},
        'verdict': 'shared_batched' if exact else 'unqualified',
        'mutable_attributes': ['harp.resident (per-context state on the model; each drone has its own carrier)'],
        'note': 'each drone keeps its own session state'}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'COMPONENT_SHARING_MATRIX.json'))
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'qualification'))
    from harness import environment, git_head
    result = build()
    ooda(result)
    result = {'schema': 'elpis-component-sharing/1', 'environment': environment(), 'git': git_head(), **result}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + '\n')
    for name, entry in result['components'].items():
        modes = ' '.join(f"{k}={'exact' if v.get('exact') else v.get('exact')}" for k, v in entry['modes'].items())
        print(f'{name:42s} {entry["verdict"]:32s} {modes}')
    print('module attributes changed:', result['module_attributes_changed_by_execution'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
