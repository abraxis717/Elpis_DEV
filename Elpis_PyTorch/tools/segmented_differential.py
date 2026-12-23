#!/usr/bin/env python3
"""R11B/C: randomized differential test of segmented storage against the corrected contiguous storage.

    python -B tools/segmented_differential.py --seeds 10 --trials 16   # -> evidence/R11/segmented_differential.json

Each trial drives one or more contexts through random operations (appends of 1
byte to 16 KiB, sometimes the same bytes to every context; seals; evictions of
any size including everything; forks; lazy evidence; retirement) with random,
duplicate-heavy or text-like content, block and directory geometries and thread
counts. Each context is mirrored by a contiguous carrier and evidence that see
the same operations; forks replay the history. After every operation reads,
directories, keys, bank scores and whole ``AddressProvider`` calls must be equal
bit for bit. ``q11_context.py`` runs a short campaign.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def tower():
    from elpis_unified import TowerConfig, UnifiedTower
    t = UnifiedTower(TowerConfig.full()).eval().requires_grad_(False)
    t.authority.capture()
    return t


class Pair:
    """A segmented context and its contiguous mirror."""

    def __init__(self, t, pool, pages: torch.Tensor):
        from elpis_unified.carrier import CorrectedCarrier
        self.t, self.pool = t, pool
        self.ref, self.seg = CorrectedCarrier(), pool.carrier()
        self.ref.admit(t.harp, pages)
        self.seg.admit(t.harp, pages)
        self.eref = self.eseg = None
        self.ops = [('admit', pages)]

    def _evidence(self):
        from elpis_unified.evidence import ResidentEvidence
        t = self.t
        return ResidentEvidence(t.evidence, t.core.backbone.embed.weight, self.ref.pages)

    def materialize(self) -> None:
        if self.eref is None:
            t = self.t
            with torch.no_grad():
                self.eref = self._evidence()
                self.eseg = self.pool.evidence(t.evidence, t.core.backbone.embed.weight, self.seg.evidence_source())
            self.ops.append(('materialize',))

    def apply(self, op) -> None:
        harp, kind = self.t.harp, op[0]
        if kind == 'append':
            self.materialize()
            assert self.ref.feed(harp, op[1]) == self.seg.feed(harp, op[1]), 'feed'
            with torch.no_grad():
                assert self.eref.extend(self.ref.pages) == self.eseg.extend(self.seg.pages), 'extend'
        elif kind == 'seal':
            assert bool(self.ref.seal(harp)) == bool(self.seg.seal(harp)), 'seal'
        elif kind == 'evict':
            self.materialize()
            self.ref.seal(harp)
            self.seg.seal(harp)
            count = min(op[1], len(self.ref.pages))
            assert self.ref.evict_oldest(count) == self.seg.evict_oldest(count), 'evict'
            if count:
                self.eref.evict(self.ref.pages, count)
                self.eseg.evict(self.seg.pages, count)
        self.ops.append(op)

    def fork(self) -> 'Pair':
        """A forked segmented context; its mirror replays this context's history."""
        from elpis_unified.carrier import CorrectedCarrier
        child = Pair.__new__(Pair)
        child.t, child.pool = self.t, self.pool
        child.ref, child.seg = CorrectedCarrier(), self.seg.fork()
        child.ref.admit(self.t.harp, self.ops[0][1])
        child.eref = child.eseg = None
        child.ops = [self.ops[0]]
        for op in self.ops[1:]:
            if op[0] == 'materialize':
                with torch.no_grad():
                    child.eref = child._evidence()
            elif op[0] == 'append':
                child.ref.feed(self.t.harp, op[1])
                with torch.no_grad():
                    child.eref.extend(child.ref.pages)
            elif op[0] == 'seal':
                child.ref.seal(self.t.harp)
            elif op[0] == 'evict':
                child.ref.seal(self.t.harp)
                count = min(op[1], len(child.ref.pages))
                child.ref.evict_oldest(count)
                if count:
                    child.eref.evict(child.ref.pages, count)
            child.ops.append(op)
        if self.eseg is not None:
            child.eseg = self.eseg.fork(child.seg)
        return child

    def retire(self) -> None:
        self.seg.retire()
        if self.eseg is not None:
            self.eseg.close()

    def check(self, rng: random.Random, g: torch.Generator) -> None:
        harp = self.t.harp
        a, b = self.ref, self.seg
        assert len(a.pages) == len(b.pages), 'length'
        assert torch.equal(a.pages, b.pages[:]), 'pages'
        whole = b.materialize()
        for name in ('keys', 'cues', 'order'):
            assert torch.equal(getattr(a, name), whole[name]), name
        assert list(a._pending_pages) == list(b._pending_pages) and a._pending_cues == b._pending_cues, 'pending'
        n = len(a.pages)
        for _ in range(6):
            if n and rng.random() < 0.9:
                prefix = a.pages[rng.randrange(n), :24].clone()
            else:
                prefix = torch.randint(0, 256, (24,), dtype=torch.uint8, generator=g)
            pooled = torch.randn(1, 128, generator=g)
            got = []
            for c in (a, b):
                try:
                    got.append(c.read(harp, prefix, pooled, generation=c.generation, requested=True))
                except LookupError:
                    got.append(None)
            assert (got[0] is None) == (got[1] is None), 'absent'
            if got[0] is not None:
                assert got[0][0] == got[1][0] and torch.equal(got[0][1], got[1][1]), 'read'
        if self.eref is None:
            return
        ea, eb = self.eref, self.eseg
        assert ea.provider.end == eb.provider.end and len(ea.provider.bank) == len(eb.provider.bank), 'extent'
        for _ in range(3):
            v = F.normalize(torch.randn(64, generator=g), dim=-1)
            assert torch.equal(ea.provider.bank @ v, eb.provider.bank @ v), 'scores'
            if not n:
                continue
            at = rng.randrange(max(1, n * 32 - 40))
            seed = a.pages.reshape(-1)[at:at + 40].long()
            z = torch.randn(1, 1, 128, generator=g)
            address = torch.randn(1, 1, 16, generator=g)
            visited = tuple(sorted({rng.randrange(n) * 32 for _ in range(rng.randrange(3))}))
            first = None if rng.random() < 0.5 else seed
            with torch.no_grad():
                ea.query = eb.query = seed[None]
                x = ea.provider(first, visited, z, address)
                y = eb.provider(first, visited, z, address)
            for length in (3, 40, 256):              # the lexical ranking on its own, short and long queries
                at = rng.randrange(max(1, n * 32 - length))
                query = a.pages.reshape(-1)[at:at + length].long()[None]
                if query.shape[1] >= 3:
                    assert torch.equal(ea._lexical(query, visited), eb._lexical(query, visited)), 'lexical'
            assert torch.equal(x.starts, y.starts), 'starts'
            assert torch.equal(x.tokens, y.tokens) and torch.equal(x.valid, y.valid), 'tokens'
            assert torch.equal(ea.provider.prior, eb.provider.prior), 'prior'


def content(rng: random.Random, n: int, kind: str, g: torch.Generator) -> torch.Tensor:
    if kind == 'random':
        return torch.randint(0, 256, (n, 32), dtype=torch.uint8, generator=g)
    if kind == 'duplicates':                # few distinct prefixes and many identical pages
        base = torch.randint(97, 101, (max(2, n // 40), 32), dtype=torch.uint8, generator=g)
        pages = base[torch.randint(0, len(base), (n,), generator=g)].clone()
        tail = torch.rand(n, generator=g) < 0.5
        pages[tail, 28:] = torch.randint(97, 101, (int(tail.sum()), 4), dtype=torch.uint8, generator=g)
        return pages
    return torch.randint(97, 123, (n, 32), dtype=torch.uint8, generator=g)


def external(rng: random.Random, g: torch.Generator, kind: str) -> bytes:
    size = rng.choice((1, 17, 31, 32, 64, 64, 96, 200, 1024, 4096, 16384))
    return bytes(content(rng, size // 32 + 1, kind, g).reshape(-1)[:size].tolist())


def trial(t, seed: int) -> dict:
    """One random history; raises AssertionError naming the first difference."""
    from elpis_unified.swarm.segmented import SegmentPool
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    threads = rng.choice((1, 4, 4, 3))
    torch.set_num_threads(threads)
    pool = SegmentPool(t, block_pages=rng.choice((64, 512, 512)), group_blocks=rng.choice((1, 3, 8)))
    kind = rng.choice(('random', 'duplicates', 'duplicates', 'text'))
    n0 = rng.choice((1, 2, 40, 511, 512, 513, 1300, 2200))
    pages = content(rng, n0, kind, g)
    pairs = [Pair(t, pool, pages)]
    if rng.random() < 0.3:
        pairs.append(Pair(t, pool, pages))                 # an identical admission: shared blocks
    events = {'append': 0, 'broadcast': 0, 'seal': 0, 'evict': 0, 'evict_all': 0, 'fork': 0, 'retire': 0}
    checks = 0
    for _ in range(rng.choice((15, 30, 60))):
        pair = rng.choice(pairs)
        roll = rng.random()
        if roll < 0.45:
            chunk = external(rng, g, kind)
            targets = [pair] if rng.random() < 0.7 else pairs
            for target in targets:
                target.apply(('append', chunk))
            events['append' if len(targets) == 1 else 'broadcast'] += 1
        elif roll < 0.55:
            pair.apply(('seal',))
            events['seal'] += 1
        elif roll < 0.68:
            n = len(pair.ref.pages)
            amount = rng.choice((0, 1, 2, rng.randrange(0, n + 1), n // 2, min(n, 700), n))
            pair.apply(('evict', amount))
            events['evict_all' if amount == n and n else 'evict'] += 1
        elif roll < 0.76 and len(pairs) < 4:
            pairs.append(pair.fork())
            events['fork'] += 1
        elif roll < 0.8:
            pair.materialize()
        for target in rng.sample(pairs, min(2, len(pairs))):
            target.check(rng, g)
            checks += 1
        if rng.random() < 0.05 and len(pairs) > 1:
            pairs.pop(rng.randrange(len(pairs))).retire()
            events['retire'] += 1
    for target in pairs:
        target.check(rng, g)
        checks += 1
    materializations = pool.product.materializations
    for target in pairs:
        target.retire()
    return {'seed': seed, 'kind': kind, 'pages': n0, 'threads': threads, 'checks': checks, 'events': events,
            'materializations': materializations}


def campaign(seeds: int, trials: int, *, t=None) -> dict:
    t = t or tower()
    threads = torch.get_num_threads()
    rows, failures = [], []
    start = time.time()
    try:
        for s in range(1, seeds + 1):
            for k in range(trials):
                try:
                    rows.append(trial(t, 1000 * s + k))
                except AssertionError as exc:
                    failures.append({'seed': 1000 * s + k, 'difference': str(exc)})
    finally:
        torch.set_num_threads(threads)
    totals: dict = {}
    for row in rows:
        for name, value in row['events'].items():
            totals[name] = totals.get(name, 0) + value
    return {'trials': len(rows) + len(failures), 'passed': len(rows), 'failures': failures,
            'checks': sum(r['checks'] for r in rows), 'events': totals,
            'materializations': sum(r['materializations'] for r in rows), 'seconds': round(time.time() - start, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--trials', type=int, default=16)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'segmented_differential.json'))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src',
                                            'qualification')]
    from harness import environment, git_head
    report = {'schema': 'elpis-segmented-differential/1', 'environment': environment(), 'git': git_head(),
              'seeds': args.seeds, 'trials_per_seed': args.trials, **campaign(args.seeds, args.trials)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('trials', 'passed', 'checks', 'failures', 'materializations',
                                               'seconds')}))
    return 0 if not report['failures'] else 1


if __name__ == '__main__':
    sys.exit(main())
