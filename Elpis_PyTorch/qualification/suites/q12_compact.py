#!/usr/bin/env python3
"""R12J: compact postings are the same index exactly, and what they save.

Writes ``compact_evidence.json``: the R11 derived-byte inventory per appended raw
byte, the compact layout's measured bytes, and why the address bank cannot be
reduced exactly without recomputing it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()
APPENDS = (64, 1024, 4096, 16384)


def pages_of(torch, count: int, seed: int, low: int = 32, high: int = 127):
    return torch.randint(low, high, (count, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def own_bytes(seed: int, size: int, alphabet: int = 128) -> bytes:
    import random
    rng = random.Random(seed)
    return bytes(rng.randrange(128, 128 + alphabet) for _ in range(size))


def round_trip(suite, torch):
    import numpy as np

    from elpis_unified.swarm.segmented_evidence import Posts, postings
    rng = np.random.default_rng(7)
    for label, count, alphabet, first in (('small span', 100, 95, 0), ('large span', 3000, 95, 5),
                                          ('very large span', 70000, 3, 10), ('repetitive', 600, 2, 3)):
        pages = rng.integers(32, 32 + alphabet, (count, 32)).astype(np.uint8)
        wide = postings(pages, np.array([1, 2], np.uint32), first)
        compact = Posts(wide)
        layout = 'packed' if compact.packed is not None else f'keys+{compact.offsets.dtype}'
        suite.check(np.array_equal(compact.wide(), wide) and len(compact) == len(wide),
                    f'{label}: compact postings reconstruct the wide array exactly ({layout}, '
                    f'{compact.nbytes / len(wide):.2f} bytes a posting)')


def runtimes(torch, tower, contexts, layout):
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    rt = SwarmRuntime(tower, RuntimeConfig(postings=layout))
    ids = rt.create_many([dict(pages=c, prefix=c.reshape(-1)[:64]) for c in contexts])
    for d in ids:
        rt.drones[d].session.materialize_evidence()
    return rt, ids


def differential(suite, torch):
    from elpis_unified import EvidenceRefinerConfig, TowerConfig, UnifiedTower
    tower = UnifiedTower(TowerConfig(evidence=EvidenceRefinerConfig())).eval().requires_grad_(False)
    tower.authority.capture()
    repetitive = pages_of(torch, 640, 3, 65, 69)
    contexts = [pages_of(torch, 1024, 1), repetitive, pages_of(torch, 5000, 2)]
    wide, wi = runtimes(torch, tower, contexts, 'wide')
    compact, ci = runtimes(torch, tower, contexts, 'compact')
    mismatches, compared = [], 0

    def probe(step):
        nonlocal compared
        for k, (a, b) in enumerate(zip(wi, ci)):
            sa, sb = wide.drones[a].session, compact.drones[b].session
            for seed in range(4):
                query = torch.tensor([list(own_bytes(97 * step + seed, 48, 4) + bytes(sa.recent[-16:]))],
                                     dtype=torch.long)
                ra = sa.resident_evidence.index.select(query, query.new_empty(0))
                rb = sb.resident_evidence.index.select(query, query.new_empty(0))
                compared += 1
                if not (torch.equal(ra[0], rb[0]) and ra[1] == rb[1]):
                    mismatches.append((step, k, seed, 'select'))
            for policy in ('direct', 'recurrent'):
                x, y = wide.act(a, policy), compact.act(b, policy)
                wide.run([x]), compact.run([y])
                compared += 1
                paths = (getattr(sa, 'last_evidence_path', None), getattr(sb, 'last_evidence_path', None))
                if not torch.equal(x.result()[1], y.result()[1]) or paths[0] != paths[1]:
                    mismatches.append((step, k, policy))

    probe(0)
    for step, size in enumerate((64, 32, 1024, 300, 16384, 64), 1):
        for k, (a, b) in enumerate(zip(wi, ci)):
            data = own_bytes(1000 * step + k, size, 4 if k == 1 else 128)
            x, y = wide.observe(a, data), compact.observe(b, data)
            wide.run([x]), compact.run([y])
        probe(step)
    for k, (a, b) in enumerate(zip(wi, ci)):
        wide.drones[a].session.evict_oldest(300), compact.drones[b].session.evict_oldest(300)
    probe(7)
    fa, fb = wide.fork(wi[0]), compact.fork(ci[0])
    x, y = wide.observe(fa, own_bytes(5, 128)), compact.observe(fb, own_bytes(5, 128))
    wide.run([x]), compact.run([y])
    wi[0], ci[0] = fa, fb
    probe(8)
    suite.check(not mismatches, 'compact and wide postings give the same candidates, visits, paths and logits '
                                'across appends, eviction and forks', compared=compared, mismatches=mismatches[:5])
    wide.close(), compact.close()


def memory(suite, torch) -> dict:
    import gc

    from divergent_scaling import ownership
    from elpis_unified import EvidenceRefinerConfig, TowerConfig, UnifiedTower
    tower = UnifiedTower(TowerConfig(evidence=EvidenceRefinerConfig())).eval().requires_grad_(False)
    tower.authority.capture()
    base = pages_of(torch, 1024, 11)
    rows = []
    for size in APPENDS:
        row = {'appended_bytes': size}
        for layout in ('wide', 'compact'):
            rt, ids = runtimes(torch, tower, [base, base], layout)
            for d in ids:
                rt.run([rt.act(d)])
            gc.collect()
            before = ownership(rt, ids)
            for k, d in enumerate(ids):
                request = rt.observe(d, own_bytes(31 * size + k, size))
                rt.run([request])
            gc.collect()
            after = ownership(rt, ids)
            increment = after['private_mean'] - before['private_mean']
            row[layout] = {'private_increment': increment, 'per_appended_byte': round(increment / size, 2),
                           'by_kind_private': {k: v['private'] for k, v in after['by_kind'].items()},
                           'shared_lexical_bytes': after['by_kind'].get('lexical_index', {}).get('shared', 0)}
            rt.close()
        rows.append(row)
    return rows


def main() -> int:
    import torch
    torch.set_num_threads(4)
    suite = Suite('q12_compact', 'R12', seed=40001)
    round_trip(suite, torch)
    differential(suite, torch)
    rows = memory(suite, torch)
    for row in rows:
        suite.check(row['compact']['per_appended_byte'] < row['wide']['per_appended_byte'],
                    f"{row['appended_bytes']} appended bytes: compact postings use fewer private bytes "
                    f"({row['wide']['per_appended_byte']} -> {row['compact']['per_appended_byte']} per byte)")
    suite.metric('divergent_append', rows)
    best = min(r['compact']['per_appended_byte'] for r in rows)
    out = suite.evidence_dir / 'R12'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'compact_evidence.json').write_text(json.dumps({
        'schema': 'elpis-compact-evidence/1', 'context': '1024 resident pages, two drones over one admission',
        'inventory_per_appended_byte': {
            'raw_page_bytes': 1.0, 'page_keys': 4.0, 'cues': 0.25, 'trigram_postings_wide': 8.0,
            'address_bank': 32.0, 'total_wide': 45.25,
            'irreducible': 'raw bytes; the address bank (four 64-wide float32 anchors per 32-byte page) is computed '
                           'by the learned page encoder and its last bits depend on the encoding batch, so any '
                           'recomputed or narrowed copy differs from the reference',
            'reconstructible_but_costly': 'page keys and bank rows would have to be re-encoded at every read or '
                                          'recurrence (recurring compute over the whole context)'},
        'divergent_append': rows, 'target_2x_reachable_exactly': False,
        'why': 'the bank alone is 32 of 45.25 bytes per byte, so even removing everything else leaves 1.41x',
        'r11_reference_per_byte': 45.25, 'compact_per_byte_best': best}, indent=1) + '\n')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
