#!/usr/bin/env python3
"""R11A: reproduce the predecessor's seal() defect and qualify the corrected successor.

    python -B tools/seal_correction.py          # -> evidence/R11/seal_correction.json

Controls, both independent of the directory under test: single-shot admission of
the same pages, and an explicit lookup that encodes every page on its own,
filters by its 8-byte cue and takes the best-scoring candidates. A read is
correct when it selects one of those candidates with that page's own byte.
``q11_context.py`` asserts the same fixtures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001


def tower():
    from elpis_unified import TowerConfig, UnifiedTower
    t = UnifiedTower(TowerConfig()).eval().requires_grad_(False)
    t.authority.capture()
    return t


def random_pages(n: int, seed: int) -> torch.Tensor:
    return torch.randint(0, 256, (n, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def grouped_pages(groups: int, size: int, shared: int, seed: int) -> torch.Tensor:
    """``groups`` of ``size`` pages whose first ``shared`` bytes are identical within a group, shuffled."""
    g = torch.Generator().manual_seed(seed)
    pages = random_pages(groups * size, seed + 1)
    for k in range(groups):
        head = torch.randint(0, 256, (shared,), dtype=torch.uint8, generator=g)
        pages[k * size:(k + 1) * size, :shared] = head
    return pages[torch.randperm(len(pages), generator=g)]


def pooled_vectors(count: int = 3) -> list:
    g = torch.Generator().manual_seed(SEED + 5)
    return [torch.randn(1, 128, generator=g) for _ in range(count)]


def reads(t, carrier, queries, pooled) -> list:
    """``(page id or None, code bytes or None)`` for each query prefix."""
    out = []
    for prefix in queries:
        try:
            selected, code = carrier.read(t.harp, prefix, pooled, generation=carrier.generation, requested=True,
                                          authority=t.authority)
        except LookupError:
            out.append((None, None))
            continue
        out.append((selected, code.numpy().tobytes()))
    return out


TIE = 1e-6      # identical keys differ by ~1.5e-8 with their row position in the BLAS product


def lookup(t, pages: torch.Tensor, prefix: torch.Tensor, pooled: torch.Tensor):
    """Explicit page lookup: the acceptable page ids (maximal score among cue matches, within ``TIE``) and
    their codes."""
    cue = bytes(prefix[:8].tolist())
    candidates = [i for i in range(len(pages)) if bytes(pages[i, :8].tolist()) == cue]
    if not candidates:
        return set(), {}
    mask = (torch.arange(32) < 24)[None, :]
    keys = torch.cat([F.normalize(t.harp.encode_page(pages[i:i + 1].long(), mask), dim=-1) for i in candidates])
    scores = keys @ t.harp.project_query(pooled)[0]
    best = {candidates[k] for k in range(len(candidates)) if scores[k] >= scores.max() - TIE}
    table = t.harp.code_proj(t.harp.embed(torch.arange(256))).tanh()     # the byte table as the model defines it
    codes = {i: table[int(pages[i, 24])][None].numpy().tobytes() for i in best}
    return best, codes


def judge(t, pages, queries, pooled, got) -> dict:
    correct = wrong = absent = 0
    for prefix, (selected, code) in zip(queries, got):
        best, codes = lookup(t, pages, prefix, pooled)
        if selected is None:
            absent += 1 if best else 0
            correct += 0 if best else 1
        elif selected in best and codes[selected] == code:
            correct += 1
        else:
            wrong += 1
    return {'reads': len(queries), 'correct': correct, 'wrong_page': wrong, 'unexpected_absent': absent}


def directory_checks(carrier, pages) -> dict:
    """Invariants of the sorted directory: cues sorted, a permutation of the ids, each id with its own cue."""
    ids = carrier.order
    total = len(carrier.pages) - len(carrier._pending_pages)
    return {'cues_sorted': bool((carrier.cues[1:] >= carrier.cues[:-1]).all()),
            'ids_are_a_permutation': torch.equal(ids.sort().values, torch.arange(total)),
            'each_id_has_its_cue': torch.equal(carrier.cue(pages[ids]), carrier.cues),
            'pages_in_logical_order': torch.equal(carrier.pages, pages)}


class Case:
    """A corrected carrier fed pages in parts, beside single-shot admission of the same pages."""

    def __init__(self, t, pages: torch.Tensor, base: int):
        from elpis_unified.carrier import CorrectedCarrier
        self.t, self.pages, self.at = t, pages, base
        self.carrier = CorrectedCarrier()
        self.carrier.admit(t.harp, pages[:base], authority=t.authority)

    def append(self, count: int) -> None:
        self.carrier.append(self.t.harp, self.pages[self.at:self.at + count])
        self.at += count

    def queries(self) -> list:
        return [self.pages[i, :24] for i in range(self.at)]

    def single_shot(self):
        from elpis_unified.carrier import CorrectedCarrier
        single = CorrectedCarrier()
        single.admit(self.t.harp, self.pages[:self.at], authority=self.t.authority)
        return single


def check_case(t, case: Case) -> dict:
    """Before and after seal: correct by lookup, identical selections, invariants, single-shot agreement."""
    out = {'pages': case.at, 'pending_before_seal': len(case.carrier._pending_pages)}
    vectors = pooled_vectors()
    before = [reads(t, case.carrier, case.queries(), v) for v in vectors]
    out['before_seal'] = judge(t, case.pages[:case.at], case.queries(), vectors[0], before[0])
    out['sealed_pages'] = case.carrier.seal(t.harp)
    after = [reads(t, case.carrier, case.queries(), v) for v in vectors]
    out['after_seal'] = judge(t, case.pages[:case.at], case.queries(), vectors[0], after[0])
    out['selections_identical_across_seal'] = before == after
    out.update(directory_checks(case.carrier, case.pages[:case.at]))
    single = case.single_shot()
    singles = [reads(t, single, case.queries(), v) for v in vectors]
    out['single_shot'] = judge(t, case.pages[:case.at], case.queries(), vectors[0], singles[0])
    out['single_shot_selection_differences'] = sum(a[0] != b[0] for x, y in zip(after, singles) for a, b in zip(x, y))
    out['single_shot_code_differences'] = sum(a[1] != b[1] for x, y in zip(after, singles) for a, b in zip(x, y))
    return out


def good(result: dict, *, exact_single_shot: bool = True) -> bool:
    ok = lambda j: j['wrong_page'] == 0 and j['unexpected_absent'] == 0 and j['correct'] == j['reads']   # noqa: E731
    checks = [ok(result['before_seal']), ok(result['after_seal']), ok(result['single_shot']),
              result['selections_identical_across_seal'], result['cues_sorted'], result['ids_are_a_permutation'],
              result['each_id_has_its_cue'], result['pages_in_logical_order']]
    if exact_single_shot:
        checks.append(result['single_shot_selection_differences'] == 0)
    return all(checks)


# ----------------------------------------------------------------- fixtures
def reproduction(t) -> dict:
    """The original 48-page case on the predecessor, and its two causes separately."""
    from ooda_dev.carrier import ResidentCarrier
    pages = random_pages(48, SEED)
    pooled = pooled_vectors(1)[0]
    queries = [pages[i, :24] for i in range(48)]

    def state():
        c = ResidentCarrier()
        c.admit(t.harp, pages[:40], authority=t.authority)
        c.append(t.harp, pages[40:])
        return c
    out = {'before_seal': judge(t, pages, queries, pooled, reads(t, state(), queries, pooled))}
    c = state()
    c.seal(t.harp)
    out['predecessor_after_seal'] = judge(t, pages, queries, pooled, reads(t, c, queries, pooled))
    out['predecessor_cues_sorted'] = bool((c.cues[1:] >= c.cues[:-1]).all())
    for name, sorted_values, mapped_ids in (('only_values_sorted', True, False), ('only_ids_mapped', False, True)):
        c = state()
        base, pending = c.order.clone(), torch.tensor(c._pending_pages)
        cues = torch.cat((c.cues, torch.tensor(c._pending_cues, dtype=torch.int64)))
        values, permutation = cues.sort()
        c.cues = values if sorted_values else cues
        c.order = torch.cat((base, pending))[permutation] if mapped_ids else permutation
        c._pending_cues, c._pending_pages = [], []
        out[name] = judge(t, pages, queries, pooled, reads(t, c, queries, pooled))
    case = Case(t, pages, 40)
    case.append(8)
    out['corrected'] = check_case(t, case)
    return out


def incremental_cases(t) -> dict:
    out = {}
    pages = random_pages(96, SEED + 1)
    case = Case(t, pages, 64)
    out['initial_admission_only'] = check_case(t, case)
    out['empty_pending_seal_returns_zero'] = case.carrier.seal(t.harp) == 0 and case.carrier.seals == 0
    case = Case(t, pages, 40)
    case.append(1)
    out['single_pending_page'] = check_case(t, case)
    case = Case(t, pages, 40)
    for part in (1, 5, 17, 2):
        case.append(part)
    out['incremental_appends'] = check_case(t, case)
    case = Case(t, random_pages(160, SEED + 2), 32)
    cycles = []
    for part in (1, 3, 1, 8, 2, 16, 4, 1, 30, 2):
        case.append(part)
        result = check_case(t, case)
        cycles.append(good(result))
    out['multiple_seals'] = {'cycles': len(cycles), 'all_good': all(cycles), 'seals': case.carrier.seals}
    return out


def tie_cases(t) -> dict:
    """Duplicate cues (8 shared bytes: scores differ) and equal scores (24 shared bytes: keys identical)."""
    out = {}
    for name, shared, groups, size in (('duplicate_cues', 8, 6, 30), ('equal_scores', 24, 6, 30),
                                       ('equal_scores_small_groups', 24, 16, 4)):
        pages = grouped_pages(groups, size, shared, SEED + shared + size)
        case = Case(t, pages, len(pages) - 37 if len(pages) > 64 else len(pages) // 2)
        case.append(11)
        case.append(len(pages) - case.at)
        out[name] = check_case(t, case)
    return out


def eviction_cases(t) -> dict:
    """Seal after eviction, eviction with pending pages through the session, and appends after eviction."""
    from elpis_unified.session import TowerSession
    out = {}
    pages = random_pages(200, SEED + 3)
    session = TowerSession(t)
    session.admit_initial(pages[:64], pages[:2].reshape(-1)[:64])
    session.ingest_resident(bytes(pages[64:96].reshape(-1).tolist()))
    session.evict_oldest(20)                                  # seals the pending pages first
    session.ingest_resident(bytes(pages[96:130].reshape(-1).tolist()))
    carrier = session.model.resident
    pooled = pooled_vectors(1)[0]
    retained = pages[20:130]
    queries = [retained[i, :24] for i in range(len(retained))]
    before = reads(t, carrier, queries, pooled)
    carrier.seal(t.harp)
    after = reads(t, carrier, queries, pooled)
    out['after_eviction'] = {'evicted': 20, 'judge': judge(t, retained, queries, pooled, after),
                             'identical_across_seal': before == after, 'address_epoch': carrier.address_epoch,
                             **directory_checks(carrier, retained)}
    session.retire()
    return out


def automatic_seal(t, *, predecessor: bool) -> dict:
    """``ingest_resident`` past the 4096-page pending limit, then read every page."""
    from elpis_unified.carrier import CorrectedCarrier
    from elpis_unified.session import TowerSession
    from ooda_dev.carrier import PENDING_SEAL_LIMIT, ResidentCarrier
    t.harp.resident = ResidentCarrier() if predecessor else CorrectedCarrier()
    pages = random_pages(64 + PENDING_SEAL_LIMIT + 104, SEED + 4)
    session = TowerSession(t)
    session.admit_initial(pages[:64], pages[:2].reshape(-1)[:64])
    session.ingest_resident(bytes(pages[64:].reshape(-1).tolist()))
    carrier = session.model.resident
    pooled = pooled_vectors(1)[0]
    queries = [pages[i, :24] for i in range(len(pages))]
    result = {'pending_limit': PENDING_SEAL_LIMIT, 'pages': len(pages), 'automatic_seals': carrier.seals,
              'judge': judge(t, pages, queries, pooled, reads(t, carrier, queries, pooled))}
    session.retire()
    t.harp.resident = CorrectedCarrier()
    return result


def shared_and_divergent(t, context: str = 'segmented') -> dict:
    """Swarm drones sharing immutable context: one appends and seals; the others are untouched."""
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    runtime = SwarmRuntime(t, RuntimeConfig(context=context))

    def storage(c):
        if context == 'segmented':
            return [*c.blocks, *(d for d, _, _ in c.directories)]
        return [c.pages.data_ptr(), c.cues.data_ptr()]
    pages = random_pages(96, SEED + 6)
    ids = runtime.create_many([dict(pages=pages[:64], prefix=pages[:2].reshape(-1)[:64])] * 3)
    pooled = pooled_vectors(1)[0]
    carriers = [runtime.drones[i].session.model.resident for i in ids]
    queries = [pages[i, :24] for i in range(64)]
    before = [reads(t, c, queries, pooled) for c in carriers]
    shared = storage(carriers[1])
    runtime.run([runtime.observe(ids[0], bytes(pages[64:80].reshape(-1).tolist()))])
    runtime.run([runtime.observe(ids[1], bytes(pages[80:96].reshape(-1).tolist()))])
    runtime.drones[ids[0]].session.seal()
    out = {'untouched_drone_unchanged': reads(t, carriers[2], queries, pooled) == before[2]
           and storage(carriers[2]) == shared}
    for k, extra in ((0, pages[64:80]), (1, pages[80:96])):
        own = torch.cat((pages[:64], extra))
        q = [own[i, :24] for i in range(len(own))]
        got = reads(t, carriers[k], q, pooled)
        out[f'drone{k}'] = judge(t, own, q, pooled, got)
    runtime.drones[ids[1]].session.seal()
    own = torch.cat((pages[:64], pages[80:96]))
    q = [own[i, :24] for i in range(len(own))]
    out['drone1_after_seal'] = judge(t, own, q, pooled, reads(t, carriers[1], q, pooled))
    runtime.close()
    return out


def persistence(t) -> dict:
    """Snapshot and restore: identical reads, directory and counters; other weights refused."""
    from elpis_unified.carrier import CorrectedCarrier
    pages = grouped_pages(6, 20, 24, SEED + 7)
    case = Case(t, pages, 70)
    case.append(30)
    case.carrier.seal(t.harp)
    case.append(20)
    case.carrier.feed(t.harp, b'incomplete')                  # a buffered partial page
    pooled = pooled_vectors(1)[0]
    state = case.carrier.snapshot(t.harp)
    restored = CorrectedCarrier()
    restored.restore(t.harp, state, authority=t.authority)
    queries = case.queries()
    out = {'reads_identical': reads(t, restored, queries, pooled) == reads(t, case.carrier, queries, pooled),
           'state_identical': all(torch.equal(getattr(restored, f), getattr(case.carrier, f))
                                  for f in ('pages', 'keys', 'cues', 'order', 'codes'))
           and restored._pending_pages == case.carrier._pending_pages and bytes(restored._tail) == b'incomplete',
           'counters_identical': all(getattr(restored, f) == getattr(case.carrier, f) for f in CorrectedCarrier.COUNTERS)}
    other = tower()
    with torch.no_grad():
        next(other.harp.parameters()).add_(1e-3)
    other.authority.capture()
    try:
        CorrectedCarrier().restore(other.harp, state)
        out['other_weights_refused'] = False
    except Exception as exc:
        out['other_weights_refused'] = 'different weights' in str(exc)
    return out


def run_fixtures() -> dict:
    t = tower()
    with torch.no_grad():
        return {'reproduction': reproduction(t), 'incremental': incremental_cases(t), 'ties': tie_cases(t),
                'eviction': eviction_cases(t), 'automatic_seal_corrected': automatic_seal(t, predecessor=False),
                'automatic_seal_predecessor': automatic_seal(t, predecessor=True),
                'shared_and_divergent': shared_and_divergent(t),
                'shared_and_divergent_contiguous': shared_and_divergent(t, 'contiguous'),
                'persistence': persistence(t)}


AUTHORIZED_DIVERGENCES = [
    'reads after seal(): the predecessor selects wrong pages or raises LookupError; the successor selects what it '
    'selected before the seal (defect correction)',
]


def main() -> int:
    sys.path.insert(0, str(ROOT / 'qualification'))
    from harness import environment, git_head
    results = run_fixtures()
    report = {'schema': 'elpis-seal-correction/1', 'environment': environment(), 'git': git_head(),
              'mechanism': {'values': 'seal() stores concat(sorted base cues, unsorted pending cues) as the directory '
                                      'values: not sorted, so searchsorted misses',
                            'mapping': 'it stores the argsort of that concatenation as page ids: positions in the '
                                       'sorted base are ranks, not page ids',
                            'triggers': 'explicit seal(); ingest_resident past 4096 pending pages; evict_oldest (which '
                                        'then rebuilds the directory from the pages and hides it)'},
              'correction': 'stable sort of the existing directory followed by the pending entries, ids carried with '
                            'their cues; admission, reads, appends and eviction unchanged',
              'authorized_divergences': AUTHORIZED_DIVERGENCES, 'results': results}
    out = ROOT / 'evidence' / 'R11' / 'seal_correction.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(results, indent=None)[:3000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
