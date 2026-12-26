"""R11A-C: sealing integrity of the successor carrier and segmented persistent context.

The reference for the segmented storage is the corrected contiguous carrier,
evidence and runtime; equality is bit equality everywhere."""
from __future__ import annotations

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

SEED = 40001


def sealing(suite):
    import seal_correction as S

    from elpis_unified.carrier import CorrectedCarrier
    from elpis_unified.swarm.context import SharedCarrier
    t = S.tower()
    suite.check(type(t.harp.resident) is CorrectedCarrier and issubclass(SharedCarrier, CorrectedCarrier),
                'the unified tower and the swarm carry the successor carrier')
    r = S.run_fixtures()
    rep = r['reproduction']
    broken = rep['predecessor_after_seal']
    suite.check(broken['wrong_page'] == 37 and broken['unexpected_absent'] == 11 and not rep['predecessor_cues_sorted'],
                'the predecessor defect reproduces: 37 wrong and 11 absent of 48 after seal()', result=broken)
    suite.check(rep['only_values_sorted']['wrong_page'] > 0 and rep['only_ids_mapped']['unexpected_absent'] > 0,
                'either correction alone leaves reads broken (two independent causes)')
    suite.check(S.good(rep['corrected']), 'successor: 48/48 before and after seal, lookup and single-shot agree',
                result=rep['corrected'])
    inc = r['incremental']
    for name in ('initial_admission_only', 'single_pending_page', 'incremental_appends'):
        suite.check(S.good(inc[name]), f'{name}: correct before and after seal, invariants hold', result=inc[name])
    suite.check(inc['empty_pending_seal_returns_zero'], 'sealing nothing changes nothing')
    suite.check(inc['multiple_seals']['all_good'] and inc['multiple_seals']['seals'] == 10,
                'ten append/seal cycles stay correct', result=inc['multiple_seals'])
    suite.check(S.good(r['ties']['duplicate_cues']), 'duplicate cues: best-scoring page, single-shot identical',
                result=r['ties']['duplicate_cues'])
    for name in ('equal_scores', 'equal_scores_small_groups'):
        result = r['ties'][name]
        suite.check(S.good(result, exact_single_shot=False),
                    f'{name}: a maximal page before and after seal, identical selections across it', result=result)
        suite.metric(f'{name}/single_shot_selection_differences', result['single_shot_selection_differences'])
    suite.note('among exact duplicates the choice follows candidate order and BLAS rounding, as in the predecessor; '
               'single-shot admission may therefore pick another duplicate than incremental admission')
    ev = r['eviction']['after_eviction']
    suite.check(ev['judge']['correct'] == ev['judge']['reads'] and ev['identical_across_seal'] and ev['cues_sorted']
                and ev['each_id_has_its_cue'] and ev['pages_in_logical_order'] and ev['address_epoch'] == 1,
                'seal after eviction (with pending appends): correct and invariant', result=ev)
    auto = r['automatic_seal_corrected']
    suite.check(auto['automatic_seals'] == 1 and auto['judge']['correct'] == auto['pages'],
                f"automatic seal past {auto['pending_limit']} pending pages: all {auto['pages']} reads correct",
                result=auto)
    old = r['automatic_seal_predecessor']
    suite.check(old['automatic_seals'] == 1 and old['judge']['correct'] < old['pages'],
                'the predecessor breaks on the automatic seal too', result=old)
    for name, label in (('shared_and_divergent', 'segmented'), ('shared_and_divergent_contiguous', 'contiguous')):
        shared = r[name]
        suite.check(shared['untouched_drone_unchanged'] and all(shared[k]['correct'] == shared[k]['reads']
                    for k in ('drone0', 'drone1', 'drone1_after_seal')),
                    f'shared context ({label}): one drone appending and sealing leaves the others unchanged',
                    result=shared)
    suite.check(all(r['persistence'].values()), 'snapshot and restore are exact and refuse other weights',
                result=r['persistence'])


def differential(suite):
    import segmented_differential as D
    result = D.campaign(3, 8)
    suite.check(not result['failures'] and result['materializations'] == 0,
                'randomized operations: segmented storage equals the contiguous storage bit for bit, without a '
                'contiguous bank', result=result)
    suite.check(all(result['events'].get(e, 0) > 0 for e in ('append', 'broadcast', 'evict', 'evict_all', 'fork')),
                'the campaign exercised appends, shared appends, evictions, total evictions and forks',
                events=result['events'])


def fork_parity(suite):
    """A drone forked mid-run: parent and children each equal a reference that lived their whole history."""
    import q10_swarm as q
    config = q.configs()['full']
    base = q.context(100, 700)
    spec = (base, base.reshape(-1)[:64], None)
    common = q.make_script(0, 14, temporal=False, observe_every=5, evict=False)
    branches = [q.make_script(k + 1, 16, temporal=False, observe_every=4) for k in range(3)]
    references = []
    for branch in branches:
        reference = q.Reference(config, spec[0], spec[1])
        reference.run(common + branch)
        references.append(reference)
    swarm = q.SwarmDrones(q.frozen(config), [spec])
    swarm.run([common])
    for _ in range(2):
        swarm.ids.append(swarm.runtime.fork(swarm.ids[0]))
        swarm.logs.append(list(swarm.logs[0]))
        swarm.pages.append(base)
        swarm.channels.append(None)
    shared = [swarm.session(k).model.resident.blocks[0] for k in range(3)]
    swarm.run(branches)
    problems = []
    for k, reference in enumerate(references):
        problem = q.compare_logs(reference.log, swarm.logs[k]) or q.same_state(reference.session, swarm.session(k))
        if problem:
            problems.append(f'branch {k}: {problem}')
    suite.check(all(b is shared[0] for b in shared), 'forked drones start on the same blocks')
    suite.check(not problems, 'three branches forked from one drone each equal their own reference bit for bit',
                problems=problems)


def private_increase(context: str, pages: int, appended: int = 64, drones: int = 4) -> tuple:
    """Mean private tensor bytes a drone gains by appending its own bytes (with address banks built)."""
    import q10_swarm as q

    from elpis_unified.swarm.ownership import analyse
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    runtime = SwarmRuntime(q.frozen(q.configs()['evidence']), RuntimeConfig(context=context))
    base = q.context(7, pages)
    ids = runtime.create_many([dict(pages=base, prefix=base.reshape(-1)[:64])] * drones)
    for d in ids:
        runtime.drones[d].session.materialize_evidence()

    def private():
        report = analyse([runtime.tower], {d: [runtime.drones[d].session, runtime.drones[d].session.model.resident]
                                           for d in ids})
        return sum(report['private_bytes_per_drone'].values()) / len(ids)
    before = private()
    for k, d in enumerate(ids):
        runtime.run([runtime.observe(d, bytes((k * 11 + j) % 90 + 33 for j in range(appended)))])
    increase = private() - before
    for d in ids:
        runtime.retire(d)
    return increase, runtime.pool.note()


def divergence(suite):
    increases = {pages: private_increase('segmented', pages)[0] for pages in (128, 1024, 4096)}
    contiguous = private_increase('contiguous', 1024)[0]
    suite.metric('private_bytes_added_by_64B_append', {'segmented': increases, 'contiguous_1024_pages': contiguous})
    suite.check(increases[4096] <= increases[128] + 4096,
                'the private cost of a 64-byte append does not grow with the admitted prefix', increases=increases)
    suite.check(increases[1024] <= 0.05 * contiguous,
                'at 1024 pages the private cost of a 64-byte append is at least 95% below the contiguous storage',
                segmented=increases[1024], contiguous=contiguous)


def sharing_and_reclamation(suite):
    import q10_swarm as q

    from elpis_unified.swarm.runtime import SwarmRuntime
    runtime = SwarmRuntime(q.frozen(q.configs()['evidence']))
    base = q.context(9, 1600)
    other = torch.cat((base[:1024], q.context(10, 576)))       # the same first two blocks, then different
    ids = runtime.create_many([dict(pages=c, prefix=c.reshape(-1)[:40]) for c in (base, base, other)])
    sessions = [runtime.drones[i].session for i in ids]
    for s in sessions:
        s.materialize_evidence()
    a, b, c = (s.model.resident for s in sessions)
    ea, eb, ec = (s.resident_evidence for s in sessions)
    suite.check(a.blocks == b.blocks and ea.segments == eb.segments and a.directories == b.directories,
                'identical admissions share every block, directory and evidence segment')
    suite.check(c.blocks[:2] == a.blocks[:2] and c.blocks[2] is not a.blocks[2]
                and ec.segments[:2] == ea.segments[:2] and ec.segments[2] is not ea.segments[2],
                'different admissions share the blocks and segments of their common prefix',
                blocks=[len(a.blocks), len(c.blocks)])
    for k, i in enumerate(ids):
        runtime.run([runtime.observe(i, bytes(range(32, 96)) * (k + 1))])
    child = runtime.fork(ids[0])
    runtime.drones[child].session.evict_oldest(1100)
    for i in [*ids, child]:
        runtime.run([runtime.act(i, 'recurrent')])
    for i in [*ids, child]:
        runtime.retire(i)
    del sessions, a, b, c, ea, eb, ec
    gc.collect()
    note = runtime.pool.note()
    suite.check((note['blocks'], note['directories'], note['evidence_segments']) == (0, 0, 0),
                'retiring every drone reclaims every block, directory and segment', pool=note)
    suite.check(runtime.pool.product.materializations == 0, 'no contiguous bank was materialized')


def main() -> int:
    suite = Suite('q11_context', 'R11', seed=SEED)
    torch.manual_seed(SEED)
    sealing(suite)
    differential(suite)
    fork_parity(suite)
    divergence(suite)
    sharing_and_reclamation(suite)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
