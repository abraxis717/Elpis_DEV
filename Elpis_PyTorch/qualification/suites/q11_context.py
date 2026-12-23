"""R11A: sealing integrity of the successor carrier (the R11B/C context checks are added below)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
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
    shared = r['shared_and_divergent']
    suite.check(shared['untouched_drone_unchanged'] and all(shared[k]['correct'] == shared[k]['reads']
                for k in ('drone0', 'drone1', 'drone1_after_seal')),
                'shared context: one drone appending and sealing leaves the others unchanged', result=shared)
    suite.check(all(r['persistence'].values()), 'snapshot and restore are exact and refuse other weights',
                result=r['persistence'])


def main() -> int:
    suite = Suite('q11_context', 'R11', seed=SEED)
    torch.manual_seed(SEED)
    sealing(suite)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
