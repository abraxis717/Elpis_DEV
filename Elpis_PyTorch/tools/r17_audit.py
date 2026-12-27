"""R17 B: reproduce the R16 failures on the R16 checkpoints (the R17 code with every option off is bit-identical).

python -B tools/r17_audit.py split   --cache DIR --r13 DIR --out FILE    # B.1/B.2: first failures, joint oracles,
                                                                          # scorer confusability, matched traces
python -B tools/r17_audit.py depth   --cache DIR --r13 DIR --out FILE    # B.3: reads 9-16 event by event
python -B tools/r17_audit.py works   --cache DIR --r13 DIR --out FILE    # B.4: stage transplants, drift, gradient conflict
python -B tools/r17_audit.py causal  --cache DIR --r13 DIR --out FILE    # B.5: retained gains and revision payload
python -B tools/r17_audit.py utility --cache DIR --r13 DIR --out FILE    # G: delayed utility of the losing decision

`works` also needs the R16 per-stage checkpoints (c_all2-SEED-STAGE.pt) in --cache.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r16_experiments as base                                                  # noqa: E402
from elpis_unified.native import engine, evaluate, tasks, train                        # noqa: E402

SEEDS = (40001, 7, 123)
OPS = tasks.OPS
QUERY, STORE, REFINE, REVISE, FINISH, UNRESOLVED = range(6)
WEAK = {'works': ('relation', 15, dict(questions_=('works',), symbols=False)),
        'lives': ('relation', 15, dict(questions_=('lives',), symbols=False)),
        'owned': ('relation', 15, dict(questions_=('owned',), symbols=False)),
        'owner': ('relation', 15, dict(questions_=('owner',), symbols=False)),
        'register_chase': ('register_chase', 16, {}), 'tchain_d16': ('tchain', 17, dict(depths=(16,))),
        'counted_c6': ('counted', 18, dict(counts=(6,)))}


def episode(name: str, seed: int, rows: int = 256, split: str = 'test'):
    family, index, options = WEAK[name]
    if family == 'register_chase':                            # the older generator takes no question count
        return base.full_entries()['register_chase'](seed, split)[0]
    return base.native_entry(family, index, rows, questions=1, **options)(seed, split)[0]


def run(tower, ep, **kw):
    trace: list = []
    with torch.no_grad():
        out = engine.run_episode(tower, ep, engine.options(trace=trace, **kw))
    return out, trace


def per_row(out, trace) -> dict:
    """action row -> its events in order."""
    events = collections.defaultdict(list)
    for event in trace:
        for i, row in enumerate(event['rows'].tolist()):
            events[row].append({k: event[k][i] for k in ('choice', 'gold', 'legal', 'logits', 'reads', 'seen',
                                                         'revised', 'content', 'mask', 'gold_key', 'status_probs')})
    return events


def positions(ep, out) -> list:
    """(scored flat position, action row or None) for every scored position."""
    B, T = ep.x.shape
    at = {int(r): i for i, r in enumerate(out['rows'].tolist())}
    return [(int(p), at.get(int(p))) for p in ep.mask.reshape(-1).nonzero()[:, 0].tolist()]


def first_failure(ep, out, events, position: int, row) -> str:
    """Where this scored position first leaves the labelled program ('none': answered correctly)."""
    y, status = int(ep.y.reshape(-1)[position]), int(ep.status.reshape(-1)[position])
    action = out['action']
    if row is None:
        return 'engagement'
    if int(action['status'][row]) == engine.RESOLVED:
        right = int(action['logits'][row].argmax()) == y and status == 0
    else:
        right = status != 0
    if right:
        return 'none'
    reads = 0
    for e in events[row]:
        choice, gold = int(e['choice']), int(e['gold'])
        if status == 0 and gold == UNRESOLVED:
            return 'operand_not_visible'
        if choice != gold:
            if choice == QUERY and gold != QUERY:
                return f'extra_query_instead_of_{OPS[gold]}'
            return f'{OPS[choice]}_instead_of_{OPS[gold]}'
        if choice == QUERY:
            key = action['keys'][row, reads]
            want = e['gold_key']
            wrong = [s for s in (0, 1) if not torch.equal(key[8 * s:8 * s + 8], want[8 * s:8 * s + 8])]
            if wrong:
                return 'key_segment_' + '+'.join(str(s) for s in wrong)
            found = int(action['status_gold'][row, reads]) != tasks.MISSING
            if not found:
                return 'ranking_or_missing_record'
            if int(action['status_pred'][row, reads]) != int(action['status_gold'][row, reads]):
                return 'status_interpretation'
            reads += 1
        if choice == FINISH:
            return 'emission'
        if choice == UNRESOLVED:
            return 'unresolved_instead_of_answer' if status == 0 else 'answer_instead_of_unresolved'
    return 'exhausted'


ORACLES = (('engage',), ('memory',), ('key0',), ('key1',), ('keys',), ('ops',), ('status',), ('output',),
           ('ops', 'keys'), ('engage', 'memory', 'keys'), ('engage', 'memory', 'ops', 'keys'),
           ('engage', 'memory', 'ops', 'keys', 'status'), ('engage', 'memory', 'ops', 'keys', 'status', 'output'))


def confusability(ep, out, events) -> dict:
    """Query decisions whose valid candidate shares its first two bytes with a visible invalid candidate (the
    two-byte scorer can separate them only by position), and the same under full eight-byte content."""
    queries = two = full = 0
    for row, chain in events.items():
        for e in chain:
            if int(e['gold']) != QUERY:
                continue
            content, mask, key = e['content'], e['mask'], e['gold_key']
            for s in (0, 1):
                seg = key[8 * s:8 * s + 8]
                valid = (content == seg).all(-1) & mask
                invalid = mask & ~valid
                if not bool(valid.any()) or not bool(invalid.any()):
                    continue
                queries += 1
                a, b = content[valid], content[invalid]
                two += int((a[:, None, :2] == b[None, :, :2]).all(-1).any())
                full += int((a[:, None] == b[None]).all(-1).any())
    return {'segment_decisions': queries, 'confusable_two_bytes': two, 'confusable_eight_bytes': full}


def permutation_dependence(tower, ep) -> float:
    """How often the composer's chosen content changes when the candidate positions are permuted (content kept)."""
    nat = tower.relational.native
    compose, changed, total = nat.compose, [0], [0]
    order = torch.randperm(24, generator=torch.Generator().manual_seed(5))

    def watched(emb, r, h0, attr, status, slots_hot, reads_hot, content, mask):
        straight = compose(emb, r, h0, attr, status, slots_hot, reads_hot, content, mask)
        moved = compose(emb, r, h0, attr, status, slots_hot, reads_hot, content[:, order], mask[:, order])
        C = content.shape[1]
        a, b = straight.argmax(-1), moved.argmax(-1)
        for s in (0, 1):
            pick = lambda c, x: torch.where((x < C)[:, None], c.gather(1, x.clamp_max(C - 1)[:, None, None].expand(  # noqa
                -1, -1, 8))[:, 0], (x - C).clamp_min(0)[:, None].expand(-1, 8))
            same = (pick(content, a[:, s]) == pick(content[:, order], b[:, s])).all(-1)
            changed[0] += int((~same).sum())
            total[0] += len(same)
        return straight

    nat.compose = watched
    try:
        with torch.no_grad():
            engine.run_episode(tower, ep, engine.options())
    finally:
        del nat.compose
    return round(changed[0] / max(1, total[0]), 4)


def split(args) -> dict:
    out: dict = {}
    for seed in SEEDS:
        tower, info = base.load(args.cache, 'c_all2', seed, args.r13)
        row: dict = {'checkpoint_sha_prefix': info['checkpoint']}
        for name in WEAK:
            ep = episode(name, seed)
            result, trace = run(tower, ep)
            events = per_row(result, trace)
            where = positions(ep, result)
            reasons = [first_failure(ep, result, events, p, r) for p, r in where]
            counts = collections.Counter(reasons)
            entry = {'n': len(where), 'correct': round(counts['none'] / len(where), 4),
                     'first_failure': dict(counts.most_common()), 'confusability': confusability(ep, result, events),
                     'choice_changes_under_candidate_permutation': permutation_dependence(tower, ep)}
            failed = [(p, r) for (p, r), why in zip(where, reasons) if why != 'none']
            oracles = {}
            for o in ORACLES:
                again, t2 = run(tower, ep, oracle=o)
                ev2 = per_row(again, t2)
                at2 = dict(positions(ep, again))
                fixed = sum(first_failure(ep, again, ev2, p, at2.get(p)) == 'none' for p, _ in failed)
                right = sum(first_failure(ep, again, ev2, p, at2.get(p)) == 'none' for p, _ in where)
                oracles['+'.join(o)] = {'fixed_of_failed': round(fixed / max(1, len(failed)), 4),
                                        'correct': round(right / len(where), 4)}
            entry['oracles'] = oracles
            for label, wanted in (('success_trace', 'none'), ('failure_trace', None)):
                for (p, r), why in zip(where, reasons):
                    if r is not None and ((why == 'none') == (wanted == 'none')):
                        ops_ = [OPS[int(e['choice'])] for e in events[r]][:8]
                        gold = [OPS[int(e['gold'])] for e in events[r]][:8]
                        entry[label] = {'why': why, 'ops': ops_, 'gold': gold,
                                        'keys': [bytes(int(b) for b in k).hex() for k in
                                                 result['action']['keys'][r, :int(result['action']['reads'][r])][:4]]}
                        break
            row[name] = entry
            print(seed, name, entry['correct'], list(entry['first_failure'].items())[:4], flush=True)
        out[str(seed)] = row
        args.out.write_text(json.dumps(out, indent=1))
    return out


def depth(args) -> dict:
    cases = {'d15': dict(depths=(15,)), 'd16': dict(depths=(16,)), 'long17': dict(variant='long'),
             'loop': dict(variant='loop'), 'missing': dict(variant='missing'), 'early': dict(depths=(2, 3))}
    out: dict = {}
    for seed in SEEDS:
        tower, _ = base.load(args.cache, 'c_all2', seed, args.r13)
        row = {}
        for label, options in cases.items():
            ep = tasks.make('tchain', tasks.episode_seed(seed, 'test', 9000 + len(label)), 128, questions=1,
                            **options)
            result, trace = run(tower, ep)
            events = per_row(result, trace)
            where = positions(ep, result)
            diverged = collections.Counter()
            survive_num = collections.Counter()
            survive_den = collections.Counter()
            at_divergence: dict = collections.defaultdict(list)
            finish_at_limit = {'reached_16_on_path': 0, 'finished_then': 0}
            raw_masked_disagree = decisions = 0
            for p, r in where:
                if r is None:
                    continue
                ok = True
                reads = 0
                for e in events[r]:
                    choice, gold = int(e['choice']), int(e['gold'])
                    decisions += 1
                    raw_masked_disagree += int(int(e['logits'].argmax()) != choice)
                    k = int(e['reads'])
                    if ok:
                        survive_den[k] += 1
                        right = choice == gold
                        if choice == QUERY and gold == QUERY:
                            key = result['action']['keys'][r, reads]
                            right = bool(torch.equal(key, e['gold_key']))
                        survive_num[k] += int(right)
                        if not right:
                            ok = False
                            diverged[(k, OPS[choice], OPS[gold])] += 1
                            logp = e['logits'].masked_fill(~e['legal'], float('-inf')).log_softmax(-1)
                            at_divergence[k].append({'choice': OPS[choice], 'gold': OPS[gold],
                                                     'legal': [OPS[i] for i in range(6) if bool(e['legal'][i])],
                                                     'p_choice': round(float(logp[choice].exp()), 3),
                                                     'p_gold': round(float(logp[gold].exp()), 3),
                                                     'seen': bool(e['seen']), 'revised': int(e['revised']),
                                                     'terminal_seen': round(float(e['status_probs'][tasks.TERMINAL]), 3)})
                        if k >= 16 and ok:
                            finish_at_limit['reached_16_on_path'] += 1
                            finish_at_limit['finished_then'] += int(choice == FINISH)
                    reads += int(choice == QUERY)
            late = {k: v for k, v in sorted(at_divergence.items()) if k >= 8}
            row[label] = {
                'n': len(where),
                'divergence_by_read': {f'{k}:{c}_for_{g}': v for (k, c, g), v in sorted(diverged.items())},
                'conditional_survival': {str(k): round(survive_num[k] / survive_den[k], 4) for k in sorted(survive_den)},
                'finish_at_limit': finish_at_limit,
                'raw_argmax_was_illegal': round(raw_masked_disagree / max(1, decisions), 4),
                'late_divergence_examples': {str(k): v[:3] for k, v in late.items()},
                'outcomes': {'resolved': int((result['action']['status'] == engine.RESOLVED).sum()),
                             'unresolved': int((result['action']['status'] == engine.UNRESOLVED_OUT).sum()),
                             'exhausted': int((result['action']['status'] == engine.EXHAUSTED).sum())}}
            print(seed, label, row[label]['outcomes'], list(row[label]['divergence_by_read'].items())[:3], flush=True)
        out[str(seed)] = row
        args.out.write_text(json.dumps(out, indent=1))
    return out


# B.4: where 'works' is lost. Stage-pair transplants and inverse restorations per owner on paired inputs, producer
# feature drift, and producer gradient conflict between the degraded family and the degrading stage mix.
WORKS_ENTRIES = {
    'works': ('relation', 15, dict(questions_=('works',), symbols=False)),
    'lives': ('relation', 15, dict(questions_=('lives',), symbols=False)),
    'tchain_d4': ('tchain', 4, dict(depths=(4,))),
    'register_lookup': ('register_lookup', 7, {}),
}
TRANSITIONS = {40001: (('s3_ersa', 's3_apra_decode'), ('s3_output', 's4_compose'), ('s5_auto', 's6_joint')),
               123: (('s3_output', 's4_compose'), ('s4_compose', 's5_auto')),
               7: (('s3_ersa', 's3_apra_decode'), ('s3_output', 's4_compose'))}
PRODUCERS = ('observe', 'orient', 'composer')


def works_entries() -> dict:
    return {k: base.native_entry(f, i, 128, **({} if f == 'register_lookup' else dict(questions=1)), **o)
            for k, (f, i, o) in WORKS_ENTRIES.items()}


def load_native(tower, weights: dict) -> None:
    named = dict(tower.named_parameters())
    with torch.no_grad():
        for n, v in weights.items():
            named['relational.native.' + n].copy_(v)


def probe_features(tower, seed: int, entry) -> dict:
    """Producer outputs on fixed inputs: observe on every resident record of fixed tables, orient on fixed positions."""
    nat = tower.relational.native
    emb = tower.core.backbone.embed.weight
    with torch.no_grad():
        tables, batch, _, _ = engine.prepare_episode(tower, entry(seed, 'dev')[0], engine.options(oracle=('engage',)))
        rec = tables.pages[:, :24].reshape(-1, 32)
        ones = torch.ones(len(rec))
        status, attr, evidence = nat.interpret(emb, rec, rec[:, 8:24], ones, ones * 0.1,
                                               torch.ones(len(rec), dtype=torch.bool))
    return {'r': batch['r'], 'attr': attr, 'evidence': evidence, 'status': status.argmax(-1)}


def drift(a: dict, b: dict) -> dict:
    cos = lambda x, y: float(torch.nn.functional.cosine_similarity(x, y, -1).mean())
    return {'r_cos': round(cos(a['r'], b['r']), 4), 'attr_cos': round(cos(a['attr'], b['attr']), 4),
            'evidence_cos': round(cos(a['evidence'], b['evidence']), 4),
            'status_agreement': round(float((a['status'] == b['status']).float().mean()), 4)}


def producer_grad(tower, seed: int, families, steps: int = 8) -> dict:
    """Mean supervised-loss gradient of the producer parameters over fixed training-split batches."""
    named = [(n[len('relational.native.'):], p) for n, p in tower.named_parameters()
             if n.startswith('relational.native.')]
    chosen = [(n, p) for n, p in named if train.owner_of(n) in PRODUCERS]
    for _, p in named:
        p.requires_grad_(False)
    for _, p in chosen:
        p.requires_grad_(True)
        p.grad = None
    for i in range(steps):
        ep = train.episode(families[i % len(families)], seed, 8, 16, 450_000 + i)
        losses = engine.Losses()
        engine.run_episode(tower, ep, engine.Options(teacher=1.0, supervise=True, seed=11 + i), losses)
        sum(v for v in (losses.mean(k) for k in train.ALL_LOSSES + ('compute',) if k in losses.items)).backward()
    out = {}
    for owner in PRODUCERS:
        out[owner] = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel())
                                for n, p in chosen if train.owner_of(n) == owner]) / steps
    for _, p in named:
        p.requires_grad_(False)
    return out


def works(args) -> dict:
    entries = works_entries()
    out: dict = {}

    def accuracy(tower, seed, names):
        report, _ = base.evaluate_entries(tower, {n: entries[n] for n in names}, seed, 'dev', ci=False)
        return {n: report[n]['correct'] for n in names}

    for seed, transitions in TRANSITIONS.items():
        tower, _ = base.load(args.cache, 'c_all2', seed, args.r13)
        stage = lambda s: torch.load(args.cache / f'c_all2-{seed}-{s}.pt', map_location='cpu',
                                     weights_only=False)['native']
        row: dict = {'transitions': []}
        for a, b in transitions:
            before, after = stage(a), stage(b)
            item: dict = {'from': a, 'to': b}
            load_native(tower, before)
            item['before'] = accuracy(tower, seed, entries)
            features = probe_features(tower, seed, entries['works'])
            load_native(tower, after)
            item['after'] = accuracy(tower, seed, entries)
            item['producer_drift'] = drift(features, probe_features(tower, seed, entries['works']))
            owners = sorted({train.owner_of(n) for n in before if not torch.equal(before[n], after[n])})
            item['changed_owners'] = owners
            item['lost'] = [k for k in entries if item['before'][k] - item['after'][k] > 0.1]
            table = {}
            for owner in owners:                  # advance only this owner, then restore only this owner
                for label, take_after in ((f'only_{owner}_advanced', True), (f'{owner}_restored', False)):
                    load_native(tower, {n: (after[n] if (train.owner_of(n) == owner) == take_after else before[n])
                                        for n in before})
                    table[label] = accuracy(tower, seed, item['lost'] or ('works',))
            item['transplants'] = table
            row['transitions'].append(item)
            out[str(seed)] = row
            args.out.write_text(json.dumps(out, indent=1))
            print(seed, a, b, 'lost', item['lost'], flush=True)
        a, b = transitions[0]                     # gradient conflict at the checkpoint before the first loss
        load_native(tower, stage(a))
        mix = {s.name: s for s in train.corrective_plan(1.0, train.ROUND2)}[b].mix
        lost = producer_grad(tower, seed, ('relation',))
        mixed = producer_grad(tower, seed, tuple(dict.fromkeys(mix)))
        row['producer_gradient_cosine_relation_vs_stage_mix'] = {
            'checkpoint': a, 'stage_mix_of': b,
            **{o: round(float(torch.nn.functional.cosine_similarity(lost[o], mixed[o], 0)), 4) for o in PRODUCERS}}
        out[str(seed)] = row
        args.out.write_text(json.dumps(out, indent=1))
    return out


# G: delayed utility. At a failed row's first diverging decision, from the same saved state (the run is replayed
# exactly up to it): leave it unchanged, force the labelled operation, or force a different legal operation that adds
# one event without new evidence (the length-matched control).
UTILITY = ('tchain_d16', 'counted_c6', 'works', 'owner')


def utility(args) -> dict:
    out: dict = {}
    for seed in SEEDS:
        tower, info = base.load(args.cache, 'c_all2', seed, args.r13)
        row: dict = {'checkpoint_sha_prefix': info['checkpoint']}
        for name in UTILITY:
            ep = episode(name, seed)
            result, trace = run(tower, ep)
            where = positions(ep, result)
            first: dict = {}                             # action row -> (event, chosen, labelled)
            for event in (e for e in trace if 'choice' in e):
                for i, r in enumerate(event['rows'].tolist()):
                    choice, gold = int(event['choice'][i]), int(event['gold'][i])
                    if r not in first and gold >= 0 and choice != gold:
                        first[r] = (event['event'], choice, gold)
            failed = {r for p, r in where if r is not None and r in first and not correct(ep, result, p, r)}
            if not failed:
                row[name] = {'failed_rows': 0}
                continue

            def forced(pick) -> float:
                def override(event, rows):
                    return torch.tensor([pick(*first[r]) if r in failed and first[r][0] == event else -1
                                         for r in rows.tolist()])
                again, _ = run(tower, ep, override=override)
                return sum(correct(ep, again, p, r) for p, r in where if r in failed) / len(failed)

            row[name] = {'failed_rows': len(failed),
                         'recovered_unchanged': round(forced(lambda e, choice, gold: choice), 4),
                         'recovered_labelled': round(forced(lambda e, choice, gold: gold), 4),
                         'recovered_length_matched': round(forced(
                             lambda e, choice, gold: engine.STORE if gold != engine.STORE else engine.REFINE), 4)}
        out[str(seed)] = row
        args.out.write_text(json.dumps(out, indent=1))
        print(seed, {k: v for k, v in row.items() if k in UTILITY}, flush=True)
    return out


def correct(ep, out, position: int, row: int) -> bool:
    y, status = int(ep.y.reshape(-1)[position]), int(ep.status.reshape(-1)[position])
    action = out['action']
    if int(action['status'][row]) == engine.RESOLVED:
        return int(action['logits'][row].argmax()) == y and status == 0
    return status != 0


def causal(args) -> dict:
    full = base.full_entries()
    cases = (('no_apra', dict(no_apra=True), ('accum_d3',)), ('anchored', dict(apra='anchored'), ('accum_d3',)),
             ('no_slots', dict(no_slots=True), ('join', 'equal', 'sum')),
             ('no_memory', dict(no_memory=True), ('r14_delayed', 'live', 'r14_register_lookup')),
             ('no_feedback_as_R16', dict(no_feedback=True), ('movedq', 'redirect', 'tchain_d4')),
             ('payload_zero', dict(ablate=('payload_zero',)), ('movedq', 'redirect', 'tchain_d4')),
             ('payload_shuffled', dict(ablate=('payload_shuffled',)), ('movedq', 'redirect', 'tchain_d4')),
             ('counter_hidden', dict(ablate=('counter_hidden',)), ('movedq', 'redirect', 'tchain_d4')),
             ('revise_removed', dict(ablate=('revise_removed',)), ('movedq', 'redirect', 'tchain_d4')))
    out: dict = {}
    for seed in SEEDS:
        tower, _ = base.load(args.cache, 'c_all2', seed, args.r13)
        names = sorted({e for _, _, es in cases for e in es})
        reference, _ = base.evaluate_entries(tower, {n: full[n] for n in names}, seed, 'test', ci=False)
        row = {'reference': {n: reference[n]['correct'] for n in names}}
        for label, kw, entries in cases:
            rep, _ = base.evaluate_entries(tower, {n: full[n] for n in entries}, seed, 'test',
                                           opt=engine.options(**kw), ci=False)
            row[label] = {n: {'correct': rep[n]['correct'], 'revised_when_needed': rep[n]['revised_when_needed']}
                          for n in entries}
        for n in ('movedq', 'redirect'):
            rep, _ = base.evaluate_entries(tower, {n: full[n]}, seed, 'test', ci=False)
            row.setdefault('revision_use', {})[n] = rep[n]['revised_when_needed']
        out[str(seed)] = row
        args.out.write_text(json.dumps(out, indent=1))
        print(seed, {k: v for k, v in row.items() if k in ('no_apra', 'no_slots', 'revise_removed')}, flush=True)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('split', 'depth', 'works', 'causal', 'utility'))
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    {'split': split, 'depth': depth, 'works': works, 'causal': causal, 'utility': utility}[args.command](args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
