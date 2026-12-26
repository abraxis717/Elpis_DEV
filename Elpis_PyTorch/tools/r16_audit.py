"""R16B: an executable audit of the R15 control path, on a trained R15 checkpoint.

python -B tools/r16_audit.py --cache <R15 run cache> --out evidence/R16

Writes ARCHITECTURE_AUDIT.json (every trainable relationship), INFORMATION_FLOW.json, GRADIENT_OWNERSHIP.json
and FORCED_BRANCH_PARITY.json. Reads R15 code and checkpoints only; changes nothing.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r15_evaluation as evaluation                                             # noqa: E402
import r15_experiments as experiments                                           # noqa: E402
import r15_memory_addressing as addressing                                      # noqa: E402
from elpis_unified.recurrent import core, data, evaluate, train                 # noqa: E402
from elpis_unified.relational import faculties as ops                           # noqa: E402

SEED = 40001


def rms(x) -> float:
    return float(x.pow(2).mean().sqrt())


@contextlib.contextmanager
def spy(owner, name: str, record):
    """Call ``record(args, result)`` around every call of ``owner.name``."""
    original = getattr(owner, name)

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        record(args, result)
        return result
    setattr(owner, name, wrapped)
    try:
        yield
    finally:
        setattr(owner, name, original)


def tower_of(cache: Path):
    tower, _ = experiments.load_tower(cache, 'r15', SEED)
    return tower


# ------------------------------------------------------------------ 1. APRA accumulation
def anchored_dependence(tower) -> dict:
    """Vary an earlier observation, hold the final one (and h0) fixed: how much does the final hypothesis move?"""
    ep = data.make('chase', 5, 8, depths=(3,))
    tables = train.tables_of(tower, ep)
    h = ops.orient(tower, ep.x, ep.signal)[0].reshape(-1, 128)[:64]
    codes = tables.fields[0][tables.mask[0]]
    pick = lambda k: codes[torch.randint(len(codes), (len(h),), generator=torch.Generator().manual_seed(k))]  # noqa
    with torch.no_grad():
        e1, e1b, e2 = (core.evidence(tower, pick(k), h) for k in (1, 2, 3))
        out = {}
        for base in ('anchored', 'recursive', 'gated'):
            finals = []
            for first in (e1, e1b):
                z = core.initial_state(tower, base, h, ops.neutral(tower, h))
                for e in (first, e2):
                    z = core.refine(tower, base, h, z, e)[0]
                finals.append(z)
            out[base] = {'final_change_over_rms_h0': round(rms(finals[0] - finals[1]) / rms(h), 6),
                         'earlier_observation_change_over_rms_h0': round(rms(e1 - e1b) / rms(h), 4)}
    return out


# ------------------------------------------------------------------ 2. revision: training against serving
def revision_parity(cache: Path) -> dict:
    ep = data.make('redirect', 11, 16, share=0.6)
    record = {'train': [], 'serve': []}
    tower = tower_of(cache)
    trainer = train.Trainer(tower, train.Spec(seed=SEED, steps=4000))
    with spy(core, 'revise', lambda a, r: record['train'].append((a[1].detach().clone(), a[2].detach().clone()))):
        trainer.forward(ep, 0)                                   # step 0: every page teacher forced
    trainer.close()
    tower = tower_of(cache)
    with spy(core, 'revise', lambda a, r: record['serve'].append((a[1].clone(), a[2].clone()))):
        evaluate.run(tower, ep, evaluate.options(oracle=('source', 'pages', 'stop')))
    train_h = torch.cat([h for h, _ in record['train']])
    train_a = torch.cat([a for _, a in record['train']])
    serve_h = torch.cat([h for h, _ in record['serve']])
    serve_a = torch.cat([a for _, a in record['serve']])
    pairs = [(i, int((serve_h - h).abs().sum(-1).argmin())) for i, h in enumerate(train_h)]
    pairs = [(i, j) for i, j in pairs if float((serve_h[j] - train_h[i]).abs().max()) == 0.0]
    at, on = torch.tensor([i for i, _ in pairs]), torch.tensor([j for _, j in pairs])
    h, a_train, a_serve = train_h[at], train_a[at], serve_a[on]
    with torch.no_grad():
        h_train, h_serve = core.revise(tower, h, a_train), core.revise(tower, h, a_serve)
        tables = train.tables_of(tower, ep)
        next_pick = lambda hh: tables.scores(tower, core.query(tower, core.local_address(tower, hh)),   # noqa: E731
                                             torch.zeros(len(hh), dtype=torch.long)).argmax(-1)
        differ = float((next_pick(h_train) != next_pick(h_serve)).float().mean())
    out = {'matched_revisions': len(pairs),
           'address_supplied_to_revision': {'training': 'a_next (after the advance)',
                                            'serving_and_evaluator': 'current address'},
           'identical_address_fraction': round(float((a_train == a_serve).all(-1).float().mean()), 4),
           'address_cosine_mean': round(float(torch.nn.functional.cosine_similarity(a_train, a_serve).mean()), 4),
           'revision_delta_difference_over_serving_delta':
               round(rms(h_train - h_serve) / max(rms(h_serve - h), 1e-12), 4),
           'next_query_page_differs_fraction': round(differ, 4)}
    out['session'] = session_revision(cache)
    return out


def session_revision(cache: Path) -> dict:
    """The live session with a scripted policy that revises: which address does its revision receive?"""
    from elpis_unified.recurrent.adapters import INTEGRATE, NEXT, SOURCES
    from elpis_unified.recurrent.session import ControlSession
    tower = tower_of(cache)
    with torch.no_grad():
        for head in tower.relational.control.head.values():
            head.weight.zero_()
            head.bias.fill_(-100.0)
        tower.relational.control.head['orient'].bias[SOURCES.index('local_query')] = 0.0
        tower.relational.control.head['decide'].bias[NEXT.index('revise')] = 5.0
        tower.relational.control.head['decide'].bias[NEXT.index('finish')] = 1.0
        tower.relational.control.head['act'].bias[INTEGRATE.index('integrated')] = 0.0
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    ep = data.make('redirect', 3, 1)
    session = ControlSession(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :1])
    calls = {'current': [], 'next': [], 'revision': []}
    with spy(core, 'query', lambda a, r: calls['current'].append(a[1].clone())), \
            spy(core, 'decide', lambda a, r: calls['next'].append(r['a_next'].clone())), \
            spy(core, 'revision_delta', lambda a, r: calls['revision'].append(a[2].clone())):
        ticket, _, report = session.prepare_relational()
    session.discard(ticket)
    session.retire()
    a, current, nxt = calls['revision'][0], calls['current'][0], calls['next'][0]
    return {'ops': report['ops'], 'revision_receives_current_address': bool(torch.equal(a, current)),
            'revision_receives_next_address': bool(torch.equal(a, nxt))}


def publication_parity(cache: Path) -> dict:
    """Which observation the publication register receives: the trainer's against the evaluator's (serving)."""
    out = {'training': 'the local-address read at every position', 'serving': 'the first read of the actual query'}
    for family in ('chase', 'register_chase'):                   # local and recalled query sources
        ep = data.make(family, 7, 16)
        seen = {}
        for name in ('train', 'serve'):
            tower = tower_of(cache)
            sub = tower.relational
            original = sub.emit_many

            def capture(names, _original=original, _n=name, **inputs):
                if 'observe.publish' in names:
                    seen[_n] = inputs['code'].detach().clone()
                return _original(names, **inputs)
            sub.emit_many = capture
            if name == 'train':
                trainer = train.Trainer(tower, train.Spec(seed=SEED, steps=4000))
                trainer.forward(ep, 3999)                        # no teacher forcing left
                trainer.close()
            else:
                evaluate.run(tower, ep, evaluate.options(oracle=('source', 'pages', 'stop', 'memory')))
            sub.emit_many = original
        rows = (ep.depth > 0) & ep.mask
        differ = (seen['train'] - seen['serve'])[rows].abs().sum(-1) > 1e-6
        out[family] = {'positions_with_a_read': int(rows.sum()),
                       'published_observation_differs_fraction': round(float(differ.float().mean()), 4)}
    return out


def branch_coverage(parity: dict) -> dict:
    source = inspect.getsource(train.Trainer)
    return {
        'finish': {'training_executes': True, 'labelled': True, 'serving': True},
        'next': {'training_executes': 'only along the annotated path, never chosen', 'labelled': True,
                 'serving': True},
        'refine_local': {'training_executes': 'REFINE' in source, 'labelled': False, 'serving': True},
        'revise': {'training_executes': True, 'labelled': True, 'serving': True,
                   'identical_inputs': parity['identical_address_fraction'] == 1.0},
        'unresolved': {'training_executes': False, 'labelled': True, 'serving': True},
        'note': 'training never acts on unresolved rows and has no local-refinement path',
    }


# ------------------------------------------------------------------ 3, 4. revision inputs and evidence content
def revision_information(tower) -> dict:
    ep = data.make('redirect', 4, 8)
    tables = train.tables_of(tower, ep)
    h = ops.orient(tower, ep.x, ep.signal)[0].reshape(-1, 128)[:64]
    codes = tables.fields[0][tables.mask[0]]
    with torch.no_grad():
        a = core.local_address(tower, h)
        deltas, corrections = [], []
        for k in (1, 2):
            code = codes[torch.randint(len(codes), (len(h),), generator=torch.Generator().manual_seed(k))]
            e = core.evidence(tower, code, h)
            z, d = core.refine(tower, 'anchored', h, ops.neutral(tower, h), e)
            dec = core.decide(tower, h, z, d, a, core.facts(len(h), h), None)
            corrections.append(dec['correct'])
            deltas.append(core.revision_delta(tower, h, a))
    return {'signature': list(inspect.signature(core.revision_delta).parameters),
            'delta_change_when_only_evidence_changes': rms(deltas[0] - deltas[1]),
            'decide_correction_change_for_the_same_pairs': round(rms(corrections[0] - corrections[1]), 4),
            'finding': 'the revision cannot distinguish evidence: it receives only h0 and the address, through '
                       'the orient_query head R13 trains for query correction'}


def evidence_representation(tower) -> dict:
    codes = ops.byte_codes(tower).detach()
    g = torch.Generator().manual_seed(1)
    base = torch.randint(65, 90, (400, 32), generator=g).to(torch.uint8)
    spans = {'identity_key_bytes_8_15': (8, 16), 'relation_key_bytes_16_23': (16, 24),
             'value_byte_24': (24, 25), 'value_byte_25': (25, 26), 'value_bytes_26_31': (26, 32)}
    out = {}
    for name, (lo, hi) in spans.items():
        other = base.clone()
        other[:, lo:hi] = torch.randint(97, 123, (400, hi - lo), generator=g).to(torch.uint8)
        same = (train.field_codes(codes, base[:, None]) == train.field_codes(codes, other[:, None])).all(-1)
        out[name] = {'pairs': 400, 'indistinguishable_fraction': round(float(same.float().mean()), 4)}
    return {'evidence_is': 'code(byte 24) + rotate(code(byte 25)) if byte 25 differs', 'by_varied_span': out,
            'also_lost': ['the record identity and relation', 'whether the top candidate matched the key at all '
                          '(found is true whenever any candidate shares the cue)'],
            'no_representation_of': ['ordered spans beyond two bytes', 'negation or scope markers', 'conflicts']}


# ------------------------------------------------------------------ 5. memory addressing
def memory_collisions() -> dict:
    config = addressing.MemoryConfig()
    g = torch.Generator().manual_seed(2)
    va, vb = (torch.randn(addressing.HEADS * addressing.VALUE, generator=g) for _ in range(2))
    replaced = addressing.run(config, [(None, 65, va), (None, 81, vb), (65, None, va)])[-1]
    erased = addressing.run(config, [(None, 65, va), (None, 81, torch.zeros_like(vb)), (65, None, va)])[-1]
    pairs = [(a, b) for a in range(256) for b in range(a + 1, 256)]
    return {'column': 'constants + byte % addresses (one operand byte)',
            'keys_16_apart_replace_each_other': bool(torch.allclose(replaced, vb)),
            'writing_an_alias_erases_the_binding': bool(rms(erased) == 0.0),
            'alias_probability_two_random_bytes': round(sum(a % 16 == b % 16 for a, b in pairs) / len(pairs), 4),
            'compound_identities': 'not addressable: every key is one operand byte'}


# ------------------------------------------------------------------ 6. what annotations decide in training
def trajectory_dependence(cache: Path) -> dict:
    tower = tower_of(cache)
    trainer = train.Trainer(tower, train.Spec(seed=SEED, steps=12000, balance=True, clip='tensor',
                                              stage_end=1 / 3))
    reads, disagree, total, on_path = 0, 0, 0, []
    wanted = 0
    for i, family in enumerate(('chase', 'walk', 'relation', 'redirect')):
        ep = data.make(family, 21 + i, 16)
        flat_source = ep.source.reshape(-1)
        rows = (ep.depth.reshape(-1) > 0) & ((flat_source & (data.LOCAL | data.RECALLED)) > 0)
        wanted += int(ep.depth.reshape(-1)[rows].clamp(max=16).sum())
        counted = []

        def on_scores(args, result, counted=counted):
            counted.append(len(args[2]))

        def on_decide(args, result):
            nonlocal disagree, total
            total += len(result['next'])
            disagree += int((result['next'].argmax(-1) != 1).sum())   # training executes 'next' until the depth
        with spy(train.Tables, 'scores', on_scores), spy(core, 'decide', on_decide):
            _, metrics = trainer.forward(ep, 11999)              # no teacher forcing left
        reads += sum(counted[1:])                                # the first call is the ingestion read
        on_path.append(metrics.get('chain_hit'))
    spec = trainer.spec
    mean_teacher = sum(trainer.teacher(s) for s in range(spec.steps)) / spec.steps
    trainer.close()
    return {'reads_executed': reads, 'reads_given_by_annotated_depth': wanted,
            'execution_length_from_annotation': 1.0, 'query_source_from_annotation': 1.0,
            'revision_position_from_annotation': 1.0, 'operations_executed_from_policy': 0.0,
            'policy_would_not_continue_but_training_did_fraction': round(disagree / max(total, 1), 4),
            'mean_teacher_forced_page_probability': round(mean_teacher, 4),
            'rows_left_on_gold_path_by_family': [round(float(v), 4) for v in on_path],
            'off_path_rows': 'receive no next, integrate or answer loss: the policy mistake is never a training '
                             'opportunity'}


# ------------------------------------------------------------------ 7. participation
def participation(cache: Path) -> dict:
    tower = tower_of(cache)
    trainer = train.Trainer(tower, train.Spec(seed=SEED, steps=24000, balance=True, stage_end=1 / 3))
    grads = {n: 0.0 for n, _ in trainer.named}
    for k in range(len(train.MIX)):
        trainer.optimizer.zero_grad(set_to_none=True)
        loss, _ = trainer.forward(train.training_episode(trainer.spec, 20000 + k), 20000 + k)
        if loss.requires_grad:
            loss.backward()
        for n, p in trainer.named:
            if p.grad is not None:
                grads[n] += float(p.grad.norm())
    trainer.close()
    entries = evaluation.full_entries()
    battery = {name: entries[name](SEED, 'test')[:1] for name in ('r14_lookup', 'chase_d2', 'redirect',
                                                                  'r14_register_lookup')}
    tower = tower_of(cache)

    def answers():
        out = []
        for eps in battery.values():
            for ep in eps:
                r = evaluate.run(tower, ep)
                out.append((r['byte'][ep.mask], (r['byte'] == ep.y)[ep.mask]))
        return out
    base = answers()
    named = dict(tower.named_parameters())
    table = {}
    for n in grads:
        p = named[n]
        saved = p.detach().clone()
        with torch.no_grad():
            p.zero_()
        cut = answers()
        with torch.no_grad():
            p.copy_(saved)
        changed = sum(float((a[0] != b[0]).float().mean()) for a, b in zip(base, cut)) / len(base)
        accuracy = sum(float(b[1].float().mean() - a[1].float().mean()) for a, b in zip(base, cut)) / len(base)
        table[n] = {'parameters': p.numel(), 'gradient_norm_sum': round(grads[n], 5),
                    'answers_changed_when_zeroed': round(changed, 4),
                    'accuracy_change_when_zeroed': round(accuracy, 4)}
    none = sorted(n for n, v in table.items() if v['gradient_norm_sum'] == 0)
    negligible = sorted(n for n, v in table.items() if v['gradient_norm_sum'] > 0
                        and v['answers_changed_when_zeroed'] < 0.005)
    return {'battery': {k: int(sum(int(e.mask.sum()) for e in v)) for k, v in battery.items()},
            'tensors': table, 'no_gradient': none, 'gradient_but_no_measured_effect': negligible,
            'no_gradient_parameters': sum(table[n]['parameters'] for n in none),
            'negligible_effect_parameters': sum(table[n]['parameters'] for n in negligible),
            'reused_heads': {'faculties.orient.heads.orient_query': 'R13 query correction, reused as the R15 '
                                                                    'orientation revision',
                             "faculties.orient.represent('orient.query')": 'also builds the local address'}}


# ------------------------------------------------------------------ the relationships
_R = ('owner', 'inputs', 'available', 'discarded', 'contract', 'interpretation', 'objective', 'gradient',
      'frequency', 'bypass', 'failure', 'independently_qualifiable')
RELATIONSHIPS = {
    'control.encode.local': ('orient', 'orient.query representation of h [64]', 'h (frozen ERSA state)',
                             'byte identities except through h', '16-d address', 'operand address', 'address0, '
                             'next, answer CE', 'all', 'every position', 'memory address a_mem', 'zero address is '
                             'rejected', True),
    'control.encode.memory': ('orient', 'memory message [64]', 'accepted memory read', 'read identity beyond the '
                              'message map', '16-d address', 'recalled operand address', 'address CE, answer CE',
                              'recalled rows', 'every position', 'local address', 'zero message gives zero '
                              'address', True),
    'control.encode.decision': ('decide', 'decide.continue representation [64]', 'd, z, h0, a, facts',
                                'the value bytes themselves', '16-d address', 'next address', 'address CE',
                                'continued rows', 'every read', 'identity bridge', 'zero address rejected', False),
    'control.bridge': ('decide', '16-d address', 'the decision address', '-', '16-d address', 'address '
                       'transition', 'address CE', 'continued rows', 'every read', 'identity', 'none', False),
    'control.to_query': ('harp', '16-d address', 'address only', 'everything not in 16 dims', '128-d input of '
                         'project_query', 'resident query', 'address CE', 'all reads', 'every read', 'none',
                         'wrong page returned as found', False),
    'faculties.observe': ('observe', 'field code [128] of bytes 24-25, h0', 'two value bytes', 'identity, '
                          'relation, bytes 26-31, match quality', 'capped 128-d evidence', 'APRA evidence',
                          'answer, next CE', 'query rows', 'every read', 'publication register', 'zero evidence',
                          True),
    'faculties.decide': ('decide', 'd, z, h0 [128] + inject(a) + facts', 'current evidence effect only (anchored)',
                         'all earlier evidence', 'next-operation logits, correction, address',
                         'operation, correction', 'next, answer CE', 'query rows', 'every read', 'none',
                         'argmax over legal ops', False),
    'faculties.orient.route+control.head.orient': ('orient', 'h [128] + inject(a_mem) + facts', 'h, memory read',
                                                   'the current byte identity except through h', '5 source '
                                                   'logits', 'where to query', 'source CE', 'all positions',
                                                   'every byte', 'none', 'argmax; an untrained head acts '
                                                   'directly', True),
    'faculties.orient.query (revision)': ('orient', 'h0 [128] + inject(a)', 'orientation and address', 'all '
                                          'evidence, correction and objective', 'capped 128-d orientation change',
                                          'revision', 'reorient source CE (on a_next in training)', 'annotated '
                                          'revisions', 'rare', 'none', 'stale revision rejected', False),
    'faculties.act+control.head.act': ('act', 'z + guide, correction, geometry, temporal, recall', 'the final '
                                       'refinement and messages', 'earlier evidence', 'capped integration into '
                                       'frozen Decode', 'answer', 'answer, integrate CE', 'all', 'every byte',
                                       'memory copy gate', 'fallback byte', True),
    'memory (R14 controller)': ('orient', 'window embeddings, orient features', 'bytes t-2..t, h', 'identities '
                                'beyond one byte', 'write/erase/read gates, key, value', 'explicit memory',
                                'operation CE', 'all', 'every byte', 'publication register', 'absent value '
                                'write blocked', True),
    'faculties.orient.publish+observe.publish+state.recall': ('orient/observe', 'h, first read field', 'h, two '
                                                              'value bytes', 'identity', '64-d register, gated',
                                                              'short memory', 'publish BCE, answer CE', 'all',
                                                              'every byte', 'explicit memory', 'register keeps '
                                                              'old value', True),
}
PREFIX = {'control.encode.local': ('control.encode.local',), 'control.encode.memory': ('control.encode.memory',),
          'control.encode.decision': ('control.encode.decision',), 'control.bridge': ('control.bridge',),
          'control.to_query': ('control.to_query',), 'faculties.observe': ('faculties.observe.',),
          'faculties.decide': ('faculties.decide.', 'control.head.decide', 'control.inject.decide'),
          'faculties.orient.route+control.head.orient': ('faculties.orient.heads.orient_route', 'control.head.orient',
                                                        'control.inject.orient', 'faculties.orient.block',
                                                        'faculties.orient.inputs'),
          'faculties.orient.query (revision)': ('faculties.orient.heads.orient_query',),
          'faculties.act+control.head.act': ('faculties.act.', 'control.head.act'),
          'memory (R14 controller)': ('memory.',),
          'faculties.orient.publish+observe.publish+state.recall': ('faculties.orient.heads.orient_publish',
                                                                    'faculties.observe.heads.observe_publish',
                                                                    'faculties.state.')}


def relationships(table: dict) -> dict:
    out = {}
    for name, fields in RELATIONSHIPS.items():
        tensors = [n for n in table if any(n.split('relational.', 1)[1].startswith(p) for p in PREFIX[name])]
        out[name] = dict(zip(_R, fields))
        out[name]['parameters'] = sum(table[n]['parameters'] for n in tensors)
        out[name]['largest_answer_change_when_one_tensor_is_zeroed'] = max(
            (table[n]['answers_changed_when_zeroed'] for n in tensors), default=None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = experiments.checkpoint(args.cache, 'r15', SEED)
    head = {'checkpoint': checkpoint.name, 'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}

    def save(name: str, value: dict) -> None:
        (args.out / name).write_text(json.dumps({**head, **value}, indent=1, sort_keys=True) + '\n')
        print('wrote', name, flush=True)

    tower = tower_of(args.cache)
    parity = revision_parity(args.cache)
    save('FORCED_BRANCH_PARITY.json', {'revision': parity, 'publication': publication_parity(args.cache),
                                       'operations': branch_coverage(parity)})
    save('INFORMATION_FLOW.json', {'apra_accumulation': anchored_dependence(tower),
                                   'revision_information': revision_information(tower),
                                   'evidence_representation': evidence_representation(tower),
                                   'memory_addressing': memory_collisions(),
                                   'training_trajectory_dependence': trajectory_dependence(args.cache)})
    used = participation(args.cache)
    save('GRADIENT_OWNERSHIP.json', used)
    save('ARCHITECTURE_AUDIT.json', {
        'relationships': relationships(used['tensors']),
        'defects': [
            'revision address differs between training and serving (FORCED_BRANCH_PARITY.revision)',
            'publication register input differs between training and serving (FORCED_BRANCH_PARITY.publication)',
            'anchored refinement keeps only the latest observation (INFORMATION_FLOW.apra_accumulation)',
            'the revision never sees evidence (INFORMATION_FLOW.revision_information)',
            'annotations set every trajectory length, source and revision (training_trajectory_dependence)',
            'local refinement and unresolved are served but never trained (FORCED_BRANCH_PARITY.operations)']})


if __name__ == '__main__':
    main()
