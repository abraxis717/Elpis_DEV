"""R20B: what the SI controller retains. Linear probes on detached states, state evolution over events, gradient
magnitude reaching earlier states, and one-at-a-time exchanges of a representation between matched questions.

    python -B tools/r20_state.py --arm r19|r20 --seed 40001 --cache DIR --r13 R13 --out FILE

``loop`` is ``executor.run`` in autonomous or teacher-forced mode with hooks (checked equal to it below).
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_experiments as r19                                                 # noqa: E402
from elpis_unified.dispatch import executor, train as train19                 # noqa: E402
from elpis_unified.dispatch.banks import OPS, SLOT                            # noqa: E402
from elpis_unified.dispatch.native_env import RESOLVED                        # noqa: E402
from elpis_unified.dispatch.program import Teacher                            # noqa: E402
from elpis_unified.native import tasks                                        # noqa: E402


def loop(controller, env, *, teacher=None, force: float = 0.0, exchange=None, keep_grad: bool = False,
         losses=None) -> list:
    """Returns per-event records ``(rows, state, choice)``. ``exchange(event_index, rows, previous, latch_in, tokens)``
    may replace the previous state, the objective read or publications of chosen rows."""
    n = env.n
    state = controller.initial(n).to(env.dtype).clone()
    latch = torch.zeros_like(state)
    latched = torch.zeros(n, dtype=torch.bool)
    out = []
    events = torch.zeros(n, dtype=torch.long)
    for _ in range(getattr(env, 'rounds', 4 * env.max_events + 8)):
        rows = env.ready()
        if not len(rows):
            if env.resolve():
                continue
            break
        tokens, valid = env.tokens(rows)
        previous, objective, held = state[rows], latch[rows], latched[rows]
        if exchange is not None:
            previous, objective, tokens, valid = exchange(events[rows], rows, previous, objective, tokens, valid)
        new_state, logits, h, hvalid = controller(previous, tokens, valid, objective, held)
        if keep_grad:
            new_state.retain_grad()
        state = state.index_copy(0, rows, new_state.to(state.dtype))
        first = ~latched[rows]
        if first.any():
            latch = latch.index_copy(0, rows[first], new_state[first].to(latch.dtype))
            latched = latched.index_fill(0, rows[first], True)
            if hasattr(env, 'first_state'):
                env.first_state(rows[first], new_state[first])
        legal = env.legal(rows)
        choice = logits.masked_fill(~legal, float('-inf')).argmax(-1)
        gold = None
        forced = torch.zeros(len(rows), dtype=torch.bool)
        if teacher is not None:
            gold = teacher.next_op(rows, env)
            judged = (gold >= 0) & legal.gather(1, gold.clamp_min(0)[:, None])[:, 0]
            if losses is not None and judged.any():
                losses.append(F.cross_entropy(logits[judged].masked_fill(~legal[judged], -1e9), gold[judged]))
            forced = judged & (torch.rand(len(rows)) < force)
            choice = torch.where(forced, gold, choice)
        out.append({'rows': rows.clone(), 'state': new_state if keep_grad else new_state.detach(), 'choice': choice,
                    'gold': gold, 'event': events[rows].clone(), 'reads': env.reads[rows].clone()})
        events[rows] += 1
        for op in choice.unique().tolist():
            take = (choice == op).nonzero()[:, 0]
            picked = rows[take]
            name = env.ops[op]
            destination = env.destination(name)
            u = None if destination is None else controller.destination(destination, h[take], hvalid[take])
            targets = None
            if teacher is not None:
                targets = teacher.arguments(name, picked, gold[take] == op, env)
            env.execute(name, picked, u, targets, forced[take], None)
        if teacher is not None:
            teacher.advance(rows, choice, env)
    env.close()
    return out


# ------------------------------------------------------------------ model
def load(arm: str, seed: int, cache: Path, r13: Path):
    """``arm``: 'r19', or the file tag of an R20 checkpoint (it carries its own configuration)."""
    if arm == 'r19':
        tower = r19.load(cache, 'base', seed, r13)
        return tower, lambda ep, **kw: train19.env_of(tower, ep, **kw), tower.relational.r19.controller
    import r20_experiments as r20x
    from elpis_unified.dispatch.r20 import train as train20
    tower = r20x.load(cache, arm, seed, r13)
    return tower, lambda ep, **kw: train20.env_of(tower, ep, **kw), tower.relational.r20.controller


def suite_episodes(names, seed: int, rows: int) -> dict:
    import r16_experiments as r16
    suite, split = r19.suite_of('screen')
    full, test = r19.suite_of('full')                        # the deepest chains are only in the full suite
    return {n: r16._first((suite[n](seed, split) if n in suite else full[n](seed, test))[0], rows) for n in names}


def labels(ep, env) -> dict:
    """Per scored transaction: request type, the program's first identity and relation."""
    teacher = Teacher(env, ep)
    B, T = ep.x.shape
    out = {}
    for i in (ep.mask & ep.engage).reshape(-1).nonzero()[:, 0].tolist():
        keys = [teacher.key[i, k] for k in range(teacher.op.shape[1]) if int(teacher.op[i, k]) == OPS.index('observe')]
        if not keys:
            continue
        identity, relation = int(keys[0][0]), int(keys[0][8])
        out[i] = {'objective': ep.family, 'identity': identity,
                  'relation': 'copy' if relation == identity else f'{relation:02x}'}
    return out


PROBE_FAMILIES = ('tchain_d4', 'equal', 'sum', 'larger', 'works', 'lives', 'movedq', 'accum_d3',
                  'r14_register_lookup', 'counted_c6', 'tchain_missing', 'select')


def fit_probe(x: torch.Tensor, y: torch.Tensor, train_mask: torch.Tensor) -> dict:
    classes = int(y.max()) + 1
    w = torch.zeros(classes, x.shape[1], requires_grad=True)
    b = torch.zeros(classes, requires_grad=True)
    mean, std = x[train_mask].mean(0), x[train_mask].std(0).clamp_min(1e-6)
    z = (x - mean) / std
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z[train_mask] @ w.T + b, y[train_mask]) + 1e-2 * w.pow(2).sum() / classes
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        right = ((z @ w.T + b).argmax(-1) == y)[~train_mask]
        majority = torch.bincount(y[train_mask], minlength=classes).argmax()
    return {'accuracy': round(float(right.float().mean()), 4), 'classes': classes,
            'majority': round(float((y[~train_mask] == majority).float().mean()), 4), 'test': int((~train_mask).sum())}


def collect(make_env, controller, episodes: dict) -> list:
    samples = []
    for name, ep in episodes.items():
        with torch.no_grad():
            env = make_env(ep)
            info = labels(ep, env)
            trace = loop(controller, env)
        T = ep.x.shape[1]
        for step, record in enumerate(trace):
            for j, i in enumerate(record['rows'].tolist()):
                if i in info:
                    samples.append({**info[i], 'entry': name, 'row': i // T, 'event': int(record['event'][j]),
                                    'state': record['state'][j], 'op': int(record['choice'][j]),
                                    'reads': min(4, int(record['reads'][j])), 'transaction': (name, i)})
    nxt = {}
    for s in reversed(samples):
        s['next_op'] = nxt.get(s['transaction'], len(OPS))
        nxt[s['transaction']] = s['op']
    return samples


def probes(samples: list) -> dict:
    x = torch.stack([s['state'] for s in samples])
    train_mask = torch.tensor([s['row'] % 2 == 0 for s in samples])
    out = {}
    for name, key in (('objective', 'objective'), ('operand_identity', 'identity'), ('relation', 'relation'),
                      ('current_operation', 'op'), ('progress', 'reads'), ('next_operation', 'next_op')):
        values = sorted({s[key] for s in samples})
        y = torch.tensor([values.index(s[key]) for s in samples])
        out[name] = fit_probe(x, y, train_mask)
        out[name]['first_event'] = fit_probe(x[[s['event'] == 0 for s in samples]],
                                             y[[s['event'] == 0 for s in samples]],
                                             train_mask[[s['event'] == 0 for s in samples]])['accuracy']
    return out


# ------------------------------------------------------------------ evolution over events
def evolution(make_env, controller, seed: int) -> dict:
    episodes = suite_episodes(('tchain_d16', 'counted_c16'), seed, 64)
    states = collections.defaultdict(list)
    identity = collections.defaultdict(list)
    for name, ep in episodes.items():
        env = make_env(ep)
        info = labels(ep, env)
        trace = loop(controller, env)
        first = {}
        for record in trace:
            for j, i in enumerate(record['rows'].tolist()):
                if i not in info:
                    continue
                e = int(record['event'][j]) + 1
                if e == 1:
                    first[i] = record['state'][j]
                if e in (1, 2, 4, 8, 16):
                    previous = states[e, i][-1][1] if states.get((e, i)) else None
                    states[e, i] = states.get((e, i), []) + [(record['state'][j], previous)]
                    identity[e].append((record['state'][j], info[i]['identity'], i // ep.x.shape[1],
                                        float(F.cosine_similarity(record['state'][j], first[i], 0))))
    out = {}
    for e in (1, 2, 4, 8, 16):
        items = identity.get(e, [])
        if len(items) < 8:
            continue
        x = torch.stack([v[0] for v in items])
        normed = F.normalize(x, dim=1)
        sims = normed @ normed.T
        off = ~torch.eye(len(x), dtype=torch.bool)
        sv = torch.linalg.svdvals(x - x.mean(0))
        energy = sv.pow(2)
        ids = sorted({v[1] for v in items})
        y = torch.tensor([ids.index(v[1]) for v in items])
        train_mask = torch.tensor([v[2] % 2 == 0 for v in items])
        out[str(e)] = {'samples': len(x), 'norm': round(float(x.norm(dim=1).mean()), 3),
                       'variance': round(float(x.var(0).sum()), 3),
                       'between_examples_cosine': round(float(sims[off].mean()), 3),
                       'cosine_to_first_event': round(float(sum(v[3] for v in items) / len(items)), 3),
                       'effective_rank': round(float(energy.sum() ** 2 / energy.pow(2).sum()), 2),
                       'first_operand_probe': fit_probe(x, y, train_mask)}
    return out


def gradients(make_env, controller, tower, seed: int) -> dict:
    """Norm of the teacher-forced operation loss gradient reaching the state after each event."""
    episodes = suite_episodes(('tchain_d16',), seed, 16)
    ep = episodes['tchain_d16']
    for p in controller.parameters():
        p.requires_grad_(True)
    env = make_env(ep)
    teacher = Teacher(env, ep)
    losses: list = []
    trace = loop(controller, env, teacher=teacher, force=1.0, keep_grad=True, losses=losses)
    total = torch.stack(losses).mean()
    total.backward()
    by_event = collections.defaultdict(list)
    for record in trace:
        if record['state'].grad is None:
            continue
        for j in range(len(record['rows'])):
            by_event[int(record['event'][j]) + 1].append(float(record['state'].grad[j].norm()))
    for p in controller.parameters():
        p.requires_grad_(False)
        p.grad = None
    return {str(e): round(sum(v) / len(v), 6) for e, v in sorted(by_event.items()) if e in (1, 2, 4, 8, 16)}


# ------------------------------------------------------------------ exchanges
def paired(seed: int) -> list:
    """Matched pairs ``(name, episode_a, episode_b, what differs)`` built from one generator seed."""
    pairs = []
    base = tasks.make('equal', tasks.episode_seed(seed, 'dev', 77), 64, questions=1)

    def variant(ep, edit):
        x = ep.x.clone()
        for r, t in ep.mask.nonzero().tolist():
            edit(x, r, t)
        return dataclasses.replace(ep, x=x)

    def second_operand(x, r, t):
        names = [n for n in tasks.NAMES if n not in (int(x[r, t - 1]), int(x[r, t]))]
        x[r, t] = names[(r * 7 + t) % len(names)]

    def transformation(x, r, t):
        x[r, t - 2] = tasks.SUM

    def first_operand(x, r, t):
        names = [n for n in tasks.NAMES if n not in (int(x[r, t - 1]), int(x[r, t]))]
        x[r, t - 1] = names[(r * 5 + t) % len(names)]
    pairs.append(('second_operand', base, variant(base, second_operand)))
    digits = tasks.make('sum', tasks.episode_seed(seed, 'dev', 78), 64, questions=1)
    pairs.append(('transformation', digits, variant(digits, lambda x, r, t: x.__setitem__((r, t - 2), tasks.LARGER))))
    pairs.append(('first_operand', digits, variant(digits, first_operand)))
    chains = tasks.make('tchain', tasks.episode_seed(seed, 'dev', 79), 64, questions=1, depths=(3,))

    def other_start(x, r, t):
        names = [n for n in tasks.NAMES if n != int(x[r, t])]
        x[r, t] = names[(r * 11 + t) % len(names)]
    pairs.append(('chain_start', chains, variant(chains, other_start)))
    return pairs


def concat(a, b):
    values = {}
    for f in dataclasses.fields(a):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if torch.is_tensor(va) and va.dim() and len(va) == a.rows():
            values[f.name] = torch.cat((va, vb))
        elif isinstance(va, dict):
            values[f.name] = {k: torch.cat((va[k], vb[k])) if torch.is_tensor(va[k]) else va[k] for k in va}
        else:
            values[f.name] = va
    return type(a)(**values)


def outputs(env, ep) -> list:
    """Per scored transaction: (answer, outcome, executed operations)."""
    out = []
    for i in (ep.mask & ep.engage).reshape(-1).nonzero()[:, 0].tolist():
        out.append((int(env.answer[i]), int(env.outcome[i]), tuple(o for o in env.ops_log[i].tolist() if o >= 0),
                    tuple(env.keys_log[i, :int(env.reads[i])].flatten().tolist())))
    return out


def exchanges(make_env, controller, seed: int) -> dict:
    """Exchange one representation between the two members of each pair from the first decision after the request is
    read, then measure whether each transaction follows its own or its partner's behaviour."""
    kinds = ('none', 'state', 'latch', 'observe_publication', 'decide_publication', 'orient_publication', 'slots',
             'state_and_latch')
    out = {}
    for name, a, b in paired(seed):
        ep = concat(a, b)
        B, T = a.x.shape
        with torch.no_grad():
            env = make_env(ep)
            loop(controller, env)
        own = outputs(env, ep)
        half = len(own) // 2
        differs = [own[k] != own[k + half] for k in range(half)]
        results = {}
        for kind in kinds:
            def exchange(event, rows, previous, objective, tokens, valid, kind=kind):
                if kind == 'none':
                    return previous, objective, tokens, valid
                index = {int(r): j for j, r in enumerate(rows.tolist())}
                swap = []
                for j, r in enumerate(rows.tolist()):
                    partner = (r + B * T) % (2 * B * T)
                    if partner in index and int(event[j]) >= 1 and index[partner] > j:
                        swap.append((j, index[partner]))
                if not swap:
                    return previous, objective, tokens, valid
                order = torch.arange(len(rows))
                for i, j in swap:
                    order[i], order[j] = j, i
                if kind in ('state', 'state_and_latch'):
                    previous = previous[order]
                if kind in ('latch', 'state_and_latch'):
                    objective = objective[order]
                slots = {'observe_publication': ('record', 'previous'), 'orient_publication': ('recall',),
                         'decide_publication': ('hypothesis', 'operand0', 'operand1', 'operand2', 'operand3'),
                         'slots': ('operand0', 'operand1', 'operand2', 'operand3')}.get(kind, ())
                if slots:
                    at = [SLOT[s] for s in slots]
                    tokens, valid = tokens.clone(), valid.clone()
                    tokens[:, at], valid[:, at] = tokens[order][:, at], valid[order][:, at]
                return previous, objective, tokens, valid
            with torch.no_grad():
                env = make_env(ep)
                loop(controller, env, exchange=exchange)
            got = outputs(env, ep)
            follow_own = follow_donor = other = 0
            for k in range(2 * half):
                partner = (k + half) % (2 * half)
                if not differs[k % half]:
                    continue
                if got[k] == own[k]:
                    follow_own += 1
                elif got[k][0] == own[partner][0]:
                    follow_donor += 1
                else:
                    other += 1
            total = max(1, follow_own + follow_donor + other)
            results[kind] = {'own': round(follow_own / total, 3), 'donor_answer': round(follow_donor / total, 3),
                             'neither': round(other / total, 3), 'transactions': total}
        out[name] = results
    return out


def check_loop(make_env, controller, seed: int) -> bool:
    ep = suite_episodes(('accum_d3',), seed, 16)['accum_d3']
    with torch.no_grad():
        a = make_env(ep)
        executor.run(controller, a)
        b = make_env(ep)
        loop(controller, b)
    return bool(torch.equal(a.answer, b.answer) and torch.equal(a.ops_log, b.ops_log))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--arm', default='r19')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    tower, make_env, controller = load(a.arm, a.seed, a.cache, a.r13)
    assert check_loop(make_env, controller, a.seed), 'the analysis loop differs from the executor'
    episodes = suite_episodes(PROBE_FAMILIES, a.seed, 64)
    out = {'arm': a.arm, 'seed': a.seed, 'probes': probes(collect(make_env, controller, episodes)),
           'exchanges': exchanges(make_env, controller, a.seed)}
    with torch.no_grad():
        out['evolution'] = evolution(make_env, controller, a.seed)
    out['gradient_norm_by_event'] = gradients(make_env, controller, tower, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v['accuracy'], v['majority']) for k, v in out['probes'].items()}))
    for name, rows in out['exchanges'].items():
        print(name, {k: (v['own'], v['donor_answer']) for k, v in rows.items()})
    _ = RESOLVED
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
