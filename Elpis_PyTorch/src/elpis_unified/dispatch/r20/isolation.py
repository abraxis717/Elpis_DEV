"""R20 optimizer isolation: R19's method (controlled examples through the environment's own operations, one AdamW
step with nonzero moments and weight decay; ineligible parameters keep grad None, value, moments and step) over R20's
banks, with cases for the transformation, the persistent objective, delayed and second-operand credit and the count
interpretation."""
from __future__ import annotations

import copy

import torch
from torch.nn import functional as F

from ...native import tasks
from .. import isolation as r19
from ..banks import ACT, OBSERVE, RECALL
from . import tasks as tasks20
from . import train as train20
from .banks import COMBINE, OBJECTIVE_SOURCE, OWNERS
from .env import R20Env

EXPECTED = {'si_only': ('si',), 'observe_only': ('si', 'observe'), 'orient_only': ('si', 'orient'),
            'decide_only': ('si', 'decide'), 'combine_only': ('si', 'decide'), 'act_only': ('si', 'act'),
            'observe_decide': ('si', 'observe', 'decide'), 'orient_observe': ('si', 'observe', 'orient'),
            'mixed_batch': OWNERS, 'accumulation': ('si', 'observe', 'act'), 'delayed_publication': ('si', 'observe'),
            'second_operand': ('si', 'observe'), 'objective_lifetime': ('si', 'observe', 'orient', 'act'),
            'count_interpretation': ('si',)}
WARM_FAMILIES = ('tchain', 'equal', 'assoc', 'register_lookup', 'accum', 'again', 'local', 'overwrite', 'erase',
                 'select', 'compare_prev', 'movedq', 'spell', 'recx', 'three', 'altrel', 'relation', 'counted')


class Probe(r19.Probe):
    def __init__(self, tower, ep, ablate: frozenset = frozenset(), include=None):
        self.tower, self.ep = tower, ep
        self.env = train20.env_of(tower, ep, include=include, ablate=ablate)
        self.controller = tower.relational.r20.controller
        n = self.env.n
        self.state = self.controller.initial(n).to(self.env.dtype).clone()
        self.latch, self.latched = torch.zeros_like(self.state), torch.zeros(n, dtype=torch.bool)
        self.losses = r19.Losses()

    def event(self, rows, op, targets=None, label=None):
        env = self.env
        tokens, valid = env.tokens(rows)
        new, logits, h, hvalid = self.controller(self.state[rows], tokens, valid, self.latch[rows], self.latched[rows])
        self.state = self.state.index_copy(0, rows, new)
        first = ~self.latched[rows]
        self.latch = self.latch.index_copy(0, rows[first], new[first])
        self.latched[rows] = True
        if first.any():
            env.first_state(rows[first], new[first])
        want = op if label is None else label
        if want is not None:
            gold = torch.full((len(rows),), want)
            self.losses.add('operation', F.cross_entropy(logits.masked_fill(~env.legal(rows), -1e9), gold,
                                                         reduction='none'), gold, rows=rows)
        if op is None:
            return
        name = env.ops[op]
        destination = env.destination(name)
        u = None if destination is None else self.controller.destination(destination, h, hvalid)
        env.execute(name, rows, u, targets, torch.ones(len(rows), dtype=torch.bool), self.losses)

    def answers(self, mask, limit: int = 8):
        rows, (one, label) = super().answers(mask, limit)
        label = {**label, 'persist': torch.zeros(len(rows), dtype=torch.bool),
                 'persist_care': torch.ones(len(rows), dtype=torch.bool)}
        return rows, (one, label)

    def inject_record(self, rows) -> None:
        super().inject_record(rows)
        self.env.last_matched[rows] = True                    # a matched record, so nothing reads as unresolved

    def operands(self, rows) -> None:
        """Place two resident records as bound operands without Observe or Decide taking part."""
        env = self.env
        for k in range(2):
            env.slots[rows, k] = env.tables.pages[env.table[rows], k, 24:32].long()
        env.nslot[rows] = 2

    def loss(self) -> torch.Tensor:
        return sum(train20.WEIGHTS[k] * self.losses.mean(k) for k in self.losses.items)


def episodes(seed: int) -> dict:
    out = {f: train20.r19_episode(f, seed, 4, 3, 7) for f in ('tchain', 'assoc', 'local')}
    for index in range(64):                             # a spell episode with a continuation in its first row
        ep = tasks20.spell(tasks.episode_seed(seed, 'train', 20_000 + index), 4, interrupt=0.0, change=0.0, orphan=0.0)
        if all(bool((ep.x[r] == tasks20.MORE).any()) for r in range(4)):
            out['spell'] = ep
            return out
    raise RuntimeError('no spell episode with a continuation')


def case(tower, name: str, eps: dict) -> torch.Tensor:
    chain, local = eps['tchain'], eps['local']
    if name in ('si_only', 'observe_only', 'orient_only', 'decide_only', 'act_only', 'observe_decide',
                'orient_observe', 'mixed_batch'):
        return _r19_case(tower, name, eps)
    if name == 'combine_only':
        probe = Probe(tower, chain)
        rows = probe.queries()[0]
        probe.operands(rows)
        env = probe.env
        x, y = env.slots[rows, 0, 1], env.slots[rows, 1, 1]
        label = {'x': x, 'kx': env.slots[rows, 0, 0], 'y': y, 'ky': env.slots[rows, 1, 0],
                 'r': torch.where(x == y, tasks.YES, tasks.NO)}
        probe.event(rows, COMBINE, (torch.ones(len(rows), dtype=torch.bool), label))
        probe.event(rows, None, label=ACT)
        return probe.loss()
    if name == 'delayed_publication':                    # the first key's publication is credited later
        probe = Probe(tower, chain)
        rows = probe.queries()[0]
        probe.event(rows, OBSERVE, targets=None, label=None)
        probe.event(rows, None, label=ACT)
        return probe.loss()
    if name == 'second_operand':                         # only the second read is supervised
        probe = Probe(tower, chain)
        rows, targets = probe.queries()
        probe.event(rows, OBSERVE, targets=None, label=None)
        probe.event(rows, OBSERVE, targets)
        return probe.loss()
    if name == 'objective_lifetime':
        ep = eps['spell']
        first = [(r, int((ep.x[r] == tasks20.SPELL).nonzero()[0]) + 1) for r in range(ep.rows())]
        later = [(r, int((ep.x[r] == tasks20.MORE).nonzero()[0])) for r in range(ep.rows())]
        include = torch.zeros(ep.x.shape, dtype=torch.bool)
        for r, t in first + later:
            include[r, t] = True
        probe = Probe(tower, ep, include=include)
        T = ep.x.shape[1]
        start = torch.tensor([r * T + t for r, t in first])
        after = torch.tensor([r * T + t for r, t in later])
        keys = ep.goal_key.reshape(-1, *ep.goal_key.shape[2:])[start, 0]
        one = torch.ones(len(start), dtype=torch.bool)
        probe.event(start, OBSERVE, (one, {'key': keys}))
        flat = lambda t, rows: t.reshape(-1)[rows]                                           # noqa: E731
        act = lambda rows, keep: (one, {'y': flat(ep.y, rows).long(), 'compute': flat(ep.compute, rows),  # noqa: E731
                                        'scored': one, 'retain': one, 'question': flat(ep.engage, rows),
                                        'persist': torch.full((len(rows),), keep), 'persist_care': one})
        probe.event(start, ACT, act(start, True))
        probe.event(after, RECALL, (one, {'read_src': torch.full((len(after),), OBJECTIVE_SOURCE)}))
        assert probe.env.resolve()
        probe.event(after, ACT, act(after, False))
        return probe.loss()
    if name == 'count_interpretation':
        banks = tower.relational.r20
        generator = torch.Generator().manual_seed(1)
        bytes_, target = train20.count_batch(generator)
        si = banks['si']
        return F.cross_entropy(si.count_value(si.byte(tower.core.backbone.embed.weight.detach(), bytes_)), target)
    raise KeyError(name)


def _r19_case(tower, name: str, eps: dict) -> torch.Tensor:
    """R19's cases, run through R20's environment (the probe class is replaced)."""
    original = r19.Probe
    r19.Probe = Probe
    try:
        return r19.case(tower, name, eps)
    finally:
        r19.Probe = original


def warm(tower, seed: int, steps: int, *, lr: float = 3e-3, weight_decay: float = 0.01):
    trainer = train20.R20Trainer(tower, seed, lr=lr, weight_decay=weight_decay, rows=4)
    for i in range(steps):
        family = WARM_FAMILIES[i % len(WARM_FAMILIES)]
        trainer.step = i
        trainer.train_step(trainer.batch(family, 3), teacher_rate=1.0 if i % 2 == 0 else 0.5)
    return trainer


def resume(trainer, steps: int = 3) -> dict:
    state = copy.deepcopy(trainer.state())

    def continue_():
        for i in range(steps):
            trainer.train_step(trainer.batch(WARM_FAMILIES[i], 3), teacher_rate=0.5)
            trainer.step += 1
        return r19.snapshot(trainer)
    first = continue_()
    trainer.load(copy.deepcopy(state))
    second = continue_()
    trainer.load(state)
    differ = [n for n in first if not r19.same(first[n], second[n])]
    return {'steps': steps, 'differing_parameters': differ, 'pass': not differ}


def run(tower, seed: int, warm_steps: int = 36) -> dict:
    trainer = warm(tower, seed, warm_steps)
    weights = copy.deepcopy(trainer.banks.state_dict())
    optimizer = copy.deepcopy(trainer.opt.state_dict())

    def restore():
        trainer.banks.load_state_dict(weights)
        trainer.opt.load_state_dict(copy.deepcopy(optimizer))
    frozen = {n: p.detach().clone() for n, p in tower.named_parameters() if not n.startswith('relational.r20.')}
    eps = episodes(seed)
    report = {'seed': seed, 'warm_steps': warm_steps, 'optimizer': 'AdamW', 'weight_decay': 0.01,
              'coverage': r19.coverage(trainer), 'cases': {}}
    decide = tower.relational.r20.cfg.compute == 'decide'
    for name, expected in EXPECTED.items():
        if name == 'combine_only' and not decide:        # R19's compute head: there is no transformation step
            continue
        restore()
        if name == 'accumulation':
            losses = [case(tower, 'observe_only', eps), case(tower, 'act_only', eps)]
        else:
            losses = [case(tower, name, eps)]
        result = r19.check(trainer, losses, tuple(expected))
        present = result.pop('present')
        if name == 'delayed_publication':
            result['key_publication_credited'] = any(n.startswith('observe.key_token.') for n in present)
            result['query_head_credited'] = any(n.startswith(('observe.query.', 'observe.literal.')) for n in present)
            result['pass'] = result['pass'] and result['key_publication_credited'] and not result['query_head_credited']
        if name == 'second_operand':
            result['query_head_credited'] = any(n.startswith('observe.query.') for n in present)
            result['pass'] = result['pass'] and result['query_head_credited']
        if name == 'combine_only':
            result['transformation_credited'] = any(n.startswith('decide.transform.') for n in present)
            result['pass'] = result['pass'] and result['transformation_credited']
        if name == 'objective_lifetime':
            result['objective_encoder_credited'] = any(n.startswith('si.objective.') for n in present)
            result['persist_head_credited'] = any(n.startswith('act.persist.') for n in present)
            result['pass'] = result['pass'] and result['objective_encoder_credited'] and result['persist_head_credited']
        report['cases'][name] = result
    restore()
    report['checkpoint_resume'] = resume(trainer)
    report['frozen_parameters_changed'] = [n for n, p in tower.named_parameters()
                                           if not n.startswith('relational.r20.') and not torch.equal(frozen[n], p)]
    report['pass'] = (all(c['pass'] for c in report['cases'].values()) and report['checkpoint_resume']['pass']
                      and not report['frozen_parameters_changed'])
    return report
