"""Optimizer isolation (R19 section 11): controlled examples in which only some components take part, run through
the environment's own operations, then one AdamW step with nonzero moments and weight decay.

An ineligible parameter must have ``grad is None`` (never a zero tensor) and keep its value, both moments and its
step count bit for bit. The controller bank (``si``) takes part in every example: it produces every destination
representation.
"""
from __future__ import annotations

import copy

import torch
from torch.nn import functional as F

from ..native.engine import Losses
from ..native.tasks import QUERY
from . import train
from .banks import ACT, OBSERVE, OPS, OWNERS, RECALL, REFINE, WRITE

EXPECTED = {'si_only': ('si',), 'observe_only': ('si', 'observe'), 'orient_only': ('si', 'orient'),
            'decide_only': ('si', 'decide'), 'act_only': ('si', 'act'), 'observe_decide': ('si', 'observe', 'decide'),
            'orient_observe': ('si', 'observe', 'orient'), 'mixed_batch': OWNERS, 'accumulation': ('si', 'observe', 'act'),
            'delayed_publication': ('si', 'observe')}
WARM_FAMILIES = ('tchain', 'equal', 'assoc', 'register_lookup', 'accum', 'again', 'local', 'overwrite', 'erase',
                 'select', 'compare_prev', 'movedq')


class Probe:
    """One hand-driven event sequence over an environment: the controller decides (and is supervised), the named
    operation runs on the chosen rows with its labels."""

    def __init__(self, tower, ep, ablate: frozenset = frozenset()):
        self.tower, self.ep = tower, ep
        self.env = train.env_of(tower, ep, ablate=ablate)
        self.controller = tower.relational.r19.controller
        n = self.env.n
        self.state = self.controller.initial(n).to(self.env.dtype).clone()
        self.latch, self.latched = torch.zeros_like(self.state), torch.zeros(n, dtype=torch.bool)
        self.losses = Losses()

    def rows(self, mask: torch.Tensor, limit: int = 8) -> torch.Tensor:
        return mask.reshape(-1).nonzero()[:limit, 0]

    def event(self, rows, op: int | None, targets=None, label: int | None = None):
        """One controller decision at ``rows`` (supervised toward ``label``, default ``op``), then ``op``."""
        env = self.env
        tokens, valid = env.tokens(rows)
        new, logits, h, hvalid = self.controller(self.state[rows], tokens, valid, self.latch[rows], self.latched[rows])
        self.state = self.state.index_copy(0, rows, new)
        first = ~self.latched[rows]
        self.latch = self.latch.index_copy(0, rows[first], new[first])
        self.latched[rows] = True
        want = op if label is None else label
        if want is not None:
            gold = torch.full((len(rows),), want)
            self.losses.add('operation', F.cross_entropy(logits.masked_fill(~env.legal(rows), -1e9), gold,
                                                         reduction='none'), gold, rows=rows)
        if op is None:
            return
        destination = env.destination(OPS[op])
        u = None if destination is None else self.controller.destination(destination, h, hvalid)
        env.execute(OPS[op], rows, u, targets, torch.ones(len(rows), dtype=torch.bool), self.losses)

    # ------------------------------------------------------------------ labels
    def queries(self, limit: int = 8):
        ep = self.ep
        rows = self.rows(ep.mask & (ep.goal_op[..., 0] == QUERY), limit)
        keys = ep.goal_key.reshape(-1, *ep.goal_key.shape[2:])[rows, 0]
        return rows, (torch.ones(len(rows), dtype=torch.bool), {'key': keys})

    def writes(self, limit: int = 8):
        ops = self.ep.ops
        rows = self.rows(ops['write'] & (ops['value'] != 2), limit)
        flat = lambda t: t.reshape(-1)[rows]                                                 # noqa: E731
        return rows, (torch.ones(len(rows), dtype=torch.bool), {'key_src': flat(ops['key']),
                                                               'value_src': flat(ops['value'])})

    def reads(self, limit: int = 8):
        ops = self.ep.ops
        rows = self.rows(ops['read'], limit)
        return rows, (torch.ones(len(rows), dtype=torch.bool), {'read_src': ops['read_key'].reshape(-1)[rows]})

    def answers(self, mask: torch.Tensor, limit: int = 8):
        ep = self.ep
        rows = self.rows(mask, limit)
        flat = lambda t: t.reshape(-1)[rows]                                                 # noqa: E731
        one = torch.ones(len(rows), dtype=torch.bool)
        return rows, (one, {'y': flat(ep.y).long(), 'compute': flat(ep.compute), 'scored': one, 'retain': one,
                            'question': flat(ep.engage)})

    def inject_record(self, rows) -> None:
        """Place a resident page record in the workspace without the Observe bank taking part."""
        env = self.env
        env.record[rows] = env.tables.pages[env.table[rows], 0]
        env.has[rows], env.reads[rows] = True, 1
        env.stats[rows] = torch.tensor([1.0, 1.0, 1.0, 1.0])

    def loss(self) -> torch.Tensor:
        return sum(train.WEIGHTS[k] * self.losses.mean(k) for k in self.losses.items)


def episodes(seed: int) -> dict:
    return {f: train.episode_of(f, seed, 4, 3, 7) for f in ('tchain', 'assoc', 'local')}


def case(tower, name: str, eps: dict) -> torch.Tensor:
    """The loss of one isolation example."""
    chain, assoc, local = eps['tchain'], eps['assoc'], eps['local']
    if name == 'si_only':
        probe = Probe(tower, chain)
        probe.event(probe.queries()[0], None, label=OBSERVE)
        return probe.loss()
    if name == 'observe_only':
        probe = Probe(tower, chain)
        rows, targets = probe.queries()
        probe.event(rows, OBSERVE, targets)
        return probe.loss()
    if name == 'orient_only':
        probe = Probe(tower, assoc)
        rows, targets = probe.writes()
        probe.event(rows, WRITE, targets)
        rows, targets = probe.reads()
        probe.event(rows, RECALL, targets)
        return probe.loss()
    if name == 'decide_only':
        probe = Probe(tower, chain, ablate=frozenset({'record'}))
        rows = probe.queries()[0]
        probe.inject_record(rows)
        probe.event(rows, REFINE)
        probe.event(rows, None, label=ACT)                   # the next decision reads the hypothesis
        return probe.loss()
    if name == 'act_only':
        probe = Probe(tower, local)
        rows, targets = probe.answers(local.mask & ~local.engage)
        probe.event(rows, ACT, targets)
        return probe.loss()
    if name == 'observe_decide':
        probe = Probe(tower, chain)
        rows, targets = probe.queries()
        probe.event(rows, OBSERVE, targets)
        probe.event(rows, REFINE)
        probe.event(rows, None, label=ACT)
        return probe.loss()
    if name == 'orient_observe':
        probe = Probe(tower, assoc)
        rows, targets = probe.writes()
        probe.event(rows, WRITE, targets)
        chain_probe = Probe(tower, chain)
        rows, targets = chain_probe.queries()
        chain_probe.event(rows, OBSERVE, targets)
        return probe.loss() + chain_probe.loss()
    if name == 'mixed_batch':                                # different rows of one batch take different operations
        probe = Probe(tower, chain)
        rows, (match, label) = probe.queries(12)
        a, b, c = rows[:4], rows[4:8], rows[8:12]
        probe.event(a, OBSERVE, (match[:4], {'key': label['key'][:4]}))
        probe.inject_record(b)
        probe.event(b, REFINE)
        probe.event(b, None, label=ACT)
        flat = lambda t: t.reshape(-1)[c]                                                    # noqa: E731
        probe.event(c, ACT, (torch.ones(len(c), dtype=torch.bool),
                             {'y': flat(chain.y).long(), 'compute': flat(chain.compute),
                              'scored': torch.ones(len(c), dtype=torch.bool),
                              'retain': torch.ones(len(c), dtype=torch.bool), 'question': flat(chain.engage)}))
        memory = Probe(tower, assoc)
        rows, targets = memory.writes()
        memory.event(rows, WRITE, targets)
        return probe.loss() + memory.loss()
    if name == 'delayed_publication':                        # the record's credit arrives at a later decision
        probe = Probe(tower, chain)
        rows = probe.queries()[0]
        probe.event(rows, OBSERVE, targets=None, label=None)
        probe.event(rows, None, label=ACT)
        return probe.loss()
    raise KeyError(name)


def snapshot(trainer) -> dict:
    out = {}
    for name, p in trainer.banks.named_parameters():
        state = trainer.opt.state.get(p, {})
        out[name] = (p.detach().clone(), *(None if k not in state else state[k].clone()
                                           for k in ('exp_avg', 'exp_avg_sq', 'step')))
    return out


def same(a, b) -> bool:
    return all((x is None and y is None) or (x is not None and y is not None and torch.equal(x, y))
               for x, y in zip(a, b))


def check(trainer, losses: list, expected: tuple) -> dict:
    """Backward the losses (accumulating), verify gradient presence, step once and verify the ineligible state."""
    banks = trainer.banks
    before = snapshot(trainer)
    trainer.opt.zero_grad(set_to_none=True)
    for loss in losses:
        loss.backward()
    present = {n for n, p in banks.named_parameters() if p.grad is not None}
    owners = sorted({n.split('.')[0] for n in present})
    ineligible = [n for n, _ in banks.named_parameters() if n.split('.')[0] not in expected]
    zero_tensors = [n for n, p in banks.named_parameters() if n in ineligible and p.grad is not None]
    trainer.update()
    after = snapshot(trainer)
    moved = [n for n in ineligible if not same(before[n], after[n])]
    changed = {o: sum(not torch.equal(before[n][0], after[n][0]) for n in present if n.startswith(o + '.'))
               for o in expected}
    return {'expected_owners': list(expected), 'owners_with_gradient': owners,
            'ineligible_parameters': len(ineligible), 'ineligible_with_gradient': zero_tensors,
            'ineligible_state_changed': moved, 'eligible_parameters_changed': changed,
            'present': sorted(present),
            'pass': owners == sorted(expected) and not zero_tensors and not moved and all(changed.values())}


def warm(tower, seed: int, steps: int, *, lr: float = 3e-3, weight_decay: float = 0.01):
    """A trainer whose AdamW moments are nonzero for every parameter the warm families reach."""
    trainer = train.Trainer(tower, seed, lr=lr, weight_decay=weight_decay, rows=4, filler=0.25)
    for i in range(steps):
        family = WARM_FAMILIES[i % len(WARM_FAMILIES)]
        trainer.step = i
        trainer.train_step(trainer.batch(family, 3), teacher_rate=1.0 if i % 2 == 0 else 0.5)
    return trainer


def coverage(trainer) -> dict:
    """Parameters with optimizer state (nonzero moments) after warm-up, per owner."""
    out = {}
    for name, p in trainer.banks.named_parameters():
        owner = name.split('.')[0]
        state = trainer.opt.state.get(p, {})
        nonzero = 'exp_avg' in state and bool(state['exp_avg'].abs().sum() > 0)
        have, total = out.get(owner, (0, 0))
        out[owner] = (have + int(nonzero), total + 1)
    return {o: {'with_moments': a, 'parameters': b} for o, (a, b) in out.items()}


def run(tower, seed: int, warm_steps: int = 24) -> dict:
    """Every isolation case from the same warmed state."""
    trainer = warm(tower, seed, warm_steps)
    weights = copy.deepcopy(trainer.banks.state_dict())
    optimizer = copy.deepcopy(trainer.opt.state_dict())

    def restore():
        trainer.banks.load_state_dict(weights)
        trainer.opt.load_state_dict(copy.deepcopy(optimizer))
    frozen = {n: p.detach().clone() for n, p in tower.named_parameters() if not n.startswith('relational.r19.')}
    eps = episodes(seed)
    report = {'seed': seed, 'warm_steps': warm_steps, 'optimizer': 'AdamW', 'weight_decay': 0.01,
              'coverage': coverage(trainer), 'cases': {}}
    for name, expected in EXPECTED.items():
        restore()
        if name == 'accumulation':
            losses = [case(tower, 'observe_only', eps), case(tower, 'act_only', eps)]
        else:
            losses = [case(tower, name, eps)]
        result = check(trainer, losses, tuple(expected))
        if name == 'delayed_publication':                    # the record encoder is credited, the discrete query not
            result['record_encoder_credited'] = any(n.startswith('observe.record.') for n in result['present'])
            result['query_head_credited'] = any(n.startswith(('observe.query.', 'observe.literal.'))
                                                for n in result['present'])
            result['pass'] = result['pass'] and result['record_encoder_credited'] and not result['query_head_credited']
        del result['present']
        report['cases'][name] = result
    restore()
    report['checkpoint_resume'] = resume(trainer, seed)
    report['frozen_parameters_changed'] = [n for n, p in tower.named_parameters()
                                           if not n.startswith('relational.r19.') and not torch.equal(frozen[n], p)]
    report['pass'] = (all(c['pass'] for c in report['cases'].values()) and report['checkpoint_resume']['pass']
                      and not report['frozen_parameters_changed'])
    return report


def resume(trainer, seed: int, steps: int = 3) -> dict:
    """Continue from a saved state twice; the two continuations must agree bit for bit."""
    state = copy.deepcopy(trainer.state())

    def continue_():
        for i in range(steps):
            trainer.train_step(trainer.batch(WARM_FAMILIES[i], 3), teacher_rate=0.5)
            trainer.step += 1
        return snapshot(trainer)
    first = continue_()
    trainer.load(copy.deepcopy(state))
    second = continue_()
    trainer.load(state)
    differ = [n for n in first if not same(first[n], second[n])]
    return {'steps': steps, 'differing_parameters': differ, 'pass': not differ}
