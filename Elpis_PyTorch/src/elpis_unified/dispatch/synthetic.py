"""Stage A: the reference toy (``elpis_si_toy.py``, SHA-256 231a3e84...9a248) as an environment of the repository's
controller and event executor. The task, operators, teacher and evaluation are the reference's; the controller, the
dispatch loop and the bank routing are the repository's.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import R19Config
from .controller import Controller
from . import executor

OPS = ('read', 'recall', 'refine', 'act', 'miss')
READ, RECALL, REFINE, ACT, MISS = range(5)
DESTINATION = {'read': 'observe', 'recall': 'orient', 'refine': 'decide', 'act': 'act', 'miss': None}
DESTINATIONS = ('observe', 'orient', 'decide', 'act')
BANK = {'observe': 'observe', 'orient': 'orient', 'decide': 'decide', 'act': 'act'}
START, RECALLED, FOUND, UPDATED, ABSENT = range(5)
SLOTS = 5                                        # event, request, found flag, recalled flag, updated flag
ANSWER_NONE, ANSWER_MISSING = -2, -1             # exhaustion, explicit unresolved


class Frozen:
    """The reference's native operators; no learnable weights."""

    @staticmethod
    def harp(table, key):
        return table[torch.arange(len(key)), key]

    @staticmethod
    def ersa(registers, slot):
        return registers.gather(1, slot[:, None]).flatten()

    @staticmethod
    def apra(acc, value, op):
        return torch.where(op.bool(), acc ^ value, (acc + value) % 256)

    @staticmethod
    def decode(acc, literal, source):
        return torch.where(source.bool(), literal, acc)


class SyntheticTower(nn.Module):
    """``si``: the controller and the stimulus encoders; one bank per destination (argument heads)."""

    def __init__(self, cfg: R19Config):
        super().__init__()
        d = cfg.width
        self.cfg = cfg
        self.si = nn.ModuleDict({'controller': Controller(cfg, SLOTS, OPS, DESTINATIONS),
                                 'event': nn.Embedding(5, d), 'request': nn.Linear(4, d), 'flag': nn.Embedding(2, d)})
        self.observe = nn.Linear(d, 2)
        self.orient = nn.Linear(d, 2)
        self.decide = nn.Linear(d, 2)
        self.act = nn.Linear(d, 2)

    @property
    def controller(self) -> Controller:
        return self.si['controller']


def make(n: int, depth: int, offset: int = 0, mixed: bool = False, generator: torch.Generator | None = None):
    """The reference's episode generator (request fields: use register, register index, XOR vs ADD, direct byte)."""
    g = generator
    req = torch.randint(2, (n, 4), generator=g)
    req[:, 3] = (torch.rand(n, generator=g) < .12) if mixed else False
    length = torch.randint(1, depth + 1, (n,), generator=g) if mixed else torch.full((n,), depth)
    missing = torch.rand(n, generator=g) < (.15 if mixed else 0)
    keys = torch.rand(n, 96, generator=g).argsort(1)[:, :depth + 2] + offset
    table = torch.full((n, 256, 3), -1, dtype=torch.long)
    reg = keys[:, -2:].clone()
    row = torch.arange(n)
    reg[row, req[:, 1]] = keys[:, 0]
    literal = torch.randint(256, (n,), generator=g)
    initial = torch.where(req[:, 0].bool(), keys[:, -1], keys[:, 0])
    target = torch.zeros(n, dtype=torch.long)
    for j in range(depth):
        v = torch.randint(256, (n,), generator=g)
        last = length == j + 1
        use = (length > j) & ~(last & missing)
        table[row[use], keys[use, j]] = torch.stack([keys[:, j + 1], v, last.long()], 1)[use]
        result = torch.where(req[:, 2].bool(), target ^ v, (target + v) % 256)   # scoring only
        target = torch.where(use, result, target)
    target[missing] = -1
    target = torch.where(req[:, 3].bool(), literal, target)
    return (req, table, reg, initial, literal), target


class Env:
    ops = OPS
    max_events = 36

    def __init__(self, tower: SyntheticTower, inputs: tuple):
        self.tower = tower
        req, self.table, self.reg, self.initial, self.literal = inputs
        self.req = req
        n = self.n = len(req)
        self.dtype = tower.controller.state0.dtype
        self.key = self.initial.clone()
        self.ev = torch.full((n,), START)
        self.acc, self.last, self.value, self.present = torch.zeros(4, n, dtype=torch.long)
        self.answer = torch.full((n,), ANSWER_NONE)
        self.events = torch.zeros(n, dtype=torch.long)

    def ready(self) -> torch.Tensor:
        return ((self.answer == ANSWER_NONE) & (self.events < self.max_events)).nonzero()[:, 0]

    def resolve(self) -> bool:
        return False

    def destination(self, op: str):
        return DESTINATION[op]

    def tokens(self, rows: torch.Tensor) -> tuple:
        si = self.tower.si
        e = self.ev[rows]
        visible = self.req[rows] * (e == START)[:, None]
        x = torch.stack([si['event'](e), si['request'](visible.float()), si['flag'](self.last[rows]),
                         si['flag'](self.present[rows]), si['flag'](self.last[rows])], 1)
        valid = torch.stack([torch.ones_like(e, dtype=torch.bool), e == START, e == FOUND, e == RECALLED,
                             e == UPDATED], 1)
        return x, valid

    def legal(self, rows: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(rows), len(OPS), dtype=torch.bool)

    def execute(self, op: str, rows: torch.Tensor, u, targets, forced: torch.Tensor, losses) -> None:
        self.events[rows] += 1
        if op == 'miss':
            self.answer[rows] = ANSWER_MISSING
            return
        scores = getattr(self.tower, DESTINATION[op])(u)
        arg = scores.argmax(1)
        if targets is not None:
            match, labels = targets
            if losses is not None and match.any():
                losses.add(f'{DESTINATION[op]}_argument', F.cross_entropy(scores[match], labels[match],
                                                                          reduction='none'), rows=rows[match])
            arg = torch.where(forced & match, labels, arg)
        if op == 'recall':
            self.key[rows] = Frozen.ersa(self.reg[rows], arg)
            self.present[rows], self.ev[rows] = 1, RECALLED
        elif op == 'read':
            addr = torch.where(arg.bool(), self.key[rows], self.initial[rows])
            nxt, v, end = Frozen.harp(self.table[rows], addr).unbind(1)
            ok = v >= 0
            self.key[rows], self.value[rows], self.last[rows] = nxt.clamp_min(0), v.clamp_min(0), end.clamp_min(0)
            self.present[rows] = 1
            self.ev[rows] = torch.where(ok, FOUND, ABSENT)
        elif op == 'refine':
            self.acc[rows] = Frozen.apra(self.acc[rows], self.value[rows], arg)
            self.ev[rows] = UPDATED
        elif op == 'act':
            self.answer[rows] = Frozen.decode(self.acc[rows], self.literal[rows], arg)

    def close(self) -> None:
        pass


class Teacher:
    """Labels only; the executor never imposes this sequence on an autonomous run."""

    def next_op(self, rows: torch.Tensor, env: Env) -> torch.Tensor:
        ev, req, last = env.ev[rows], env.req[rows], env.last[rows]
        return torch.where(ev == START, torch.where(req[:, 3].bool(), ACT, req[:, 0]),
                           torch.where(ev == ABSENT, MISS, torch.where(ev == FOUND, REFINE,
                                       torch.where((ev == UPDATED) & last.bool(), ACT, READ))))

    def category(self, rows: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
        return gold

    def arguments(self, op: str, rows: torch.Tensor, match: torch.Tensor, env: Env):
        req = env.req[rows]
        labels = {'read': env.present[rows], 'recall': req[:, 1], 'refine': req[:, 2], 'act': req[:, 3]}.get(op)
        return None if labels is None else (match, labels)

    def advance(self, rows, choice, env) -> None:
        pass


def train(cfg: R19Config, seed: int, steps: int = 400, batch: int = 48, lr: float = .003, depth: int = 4,
          log=None) -> SyntheticTower:
    from ..native.engine import Losses
    torch.manual_seed(seed)
    tower = SyntheticTower(cfg)
    opt = torch.optim.AdamW(tower.parameters(), lr=lr)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        inputs = make(batch, depth, mixed=True)[0]
        losses = Losses()
        run(tower, inputs, teacher=Teacher(), force_ops=1.0, losses=losses)
        total = sum(losses.mean(k) for k in losses.items)
        total.backward()
        nn.utils.clip_grad_norm_(tower.parameters(), 1.)
        opt.step()
        if log is not None and (i + 1) % 100 == 0:
            log('step', i + 1, 'loss', round(float(total.detach()), 5))
    return tower


def run(tower: SyntheticTower, inputs: tuple, *, teacher=None, force_ops: float = 0.0, losses=None,
        trace=None, state_ablation: str | None = None):
    env = Env(tower, inputs)
    executor.run(tower.controller, env, teacher=teacher, force_ops=force_ops, losses=losses, trace=trace,
                 state_ablation=state_ablation)
    return env


def evaluate(tower: SyntheticTower, seed: int = 101, n: int = 512) -> dict:
    """The reference's evaluation: held-out addresses (offset 128), depths mixed, 1, 4, 8, 16 and a state reset."""
    tower.eval()
    torch.manual_seed(seed)
    out = {}
    with torch.no_grad():
        for d in (0, 1, 4, 8, 16):
            inputs, target = make(n, d or 4, offset=128, mixed=(d == 0))
            env = run(tower, inputs)
            reset = run(tower, inputs, state_ablation='reset')
            out['mixed' if d == 0 else f'depth_{d}'] = {
                'exact': int((env.answer == target).sum()), 'reset': int((reset.answer == target).sum()), 'n': n,
                'exhausted': int((env.answer == ANSWER_NONE).sum())}
    return out
