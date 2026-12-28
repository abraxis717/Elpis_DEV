"""The R20 parameter banks (``tower.relational.r20``). R19's module names are kept, so R19 weights load into them
(``warm_start``); every new path starts at zero, so a warm-started bank begins as R19.

``si``       controller over R19's 16 publications and R20's 5, objective and count-interpretation encoders
``observe``  exact-identity pointer keys, conditioned second segment, conditioned successive reads, key tokens
``orient``   ERSA sources, plus the persistent objective as a read source
``decide``   APRA refinement as before, plus the transformation step: operand pointers -> APRA -> result byte
``act``      copies a visible byte (now including the transformation result and objective bytes); keeps objectives
"""
from __future__ import annotations

import torch
from torch import nn

from ...config import DIM
from ...tower import seeded
from ..banks import (C, CANDIDATES, DESTINATION, DESTINATIONS, KEY_SOURCES, OPS, PHI, PUBLISHER, READ_SOURCES,
                     RESOURCES, RELATIONS, SLOTS, STATUSES, VALUE_SOURCES, Z_PROJ, H_PROJ, Bytes)
from ..controller import Controller, GRUController
from .config import R20Config

OWNERS = ('si', 'observe', 'orient', 'decide', 'act')
OPS20 = OPS + ('combine',)
COMBINE = len(OPS)
DESTINATION20 = {**DESTINATION, 'combine': 'decide'}
SLOTS20 = SLOTS + ('first_key', 'last_key', 'result', 'unresolved', 'objective')
SLOT20 = {name: i for i, name in enumerate(SLOTS20)}
PUBLISHER20 = {**PUBLISHER, 'first_key': 'observe', 'last_key': 'observe', 'unresolved': 'observe',
               'result': 'decide', 'objective': 'si'}
CANDIDATES20 = CANDIDATES + ('result', 'okey', 'o1', 'o2', 'o3')
C20 = len(CANDIDATES20)
RESULT = CANDIDATES20.index('result')
OKEY = CANDIDATES20.index('okey')
READ_SOURCES20 = READ_SOURCES + ('objective',)
OBJECTIVE_SOURCE = len(READ_SOURCES)
# exact identity features appended to R19's eight first-byte ones (see env.features)
EXTRA_PHI = 33
PHI20 = PHI + EXTRA_PHI
REL2 = 16                                  # additional exact relations between publications
COUNT = 16                                 # count-progress relations of the four window bytes
COUNTS_MAX = 16
KEYTOKEN = 8                               # flags of a key token
PAIR = 8


def zero_(layer: nn.Module) -> nn.Module:
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
    return layer


class SIBank(nn.Module):
    def __init__(self, cfg: R20Config):
        super().__init__()
        w, b = cfg.width, cfg.byte
        self.controller = (Controller if cfg.controller == 'attention' else GRUController)(cfg, len(SLOTS20), OPS20,
                                                                                          DESTINATIONS)
        self.byte = Bytes(b)
        self.window = nn.Linear(b + 1, w)
        self.orientation = nn.Linear(DIM, w)
        self.resources = nn.Linear(RESOURCES, w)
        self.count_code = nn.Embedding(cfg.max_reads + 1, b)
        self.relations = nn.Linear(RELATIONS, w)
        self.relations2 = zero_(nn.Linear(REL2, w))
        self.count_value = nn.Linear(b, COUNTS_MAX + 1)          # the count a byte states (0: none)
        self.count_features = zero_(nn.Linear(COUNT, w))
        self.objective = nn.Linear(w + 2 * b + 6, w)


class ObserveBank(nn.Module):
    def __init__(self, cfg: R20Config):
        super().__init__()
        w, b, k = cfg.width, cfg.byte, cfg.keys
        self.byte = Bytes(b)
        self.record = nn.Sequential(nn.Linear(8 * b + 4, cfg.bank), nn.GELU(), nn.Linear(cfg.bank, w))
        self.status = nn.Linear(w, STATUSES)
        self.query = nn.Linear(w, 2 * k)
        self.keys = nn.Parameter(torch.randn(C20, k))
        self.phi = nn.Linear(PHI20, k)
        self.literal = nn.Linear(w, 2 * 256)
        if cfg.construction == 'conditioned':                    # second-segment query given the first
            self.condition = zero_(nn.Linear(b + PHI20, k))
            self.condition_literal = zero_(nn.Linear(b + PHI20, 256))
        if cfg.reads == 'conditioned':                           # successive reads see the earlier keys
            self.previous = zero_(nn.Linear(3 * (2 * b + KEYTOKEN), w))
        if cfg.pairs == 'joint':
            self.pair_a = nn.Linear(k, PAIR, bias=False)
            self.pair_b = zero_(nn.Linear(k, PAIR, bias=False))
            self.pair_literal_a = nn.Embedding(256, PAIR)
            self.pair_literal_b = zero_(nn.Embedding(256, PAIR))
        self.key_token = nn.Linear(2 * b + KEYTOKEN, w)


class OrientBank(nn.Module):
    def __init__(self, cfg: R20Config):
        super().__init__()
        w, b = cfg.width, cfg.byte
        self.byte = Bytes(b)
        self.recall = nn.Linear(b + 1, w)
        self.key = nn.Linear(w, len(KEY_SOURCES))
        self.value = nn.Linear(w, len(VALUE_SOURCES))
        self.read = nn.Linear(w, len(READ_SOURCES20))


class DecideBank(nn.Module):
    def __init__(self, cfg: R20Config):
        super().__init__()
        w, b, k = cfg.width, cfg.byte, cfg.keys
        self.byte = Bytes(b)
        self.record = nn.Linear(8 * b + 2, w)
        self.z = nn.Linear(DIM, Z_PROJ, bias=False)
        self.hypothesis = nn.Linear(3 * DIM, w)
        self.operand = nn.Linear(2 * b + 1, w)
        self.evidence = nn.Linear(2 * w, DIM)
        self.gates = nn.Linear(2 * w + Z_PROJ, 2)
        self.result = nn.Linear(b + 5, w)
        if cfg.compute == 'decide':                              # the transformation step, through APRA
            h = cfg.transform
            self.x_query = nn.Linear(w, k)
            self.y_query = nn.Linear(w, k)
            self.keys = nn.Parameter(torch.randn(C20, k))
            self.phi = nn.Linear(PHI20, k)
            self.transform = nn.Sequential(nn.Linear(4 * b + 4 + w, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
            self.evidence2 = nn.Linear(h, DIM)
            self.anchor = nn.Parameter(torch.randn(DIM) * 0.5)   # APRA's input state for transformations
            self.interpret = nn.Sequential(nn.Linear(DIM, 64), nn.GELU(), nn.Linear(64, DIM))


class ActBank(nn.Module):
    def __init__(self, cfg: R20Config):
        super().__init__()
        w, b, k = cfg.width, cfg.byte, cfg.keys
        self.byte = Bytes(b)
        self.commit = nn.Linear(b + 1, w)
        self.query = nn.Linear(w, k)
        self.keys = nn.Parameter(torch.randn(C20, k))
        self.phi = nn.Linear(PHI20, k)
        self.retain = nn.Linear(w, 1)
        self.persist = nn.Linear(w, 1)                           # keep the objective for a later byte
        if cfg.compute == 'act':                                 # R19's compute head
            self.z = nn.Linear(DIM, Z_PROJ, bias=False)
            self.h = nn.Linear(DIM, H_PROJ, bias=False)
            self.computed = nn.Linear(w, 1)
            inputs = 4 * 2 * b + 4 + 6 * 2 + 4 * b + 4 * 4 + Z_PROJ + H_PROJ + w + RELATIONS
            hidden = 4 * cfg.bank
            self.compute = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                         nn.Linear(hidden, DIM))
        if cfg.lookahead:                                        # built last: other initial values are unchanged
            self.ahead = zero_(nn.Linear(b, 1, bias=False))


class R20Banks(nn.ModuleDict):
    def __init__(self, cfg: R20Config):
        super().__init__({'si': SIBank(cfg), 'observe': ObserveBank(cfg), 'orient': OrientBank(cfg),
                          'decide': DecideBank(cfg), 'act': ActBank(cfg)})
        self.cfg = cfg

    @property
    def controller(self):
        return self['si'].controller


def attach(tower, cfg: R20Config = R20Config(), *, seed: int | None = None) -> R20Banks:
    """Build the R20 banks under ``tower.relational.r20`` from their own seeded stream. R19 is untouched."""
    if tower.relational is None:
        raise ValueError('R20 needs the relational substrate container')
    with seeded(tower.config.seed if seed is None else seed, 'relational-r20'):
        banks = R20Banks(cfg)
    tower.relational.r20 = banks.to(tower.device, tower.dtype)
    tower.authority.capture()
    return tower.relational.r20


def _expand(new: torch.Tensor, old: torch.Tensor, *, dim: int, at: list, fill: float = 0.0) -> torch.Tensor:
    """``old`` placed at indices ``at`` of ``new`` along ``dim``; the other rows become ``fill``."""
    out = torch.full_like(new, fill)
    index = torch.tensor(at)
    out.index_copy_(dim, index, old.to(out.dtype))
    return out


def warm_start(banks: R20Banks, r19_state: dict) -> dict:
    """Load R19 bank weights into the R20 banks. New inputs, outputs and candidates start neutral (zero weights;
    new operation and read source start with a negative bias), so the start behaves like R19 wherever R20 adds no
    publication. Returns what was copied, expanded and left at initialization."""
    cfg = banks.cfg
    own = banks.state_dict()
    report = {'copied': 0, 'expanded': [], 'new': []}
    with torch.no_grad():
        for name, value in own.items():
            old = r19_state.get(name)
            if old is None:
                report['new'].append(name)
                continue
            if old.shape == value.shape:
                own[name].copy_(old)
                report['copied'] += 1
                continue
            report['expanded'].append(name)
            if name.endswith('controller.roles'):
                slots = len(SLOTS)
                at = [0] + [1 + i for i in range(slots)] + ([value.shape[0] - 1] if cfg.latch else [])
                expanded = value.clone()
                expanded.index_copy_(0, torch.tensor(at), old)
                own[name].copy_(expanded)
            elif name.endswith('controller.op_head.weight'):
                own[name].copy_(_expand(value, old, dim=0, at=list(range(len(OPS)))))
            elif name.endswith('controller.op_head.bias'):
                own[name].copy_(_expand(value, old, dim=0, at=list(range(len(OPS))), fill=-10.0))
            elif name == 'orient.read.weight':
                own[name].copy_(_expand(value, old, dim=0, at=list(range(len(READ_SOURCES)))))
            elif name == 'orient.read.bias':
                own[name].copy_(_expand(value, old, dim=0, at=list(range(len(READ_SOURCES))), fill=-10.0))
            elif name.endswith('.keys'):
                own[name].copy_(_expand(value, old, dim=0, at=list(range(C))))
            elif name.endswith('phi.weight'):
                own[name].copy_(_expand(value, old, dim=1, at=list(range(PHI))))
            elif name.startswith('si.controller.inputs.weight'):       # the GRU control: inputs are per slot
                out = torch.zeros_like(value)
                w = cfg.width + 1
                n_old = len(SLOTS) + int(cfg.latch)
                for i in range(n_old):
                    j = i if i < len(SLOTS) else len(SLOTS20)
                    out[:, j * w:(j + 1) * w] = old[:, i * w:(i + 1) * w]
                own[name].copy_(out)
            else:
                raise ValueError(f'no warm start rule for {name}: {tuple(old.shape)} -> {tuple(value.shape)}')
    banks.load_state_dict(own)
    report['unused_r19'] = sorted(set(r19_state) - set(own))
    return report


def owner_of(name: str) -> str:
    owner = name.split('.', 1)[0]
    if owner not in OWNERS:
        raise ValueError(f'unowned R20 parameter {name}')
    return owner


def ownership(banks: R20Banks) -> dict:
    seen, out = {}, {o: 0 for o in OWNERS}
    for name, p in banks.named_parameters(remove_duplicate=False):
        if id(p) in seen:
            raise ValueError(f'parameter shared: {seen[id(p)]} and {name}')
        seen[id(p)] = name
        out[owner_of(name)] += p.numel()
    return out


# the added capabilities' parameters, by name prefix (for the parameter audit)
RELATIONAL = ('si.relations2', 'si.count_value', 'si.count_features', 'si.objective', 'observe.condition',
              'observe.condition_literal', 'observe.previous', 'observe.pair_a', 'observe.pair_b',
              'observe.pair_literal_a', 'observe.pair_literal_b',
              'observe.key_token', 'decide.result', 'decide.x_query', 'decide.y_query',
              'decide.keys', 'decide.phi', 'decide.transform', 'decide.evidence2', 'decide.anchor',
              'decide.interpret', 'act.persist')


def relational_parameters(banks: R20Banks) -> int:
    return sum(p.numel() for n, p in banks.named_parameters()
               if any(n == k or n.startswith(k + '.') for k in RELATIONAL))
