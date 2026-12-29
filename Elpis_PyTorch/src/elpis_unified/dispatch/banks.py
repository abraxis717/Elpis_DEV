"""The R19 parameter banks over the frozen Elpis components (R19 section 8).

``si``       the controller and the encoders of the external stimulus and of resources (persistently trainable)
``observe``  SI intent -> HARP query (pointer over visible byte segments, or literal bytes); HARP record -> token
``orient``   SI intent -> ERSA operand sources (write, erase, read); ERSA read -> token
``decide``   SI intent and record -> APRA evidence and gates; APRA state and working operands -> tokens
``act``      SI intent -> Decode input (copy a visible byte or compute); previous commitment -> token

No module is shared between banks, so ``named_parameters`` names each parameter's one owner: ``r19.<owner>.``.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..config import DIM
from ..tower import seeded
from .config import R19Config
from .controller import Controller, GRUController

OWNERS = ('si', 'observe', 'orient', 'decide', 'act')
OPS = ('act', 'observe', 'recall', 'write', 'erase', 'bind', 'refine', 'revise', 'miss')
ACT, OBSERVE, RECALL, WRITE, ERASE, BIND, REFINE, REVISE, MISS = range(9)
DESTINATIONS = ('observe', 'orient', 'decide', 'act')
DESTINATION = {'act': 'act', 'observe': 'observe', 'recall': 'orient', 'write': 'orient', 'erase': 'orient',
               'bind': None, 'refine': 'decide', 'revise': 'decide', 'miss': None}
# publication slots, in token order
SLOTS = ('window0', 'window1', 'window2', 'window3', 'orientation', 'commit', 'recall', 'record', 'previous',
         'hypothesis', 'operand0', 'operand1', 'operand2', 'operand3', 'resources', 'relations')
SLOT = {name: i for i, name in enumerate(SLOTS)}
PUBLISHER = {'window0': 'si', 'window1': 'si', 'window2': 'si', 'window3': 'si', 'orientation': 'si',
             'commit': 'act', 'recall': 'orient', 'record': 'observe', 'previous': 'observe', 'hypothesis': 'decide',
             'operand0': 'decide', 'operand1': 'decide', 'operand2': 'decide', 'operand3': 'decide',
             'resources': 'si', 'relations': 'si'}
CANDIDATES = ('w0', 'w1', 'w2', 'w3', 'w23', 'w123', 'recall', 'commit', 'v0', 'v1', 'v2', 'v3', 'v4', 'v5',
              'v6', 'v7', 'vt', 'pv0', 'pv1', 's0', 's1', 's2', 's3', 's0t', 's1t', 's2t', 's3t',
              'direct')                                          # by provenance; 'direct': the R13 path's byte
C = len(CANDIDATES)
DIRECT = CANDIDATES.index('direct')
PHI = 8                                          # exact identity features of a candidate
# ERSA operand sources (the frozen bank's own contract) plus the session's previous committed answer
KEY_SOURCES = ('cur', 'prev', 'back2', 'const0', 'const1')
VALUE_SOURCES = ('cur', 'prev', 'retrieved')
READ_SOURCES = (*KEY_SOURCES, 'commit')
STATUSES = 7
RESOURCES = 32
RELATIONS = 18
Z_PROJ, H_PROJ = 16, 32


class Bytes(nn.Module):
    """A bank's own projection of the frozen byte embeddings."""

    augment: torch.Tensor | None = None          # training only: a replacement table with identity rows redrawn

    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(DIM, width, bias=False)

    def forward(self, emb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.proj((emb if self.augment is None else self.augment)[ids]) * (ids > 0)[..., None]


class SIBank(nn.Module):
    def __init__(self, cfg: R19Config):
        super().__init__()
        w, b = cfg.width, cfg.byte
        self.controller = (Controller if cfg.controller == 'attention' else GRUController)(cfg, len(SLOTS), OPS,
                                                                                          DESTINATIONS)
        self.byte = Bytes(b)
        self.window = nn.Linear(b + 1, w)
        self.orientation = nn.Linear(DIM, w)
        self.resources = nn.Linear(RESOURCES, w)
        self.count_code = nn.Embedding(cfg.max_reads + 1, b)
        self.relations = nn.Linear(RELATIONS, w)


class ObserveBank(nn.Module):
    def __init__(self, cfg: R19Config):
        super().__init__()
        w, b, k = cfg.width, cfg.byte, cfg.keys
        self.byte = Bytes(b)
        self.record = nn.Sequential(nn.Linear(8 * b + 4, cfg.bank), nn.GELU(), nn.Linear(cfg.bank, w))
        self.status = nn.Linear(w, STATUSES)
        self.query = nn.Linear(w, 2 * k)
        self.keys = nn.Parameter(torch.randn(C, k))          # one key per candidate provenance, no byte content
        self.phi = nn.Linear(PHI, k)                         # exact equalities (identity-free), not content
        self.literal = nn.Linear(w, 2 * 256)


class OrientBank(nn.Module):
    def __init__(self, cfg: R19Config):
        super().__init__()
        w, b = cfg.width, cfg.byte
        self.byte = Bytes(b)
        self.recall = nn.Linear(b + 1, w)
        self.key = nn.Linear(w, len(KEY_SOURCES))
        self.value = nn.Linear(w, len(VALUE_SOURCES))
        self.read = nn.Linear(w, len(READ_SOURCES))


class DecideBank(nn.Module):
    def __init__(self, cfg: R19Config):
        super().__init__()
        w, b = cfg.width, cfg.byte
        self.byte = Bytes(b)
        self.record = nn.Linear(8 * b + 2, w)                # Decide reads record bytes itself
        self.z = nn.Linear(DIM, Z_PROJ, bias=False)
        self.hypothesis = nn.Linear(3 * DIM, w)
        self.operand = nn.Linear(2 * b + 1, w)
        self.evidence = nn.Linear(2 * w, DIM)
        self.gates = nn.Linear(2 * w + Z_PROJ, 2)


class ActBank(nn.Module):
    def __init__(self, cfg: R19Config):
        super().__init__()
        w, b, k = cfg.width, cfg.byte, cfg.keys
        self.byte = Bytes(b)
        self.commit = nn.Linear(b + 1, w)
        self.query = nn.Linear(w, k)
        self.keys = nn.Parameter(torch.randn(C, k))
        self.phi = nn.Linear(PHI, k)
        self.computed = nn.Linear(w, 1)
        self.retain = nn.Linear(w, 1)                        # keep this commitment in the session register
        self.z = nn.Linear(DIM, Z_PROJ, bias=False)
        self.h = nn.Linear(DIM, H_PROJ, bias=False)
        inputs = 4 * 2 * b + 4 + 6 * 2 + 4 * b + 4 * 4 + Z_PROJ + H_PROJ + w + RELATIONS
        hidden = 4 * cfg.bank
        self.compute = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, DIM))


class R19Banks(nn.ModuleDict):
    def __init__(self, cfg: R19Config):
        super().__init__({'si': SIBank(cfg), 'observe': ObserveBank(cfg), 'orient': OrientBank(cfg),
                          'decide': DecideBank(cfg), 'act': ActBank(cfg)})
        self.cfg = cfg

    @property
    def controller(self) -> Controller:
        return self['si'].controller


def attach(tower, cfg: R19Config = R19Config(), *, seed: int | None = None) -> R19Banks:
    """Build the R19 banks under ``tower.relational.r19`` from their own seeded stream. Nothing else changes."""
    if tower.relational is None:
        raise ValueError('R19 needs the relational substrate container')
    with seeded(tower.config.seed if seed is None else seed, 'relational-r19'):
        banks = R19Banks(cfg)
    tower.relational.r19 = banks.to(tower.device, tower.dtype)
    tower.authority.capture()
    return tower.relational.r19


def owner_of(name: str) -> str:
    """The owner of an ``r19`` parameter name (``<owner>.…``)."""
    owner = name.split('.', 1)[0]
    if owner not in OWNERS:
        raise ValueError(f'unowned R19 parameter {name}')
    return owner


def ownership(banks: R19Banks) -> dict:
    """Parameters per owner; raises if any tensor is shared between names."""
    seen, out = {}, {o: 0 for o in OWNERS}
    for name, p in banks.named_parameters(remove_duplicate=False):
        if id(p) in seen:
            raise ValueError(f'parameter shared: {seen[id(p)]} and {name}')
        seen[id(p)] = name
        out[owner_of(name)] += p.numel()
    return out
