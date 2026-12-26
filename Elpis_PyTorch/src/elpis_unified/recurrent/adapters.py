"""Trainable edge adapters: the only parameters R15 adds (8,846 at width 64, address 16).

Every faculty keeps its own blocks and heads; these map accepted representations to a 16-wide address, tie one
address transition, feed the address into the one frozen HARP query projection, and read three packed decision
heads. Attached to ``tower.relational.control``; nothing is built unless ``attach`` is called.
"""
from __future__ import annotations

import torch
from torch import nn

from ..config import DIM
from ..tower import seeded
from .config import ControlConfig

# Memory writes keep one owner (the R14 controller; a 'retrieved' value is read through the counted service),
# so no write or retention intents are instantiated; readiness is Decide's finish/unresolved.
SOURCES = ('direct', 'local_query', 'recall', 'recalled_query', 'idle')   # idle: internal events only
NEXT = ('finish', 'next', 'refine_local', 'revise', 'unresolved')
INTEGRATE = ('integrated', 'recall_message', 'evidence_message', 'local_message')
GROUPS = {'orient': SOURCES, 'decide': NEXT, 'act': INTEGRATE}
FACTS = ('read_present', 'found', 'revised', 'tie', 'top_score', 'margin', 'delta_rms', 'reads_done')


class EdgeAdapter(nn.Module):
    def __init__(self, config: ControlConfig, width: int = 64):
        super().__init__()
        a = config.address
        self.config = config
        self.encode = nn.ModuleDict({k: nn.Linear(width, a, bias=False) for k in ('local', 'memory', 'decision')})
        self.bridge = nn.Linear(a, a, bias=False)
        self.to_query = nn.Linear(a, DIM, bias=False)
        self.inject = nn.ModuleDict({k: nn.Linear(a, width, bias=False) for k in ('orient', 'decide')})
        self.facts = nn.Linear(len(FACTS), width, bias=False)
        self.head = nn.ModuleDict({k: nn.Linear(width, len(GROUPS[k])) for k in GROUPS})
        nn.init.eye_(self.bridge.weight)
        with torch.no_grad():                   # neutral heads: an untrained controller acts directly
            for head in self.head.values():
                head.weight.zero_()
                head.bias.zero_()
            self.inject['orient'].weight.zero_()
            self.inject['decide'].weight.zero_()
            self.facts.weight.zero_()
        if config.transition == 'copy':          # control: the next address copied from the value byte
            self.copy = nn.Linear(DIM, a, bias=False)
        elif config.transition == 'entangled':   # control: the next address read from the hypothesis itself
            self.entangled = nn.Linear(DIM, a, bias=False)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def attach(tower, config: ControlConfig, *, seed: int | None = None) -> EdgeAdapter:
    """Build and attach the adapters (deterministic from ``seed``, default the tower's)."""
    if tower.relational is None or tower.relational.config.memory is None:
        raise ValueError('R15 control needs the relational substrate with explicit memory')
    with seeded(tower.config.seed if seed is None else seed, 'relational-r15'):
        adapter = EdgeAdapter(config, tower.relational.config.width)
    tower.relational.control = adapter.to(tower.device, tower.dtype)
    tower.authority.capture()                  # the parameter set changed: a new weight authority
    return tower.relational.control
