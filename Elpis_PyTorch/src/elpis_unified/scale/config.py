"""Model configuration of the scaled substrate (serializable; every field is in the checkpoint manifest)."""
from __future__ import annotations

import dataclasses

from ..dispatch.r20.config import R20Config

FACULTIES = ('observe', 'orient', 'decide', 'act')
OWNERS = ('si', *FACULTIES)


@dataclasses.dataclass(frozen=True)
class BankSpec:
    """A component-local sparse expert bank between an SI query and the native interface heads."""
    width: int                 # internal width d
    experts: int               # experts per layer
    hidden: int                # SwiGLU width of one expert
    layers: int = 1
    active: int = 1            # experts executed per row and layer (top-k)

    def __post_init__(self):
        if min(self.width, self.experts, self.hidden, self.layers) < 1 or not 1 <= self.active <= self.experts:
            raise ValueError(f'invalid bank {self}')


@dataclasses.dataclass(frozen=True)
class ContextSpec:
    """SI's latent workspace across committed bytes: causal attention over byte summaries."""
    length: int                # bytes visible, the current one included
    layers: int
    heads: int
    kv_heads: int
    dense: int                 # always-active SwiGLU width of a block
    experts: int = 0           # block specialists (0: none), top-1
    hidden: int = 0

    def __post_init__(self):
        if min(self.length, self.layers, self.heads, self.kv_heads, self.dense) < 1 or self.heads % self.kv_heads \
                or (self.experts > 0) != (self.hidden > 0):
            raise ValueError(f'invalid context {self}')


@dataclasses.dataclass(frozen=True)
class ScaleConfig:
    name: str = 'elpis-dev'
    # SI interface width and event stack (R20's controller and interface heads are built at this width)
    width: int = 64
    blocks: int = 2
    heads: int = 4
    kv_heads: int = 2
    ffn: int = 128
    byte: int = 16
    bank: int = 64
    keys: int = 32
    compute: str = 'act'
    # sparse substrate
    si: BankSpec | None = None            # SI-owned specialists on the SI state
    observe: BankSpec | None = None
    orient: BankSpec | None = None
    decide: BankSpec | None = None
    act: BankSpec | None = None
    context: ContextSpec | None = None
    temperature: float = 1.0              # router softmax temperature
    balance: float = 0.01                 # weight of the router load-balancing objective
    capacity: float = 0.0                 # >0: at most ceil(capacity*rows*k/experts) rows per expert
    max_reads: int = 16                   # recurrent computation budget of one byte
    events: int = 72                      # SI events per byte
    version: int = 1

    def __post_init__(self):
        if self.width % self.heads or self.heads % self.kv_heads or self.width % 16:
            raise ValueError('width must divide by the heads and by 16; heads by the key/value heads')
        if self.context is not None and self.width % self.context.heads:
            raise ValueError('width must divide by the context heads')

    def interface(self) -> R20Config:
        return R20Config(width=self.width, blocks=self.blocks, heads=self.heads, kv_heads=self.kv_heads,
                         hidden=self.ffn, byte=self.byte, bank=self.bank, keys=self.keys, compute=self.compute,
                         max_reads=self.max_reads, max_events=self.events)

    def bank_specs(self) -> dict:
        return {name: getattr(self, name) for name in OWNERS}

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(values: dict) -> 'ScaleConfig':
        values = dict(values)
        for name in OWNERS:
            if values.get(name) is not None:
                values[name] = BankSpec(**values[name])
        if values.get('context') is not None:
            values['context'] = ContextSpec(**values['context'])
        return ScaleConfig(**values)
