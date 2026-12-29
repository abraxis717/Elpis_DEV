"""Configuration of the R18 SI substrate: a recurrent latent control plane over the faculties' publications.

Every option is opt-in. A tower without ``si.attach`` is exactly the predecessor, and an attached but untrained SI
is a numerical no-op: every adapter that writes into a native contract starts at zero.
"""
from __future__ import annotations

import dataclasses

ATTENTION = ('faculty', 'dense', 'gru', 'direct')   # joint attention | dense fusion | recurrent cell | own token only
KV = ('shared', 'component')                        # one K/V projection for every token type, or one per type
QUERIES = ('shared', 'destination')                 # one read query for every destination, or one each
DEPTH = ('residual', 'static', 'conditioned', 'recent', 'uniform')  # how completed transformations are combined
DESTINATIONS = ('decide', 'composer', 'apra', 'output', 'compute', 'revision', 'memory', 'dispatch')


@dataclasses.dataclass(frozen=True)
class SIConfig:
    width: int = 64
    blocks: int = 1                  # distinct shared blocks; recurrence cycles through them
    recurrence: int = 1              # applications per control evaluation (no parameters added per application)
    adaptive: bool = False           # learned halting within ``recurrence``
    heads: int = 4
    kv_heads: int = 2                # grouped-query attention when below ``heads``
    ff: int = 0                      # feed-forward width, 0 = 3/2 of width
    attention: str = 'faculty'
    kv: str = 'shared'
    queries: str = 'destination'
    depth: str = 'residual'
    depth_blocks: int = 4            # completed transformations retained for depth attention
    history: int = 0                 # accepted SI states retained for history attention
    persist: bool = False            # SI state and history carry across the positions of a session
    pair: bool = False               # two independent queries dispatched in one event
    core_frozen: bool = False        # shared substrate held at its initialization (control)
    dense_hidden: int = 0            # the dense control's fusion width, 0 = matched to one attention block
    destinations: tuple = DESTINATIONS
    version: int = 1

    def __post_init__(self):
        checks = (('attention', ATTENTION), ('kv', KV), ('queries', QUERIES), ('depth', DEPTH))
        for name, allowed in checks:
            if getattr(self, name) not in allowed:
                raise ValueError(f'invalid SI option {name}={getattr(self, name)!r}')
        if self.width % self.heads or self.heads % self.kv_heads:
            raise ValueError('SI width must split into heads and heads into KV groups')
        if self.recurrence < 1 or self.blocks < 1 or self.history < 0 or self.depth_blocks < 1:
            raise ValueError('invalid SI depth or history')
        if set(self.destinations) - set(DESTINATIONS):
            raise ValueError('unknown SI destination')

    @property
    def hidden(self) -> int:
        return self.ff or self.width * 3 // 2

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out['destinations'] = list(self.destinations)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> 'SIConfig':
        data = dict(data)
        if 'destinations' in data:
            data['destinations'] = tuple(data['destinations'])
        return cls(**data)


# capacity arms (R18O): A minimal, B compact, C intermediate, D expanded, E the upstream geometry (diagnostic only)
# Every block is applied once per control evaluation (recurrence = blocks); otherwise a block would never run.
CAPACITY = {'A': dict(width=64, blocks=1, recurrence=1, heads=4, kv_heads=2),
            'B': dict(width=128, blocks=2, recurrence=2, heads=4, kv_heads=2),
            'C': dict(width=256, blocks=4, recurrence=4, heads=8, kv_heads=2),
            'D': dict(width=512, blocks=8, recurrence=8, heads=8, kv_heads=2),
            'E': dict(width=512, blocks=20, recurrence=20, heads=8, kv_heads=2, ff=1408)}
