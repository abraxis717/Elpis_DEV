"""Versioned R15 control configuration. Attaching it is opt-in; a tower without it is exactly R14."""
from __future__ import annotations

import dataclasses

VERSION = 1
BASES = ('anchored', 'recursive', 'gated')        # which state APRA refines
TRANSITIONS = ('apra', 'copy', 'entangled')       # 'copy' and 'entangled' are trained controls


@dataclasses.dataclass(frozen=True)
class ControlConfig:
    version: int = VERSION
    base: str = 'anchored'
    transition: str = 'apra'
    address: int = 16
    max_reads: int = 16                 # logical resident queries per action
    max_local: int = 2                  # extra local refinements
    max_revisions: int = 2              # orientation revisions
    max_events: int = 64                # every executed or rejected event of one action

    def __post_init__(self):
        if self.version != VERSION or self.base not in BASES or self.transition not in TRANSITIONS \
                or not 8 <= self.address <= 32 or not 1 <= self.max_reads <= 64 or not 0 <= self.max_local <= 8 \
                or not 0 <= self.max_revisions <= 8 or not self.max_reads <= self.max_events <= 512:
            raise ValueError('invalid control configuration')

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'ControlConfig':
        return cls(**data)
