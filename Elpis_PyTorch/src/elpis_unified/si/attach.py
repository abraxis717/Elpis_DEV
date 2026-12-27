"""Attach the opt-in R18 modules under ``tower.relational.native``, each from its own seeded stream.

``attach(tower, si=SIConfig(...), identity='role', sufficiency='both')``. With none of them the tower is the R16/R17
tower it was; with them untrained every native output is unchanged (every write into a native contract starts at
zero), except ``identity='pointer'``, which replaces the candidate keys."""
from __future__ import annotations

from ..tower import seeded
from .config import SIConfig
from .convergence import Sufficiency
from .core import SICore
from .identity import Identity


def attach(tower, *, si: SIConfig | None = None, identity: str = 'none', sufficiency: str = 'none',
           seed: int | None = None):
    nat = getattr(tower.relational, 'native', None)
    if nat is None:
        raise ValueError('attach the native interfaces first')
    if any(hasattr(nat, k) for k in ('si', 'identity', 'sufficiency')):
        raise ValueError('R18 modules are already attached')
    seed = tower.config.seed if seed is None else seed
    nc = nat.config
    if si is not None:
        with seeded(seed, 'relational-r18-si'):
            nat.si = SICore(si, nc.width, nc.byte, nc.slots, nc.candidates)
    if identity != 'none':
        with seeded(seed, 'relational-r18-identity'):
            nat.identity = Identity(identity, nc.width, nc.byte, nc.candidates)
    if sufficiency != 'none':
        with seeded(seed, 'relational-r18-sufficiency'):
            nat.sufficiency = Sufficiency(nc.width, nc.slots, sufficiency)
    nat.r18 = {'si': None if si is None else si.to_dict(), 'identity': identity, 'sufficiency': sufficiency}
    nat.to(tower.device, tower.dtype)
    tower.authority.capture()
    return nat
