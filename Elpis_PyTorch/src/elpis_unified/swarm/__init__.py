"""Multi-drone runtime over one shared Tower.

    from elpis_unified.swarm import SwarmRuntime

One frozen ``UnifiedTower`` owns every parameter. Each drone owns only its
session state (recurrent carriers, context view, tickets, counters); ready
operations of compatible drones execute in one batched call whose results are
bit-identical to executing each drone alone (``swarm.exact``).
"""
_EXPORTS = {
    'SwarmRuntime': 'runtime',
    'RuntimeConfig': 'runtime',
    'Backpressure': 'runtime',
    'RowExact': 'exact',
    'ContextPool': 'context',
}


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib
        return getattr(importlib.import_module(f'{__name__}.{_EXPORTS[name]}'), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted([*globals(), *_EXPORTS])
