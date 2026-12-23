"""Relational faculty substrate (R12): learned communication between frozen faculties.

The faculties keep their mathematics and, in the primary configuration, their weights:
ERSA orients, HARP retrieves, APRA refines, Decode reads out, the Sophontic conditioner
and TEMP publications modulate geometry. What this package adds, and trains, is which
qualified relationship to use, what to send along it and how to use what comes back.

    contracts   the qualified relationships and the typed proposals the executor checks
    config      RelationalConfig (part of TowerConfig; None reproduces R11)
    substrate   faculty-specific interfaces, dense blocks or sparse expert banks, routers
    faculties   the frozen operations each relationship drives, with their relaxations
    forward     training and hard evaluation over batches (routing methods, interventions)
    fixtures    synthetic task families with oracle plans
    training    frozen-faculty trainer, parameter ownership, checkpoints
    session     serving: deterministic execution over a TowerSession
"""
from __future__ import annotations

_EXPORTS = {'RelationalConfig': 'config', 'RelationalSubstrate': 'substrate', 'RELATIONSHIPS': 'contracts',
            'Proposal': 'contracts', 'validate': 'contracts', 'RelationalSession': 'session',
            'FrozenTrainer': 'training'}


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib
        return getattr(importlib.import_module(f'{__name__}.{_EXPORTS[name]}'), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
