"""R20 causal interventions (PROTOCOL.md §19): removals, exchanges and supplied decisions on a trained checkpoint.
Autonomous execution constructs nothing here.

Supplied keys replace the composed key just before the native query, only on the named read; supplied stopping uses
the corrected R20A semantics (scored questions only, extra refinements neutral, the pointer follows execution).
"""
from __future__ import annotations

import torch

from ..banks import ACT, MISS
from ..diagnostics import DiagnosticTeacher
from .. import executor
from . import tasks as tasks20
from .env import R20Env
from .program import R20Teacher
from .train import direct_bytes

INTERVENTIONS = {
    'complete': {},
    'no_exact_identity': {'ablate': ('exact',)},
    'no_conditioned_key': {'ablate': ('conditioning', 'previous_reads')},
    'no_relational_binding': {'ablate': ('slots', 'first_key', 'last_key', 'unresolved', 'result')},
    'no_first_key_publication': {'ablate': ('first_key',)},
    'no_objective': {'ablate': ('objective',)},
    'no_recovery': {'ablate': ('recovery', 'unresolved')},
    'no_apra': {'ablate': ('apra',)},
    'harp_removed': {'ablate': ('harp',)},
    'ersa_removed': {'ablate': ('ersa',)},
    'identities_exchanged': {'ablate': ('identity_perm',)},
    'relations_exchanged': {'ablate': ('relation_perm',)},
    'states_exchanged': {'state_ablation': 'permute'},
    'state_reset': {'state_ablation': 'reset'},
    'supplied_first_key': {'keys': 'first'},
    'supplied_second_key': {'keys': 'second'},
    'supplied_native_keys': {'keys': 'all'},
    'supplied_operations': {'force_ops': 1.0},
    'supplied_stopping': {'stopping': True},
}


class KeyedEnv(R20Env):
    """R20's environment; the labelled key replaces the composed one on the requested read."""

    keys_supplied: str | None = None

    def _native_key(self, rows, key, targets):
        key = super()._native_key(rows, key, targets)
        if self.keys_supplied is None or targets is None:
            return key
        match, label = targets
        if self.keys_supplied != 'all':
            match = match & (self.reads[rows] == (0 if self.keys_supplied == 'first' else 1))
        return torch.where(match[:, None], label['key'], key)


class StoppingTeacher(R20Teacher):
    """R20's program with the corrected stopping-only semantics (the R20A pointer and stopping rules)."""

    def __init__(self, env, ep, annotation):
        super().__init__(env, ep, annotation)
        self.stopping_only = True
        self.scope = (ep.mask & ep.engage).reshape(-1)
        self.choice = torch.full((len(self.op),), -1)

    peek = DiagnosticTeacher.peek
    next_op = DiagnosticTeacher.next_op
    advance = DiagnosticTeacher.advance


def run(tower, ep, name: str) -> KeyedEnv:
    spec = INTERVENTIONS[name]
    with torch.no_grad():
        env = KeyedEnv(tower, ep.x, ep.pages, pages2=ep.pages2, switch=ep.switch, signal=ep.signal,
                       ablate=frozenset(spec.get('ablate', ())), direct=direct_bytes(tower, ep))
        env.keys_supplied = spec.get('keys')
        teacher, force_ops, stop = None, 0.0, ()
        if spec.get('stopping'):
            teacher, stop = StoppingTeacher(env, ep, tasks20.annotate(ep)), (ACT, MISS)
        elif env.keys_supplied or spec.get('force_ops'):
            teacher, force_ops = R20Teacher(env, ep, tasks20.annotate(ep)), spec.get('force_ops', 0.0)
        executor.run(tower.relational.r20.controller, env, teacher=teacher, force_ops=force_ops,
                     force_args=None if teacher is None else 0.0, force_stop=stop,
                     state_ablation=spec.get('state_ablation'), generator=torch.Generator().manual_seed(0))
    return env
