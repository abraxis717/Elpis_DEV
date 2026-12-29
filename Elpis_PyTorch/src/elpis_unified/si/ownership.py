"""The one authoritative ownership registry of the trainable native parameters.

Frozen, never updated: every parameter outside ``relational.native`` (the conserved computational core and the R13
direct substrate). Persistently eligible: ``si`` (the shared SI representation, attention, blocks, depth and
history). Conditionally eligible: the faculty owners, including the SI adapters that stimulate their native
contracts, the identity features (composer) and the sufficiency correction (decide). Every tensor has one owner.
"""
from __future__ import annotations

import hashlib

import torch

OWNERS = ('orient', 'memory', 'composer', 'observe', 'apra', 'decide', 'revision', 'output', 'compute')
SHARED = 'si'
ALL = OWNERS + (SHARED,)
FACULTY = {'orient': 'orient (ERSA)', 'memory': 'orient (ERSA)', 'composer': 'observe (HARP)',
           'observe': 'observe (HARP)', 'apra': 'decide (APRA)', 'decide': 'decide (APRA)',
           'revision': 'decide (APRA)', 'output': 'act (Decode)', 'compute': 'act (Decode)', 'si': 'SI shared',
           'reader': 'R17 event reader'}
ADAPTER_OWNER = {'decide': 'decide', 'composer': 'composer', 'apra_fused': 'apra', 'apra_gate': 'apra',
                 'output': 'output', 'compute': 'compute', 'revision': 'revision', 'dispatch': 'decide',
                 'branch': 'composer'}


def owner_of(name: str) -> str:
    """The owner of a parameter named relative to ``relational.native``."""
    parts = name.split('.')
    head = parts[0]
    if head in ('byte', 'h', 'count'):
        return parts[1]
    if head == 'si':
        if parts[1] == 'adapters':
            return ADAPTER_OWNER[parts[2]]
        if parts[1] == 'branch':
            return 'composer'
        return SHARED
    if head == 'identity':
        return 'composer'
    if head == 'sufficiency':
        return 'decide'
    return head


def named_native(tower) -> list:
    prefix = 'relational.native.'
    return [(n[len(prefix):], p) for n, p in tower.named_parameters(remove_duplicate=False) if n.startswith(prefix)]


def registry(tower) -> dict:
    """``{parameter name: owner}`` with duplicate (tied or shared) tensors reported separately."""
    seen: dict = {}
    owners, shared = {}, []
    for name, p in named_native(tower):
        if id(p) in seen:
            shared.append([seen[id(p)], name])
            continue
        seen[id(p)] = name
        owners[name] = owner_of(name)
    return {'owners': owners, 'shared_tensors': shared}


def parameter_table(tower) -> dict:
    """Parameters per owner (trainable native), and the frozen remainder."""
    reg = registry(tower)
    named = dict(named_native(tower))
    by_owner: dict = {}
    for name, owner in reg['owners'].items():
        by_owner[owner] = by_owner.get(owner, 0) + named[name].numel()
    native = sum(by_owner.values())
    total = sum(p.numel() for p in tower.parameters())
    return {'by_owner': by_owner, 'native_trainable': native, 'frozen_and_direct': total - native, 'total': total,
            'shared_tensors': reg['shared_tensors']}


def digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def snapshot(named: list, optimizer: torch.optim.Optimizer | None = None) -> dict:
    """Per-parameter value hash and optimizer-state hash (step, moments), for conservation checks."""
    out = {}
    for name, p in named:
        entry = {'value': digest(p)}
        if optimizer is not None:
            state = optimizer.state.get(p, {})
            entry['optimizer'] = {k: (digest(v) if torch.is_tensor(v) else v) for k, v in sorted(state.items())}
        out[name] = entry
    return out


def changed(before: dict, after: dict) -> dict:
    """``{owner: [changed values, changed optimizer states]}``."""
    out: dict = {}
    for name in before:
        owner = owner_of(name)
        row = out.setdefault(owner, [0, 0])
        row[0] += before[name]['value'] != after[name]['value']
        row[1] += before[name].get('optimizer') != after[name].get('optimizer')
    return out
