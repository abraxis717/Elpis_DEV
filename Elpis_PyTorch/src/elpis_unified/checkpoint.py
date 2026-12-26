"""Strict, self-describing UnifiedTower checkpoints and pinned predecessor loaders.

A unified checkpoint holds the configuration, the full ``state_dict`` and a
digest over tensor names, dtypes, shapes and bytes. Loading rebuilds the tower
from the configuration, loads with ``strict=True`` and re-verifies the digest.

Predecessor weights are loaded only through their pin-verifying loaders
(``elpis_ooda.checkpoint.load_core``, ``ooda_dev.checkpoint.load_harp``).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .config import TowerConfig
from .tower import UnifiedTower

SCHEMA = 'elpis-unified-tower/1'


def tensor_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def state_digest(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key]
        h.update(f'{key}|{t.dtype}|{tuple(t.shape)}\n'.encode())
        h.update(tensor_bytes(t))
    return h.hexdigest()


def file_sha256(path) -> str:
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def cpu_state(tower: UnifiedTower) -> dict:
    return {k: v.detach().cpu().clone() for k, v in tower.state_dict().items()}


def save_tower(tower: UnifiedTower, path, *, metadata: dict | None = None) -> dict:
    state = cpu_state(tower)
    payload = {'schema': SCHEMA, 'config': tower.config.to_dict(), 'state_dict': state,
               'state_sha256': state_digest(state), 'metadata': metadata or {}}
    torch.save(payload, path)
    return {'schema': SCHEMA, 'state_sha256': payload['state_sha256'], 'file_sha256': file_sha256(path)}


def read_checkpoint(path) -> dict:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or payload.get('schema') != SCHEMA:
        raise ValueError(f'not a {SCHEMA} checkpoint')
    if state_digest(payload['state_dict']) != payload['state_sha256']:
        raise ValueError('checkpoint tensor digest mismatch')
    return payload


def load_tower(path, *, device=None) -> tuple[UnifiedTower, dict]:
    payload = read_checkpoint(path)
    tower = UnifiedTower(TowerConfig.from_dict(payload['config']))
    dtypes = {t.dtype for t in payload['state_dict'].values() if t.is_floating_point()}
    if len(dtypes) != 1:
        raise ValueError(f'mixed floating dtypes in checkpoint: {dtypes}')
    dtype = dtypes.pop()
    if dtype != tower.dtype:
        tower.move(dtype=dtype)
    tower.load_weights(payload['state_dict'], strict=True)
    if state_digest(cpu_state(tower)) != payload['state_sha256']:
        raise ValueError('loaded state differs from checkpoint')
    if device is not None:
        tower.move(device=device)
    return tower, payload['metadata']


def load_ooda_core(tower: UnifiedTower, root, checkpoint: str = 'r4a_unified') -> str:
    """Load a pinned OODA Core checkpoint (CHECKPOINTS.json root) into ``tower.core``."""
    from elpis_ooda.checkpoint import load_core, state_sha
    core = load_core(Path(root), checkpoint)          # verifies file and tensor digests
    tower._transition()
    tower.core.load_state_dict(core.state_dict(), strict=True)
    tower.authority.capture()
    return state_sha(tower.core)


def load_harp_weights(tower: UnifiedTower, weight, *, expected: str | None = None) -> list:
    """Load a pinned prefix8-family HARP state into ``tower.harp``; returns excluded keys."""
    from ooda_dev.checkpoint import PREFIX8_SHA256, load_harp
    harp, excluded = load_harp(weight, expected=PREFIX8_SHA256 if expected is None else expected)
    tower._transition()
    tower.harp.load_state_dict(harp.state_dict(), strict=True)
    tower.authority.capture()
    return excluded
