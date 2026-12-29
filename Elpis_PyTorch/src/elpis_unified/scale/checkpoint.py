"""Sharded, atomic checkpoints with a manifest (R21 §28).

A checkpoint directory holds ``shard-NNNNN.pt`` files (flat ``{key: tensor}``, loaded with ``weights_only``), the
non-tensor state in ``state.pt`` and ``manifest.json`` with every shard's keys and SHA-256. Shards reference the live
tensors (no second copy of the model in memory). The directory is written beside the target and renamed into place."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

SHARD_BYTES = 2 * 1024 ** 3


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        while block := handle.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def flatten_optimizer(optimizer, names: list) -> tuple:
    """``({'optim/<name>/<key>': tensor}, param_groups with names)`` for the parameters that have state."""
    by_id = {}
    for group in optimizer.param_groups:
        for p in group['params']:
            by_id[id(p)] = p
    params = [p for g in optimizer.param_groups for p in g['params']]
    if len(params) != len(names):
        raise ValueError('optimizer parameters and names differ')
    tensors = {}
    for name, p in zip(names, params):
        for key, value in optimizer.state.get(p, {}).items():
            tensors[f'optim/{name}/{key}'] = value if torch.is_tensor(value) else torch.tensor(value)
    groups = [{k: v for k, v in g.items() if k != 'params'} | {'size': len(g['params'])}
              for g in optimizer.param_groups]
    return tensors, groups


def restore_optimizer(optimizer, names: list, tensors: dict) -> None:
    from .optimizers import HostAdamW
    params = [p for g in optimizer.param_groups for p in g['params']]
    by_name = dict(zip(names, params))
    optimizer.state.clear()
    for key, value in tensors.items():
        _, name, field = key.split('/', 2)
        p = by_name[name]
        device = 'cpu' if isinstance(optimizer, HostAdamW) else p.device
        on_device = field != 'step' or optimizer.defaults.get('fused')          # fused AdamW keeps step on device
        optimizer.state[p][field] = value.to(device, copy=True) if on_device else value.clone()


def save(target: str | Path, tensors: dict, manifest: dict, *, state: dict | None = None,
         shard_bytes: int = SHARD_BYTES, keep: int = 3) -> Path:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.parent / f'.{target.name}.tmp-{os.getpid()}'
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    shards, current, size = [], {}, 0

    def flush():
        nonlocal current, size
        if not current:
            return
        name = f'shard-{len(shards):05d}.pt'
        torch.save(current, work / name)
        shards.append({'file': name, 'keys': sorted(current), 'bytes': (work / name).stat().st_size,
                       'sha256': _sha256(work / name)})
        current, size = {}, 0
    for key, value in tensors.items():
        value = value.detach()
        if value.untyped_storage().nbytes() > value.numel() * value.element_size():
            value = value.clone()                        # a view would otherwise save its whole storage
        current[key] = value
        size += value.numel() * value.element_size()
        if size >= shard_bytes:
            flush()
    flush()
    if state is not None:
        torch.save(state, work / 'state.pt')
    (work / 'manifest.json').write_text(json.dumps({**manifest, 'shards': shards}, indent=1, sort_keys=True) + '\n')
    old = None
    if target.exists():
        old = target.parent / f'.{target.name}.old-{os.getpid()}'
        os.replace(target, old)
    os.replace(work, target)
    if old is not None:
        shutil.rmtree(old)
    retain(target.parent, keep, target)
    return target


def retain(parent: Path, keep: int, newest: Path) -> None:
    """Keep the ``keep`` most recently written ``step-*`` checkpoints (never the one just written)."""
    steps = sorted((p for p in parent.glob('step-*') if p.is_dir() and p != newest), key=lambda p: p.stat().st_mtime)
    for path in steps[:max(0, len(steps) - (keep - 1))]:
        shutil.rmtree(path)


def read_manifest(path: str | Path) -> dict:
    return json.loads((Path(path) / 'manifest.json').read_text())


def tensors(path: str | Path, *, verify: bool = True):
    """Yield ``(key, tensor)`` one shard at a time (memory-mapped)."""
    path = Path(path)
    for shard in read_manifest(path)['shards']:
        file = path / shard['file']
        if verify and _sha256(file) != shard['sha256']:
            raise ValueError(f'{file} does not match its manifest digest')
        for key, value in torch.load(file, map_location='cpu', weights_only=True, mmap=True).items():
            yield key, value


def load_state(path: str | Path) -> dict | None:
    file = Path(path) / 'state.pt'
    return torch.load(file, map_location='cpu', weights_only=True) if file.exists() else None
