"""Measured storage ownership: which bytes each drone, the tower, or several drones hold.

``walk`` follows the live object graph (attributes, slots, containers, bound
methods and closure cells) and records every tensor storage, numpy buffer and
byte buffer it reaches, keyed by the address of the storage, not by the object,
so views and aliases count once. ``analyse`` splits those storages into
tower-owned, private to one drone and shared between drones, and finds private
storages with identical content in different drones (implicit copies).
"""
from __future__ import annotations

import collections
import functools
import hashlib
import threading
import types

import numpy as np
import torch

_SKIP = (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.GeneratorType,
         threading.Thread, type(threading.Lock()), torch.Generator, torch.device, torch.dtype)


def _tensor_entry(t: torch.Tensor):
    storage = t.untyped_storage()
    return ('t', str(t.device), storage.data_ptr()), storage.nbytes(), t


def walk(root, *, exclude=(), name: str = '') -> dict:
    """``{storage key: (bytes, path, holder)}`` for every buffer reachable from ``root``."""
    excluded = {id(o) for o in exclude}
    seen: set = set()
    found: dict = {}
    stack = [(root, name)]
    while stack:
        obj, path = stack.pop()
        if obj is None or id(obj) in seen or id(obj) in excluded:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            if obj.is_sparse or not obj.numel():
                continue
            key, nbytes, holder = _tensor_entry(obj)
            found.setdefault(key, (nbytes, path, holder))
            continue
        if isinstance(obj, np.ndarray):
            base = obj
            while isinstance(base.base, np.ndarray):
                base = base.base
            if base.nbytes:
                found.setdefault(('n', 'cpu', base.__array_interface__['data'][0]), (base.nbytes, path, base))
            continue
        if isinstance(obj, (bytes, bytearray)):
            if len(obj):
                found.setdefault(('b', 'cpu', id(obj)), (len(obj), path, obj))
            continue
        if isinstance(obj, (str, int, float, complex, bool)):
            continue
        if isinstance(obj, types.MethodType):
            stack.append((obj.__self__, f'{path}.__self__'))
            continue
        if isinstance(obj, types.FunctionType):
            for i, cell in enumerate(obj.__closure__ or ()):
                stack.append((cell.cell_contents, f'{path}<closure{i}>'))
            continue
        if isinstance(obj, functools.partial):
            stack.extend((a, f'{path}<partial>') for a in (obj.func, *obj.args, *obj.keywords.values()))
            continue
        if isinstance(obj, _SKIP):
            continue
        if isinstance(obj, dict):
            stack.extend((v, f'{path}[{k!r}]' if isinstance(k, str) else path) for k, v in obj.items())
            continue
        if isinstance(obj, (list, tuple, set, frozenset, collections.deque)):
            stack.extend((v, path) for v in obj)
            continue
        attrs = dict(getattr(obj, '__dict__', {}))
        for klass in type(obj).__mro__:
            for slot in getattr(klass, '__slots__', ()):
                if hasattr(obj, slot):
                    attrs.setdefault(slot, getattr(obj, slot))
        stack.extend((v, f'{path}.{k}' if path else k) for k, v in attrs.items())
    return found


def _digest(entry) -> str:
    holder = entry[2]
    if isinstance(holder, torch.Tensor):
        flat = holder.detach().reshape(-1)
        if flat.dtype == torch.bool:
            flat = flat.to(torch.uint8)
        raw = flat.cpu().contiguous().view(torch.uint8).numpy().tobytes()
    elif isinstance(holder, np.ndarray):
        raw = holder.tobytes()
    else:
        raw = bytes(holder)
    return hashlib.sha256(raw).hexdigest()


def analyse(tower_roots: list, drones: dict, *, tower_exclude=(), top: int = 40) -> dict:
    """Ownership split of everything reachable from ``drones`` beyond ``tower_roots``.

    ``tower_exclude`` names objects stored on the tower that belong to drones
    (the starting runtime's resident carrier)."""
    tower: dict = {}
    for root in tower_roots:
        for key, entry in walk(root, exclude=tower_exclude, name='tower').items():
            tower.setdefault(key, entry)
    holders: dict = collections.defaultdict(list)
    entries: dict = {}
    for drone, root in drones.items():
        for key, entry in walk(root, name='drone').items():
            if key in tower:
                continue
            holders[key].append(drone)
            entries.setdefault(key, entry)
    private = {d: 0 for d in drones}
    shared_bytes = 0
    by_path: collections.Counter = collections.Counter()
    for key, who in holders.items():
        nbytes, path, _ = entries[key]
        by_path[path.replace("'", '')] += nbytes
        if len(who) == 1:
            private[who[0]] += nbytes
        else:
            shared_bytes += nbytes
    content = collections.defaultdict(list)
    for key, who in holders.items():
        if len(who) == 1 and entries[key][0] >= 256:
            content[(entries[key][0], _digest(entries[key]))].append((who[0], entries[key][1]))
    duplicates = [{'bytes': size, 'copies': len(where), 'path': where[0][1],
                   'redundant_bytes': size * (len(where) - 1)}
                  for (size, _), where in content.items() if len({d for d, _ in where}) > 1]
    duplicates.sort(key=lambda d: -d['redundant_bytes'])
    return {'tower_bytes': sum(e[0] for e in tower.values()),
            'private_bytes_per_drone': private,
            'shared_between_drones_bytes': shared_bytes,
            'duplicated_content_redundant_bytes': sum(d['redundant_bytes'] for d in duplicates),
            'duplicated_content': duplicates[:top],
            'private_and_shared_bytes_by_path': dict(by_path.most_common(top))}
