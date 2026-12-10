"""Read-only, per-source-hash authority admission for authentic R20L modules.

No previously shipped ZIP is assumed to survive. This adapter can consume a
persistently retained source tree IF it exists, but never writes one. Each file
must match the independently published R20L member digest exactly.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path
import os
import sys
import tempfile
from typing import Iterator, Any

from .native_parent_bridge import PINS, MODULE_NAMES, MAX_TOTAL_UNPACKED

PROJECT_ROOT=Path('/mnt/primesauce')
SHM_ROOT=Path('/dev/shm')


def read_verified_tree(root_path: str, *, pins: dict[str,str] | None = None) -> dict[str,bytes]:
    """Reject unpinned names, wrong bytes, symlinks, or non-project roots.

    `pins` override is solely for independent unit tests; native caller uses
    the canonical default digest set.
    """
    pinned = PINS if pins is None else pins
    root = Path(root_path)
    if not root.is_absolute():
        raise ValueError('authority source root must be absolute')

    # Authorization precedes existence checks. A forbidden path must be rejected
    # consistently even when it does not exist on the executing host (Ouroboros
    # need not have /mnt/data). resolve(strict=False) also closes ../ traversal
    # and symlink-based escape without requiring the target to exist.
    project = PROJECT_ROOT.resolve(strict=False)
    resolved = root.resolve(strict=False)
    if resolved == project or project not in resolved.parents:
        raise ValueError('source authority must be under /mnt/primesauce project tree')
    mailbox = project / 'Downloads'
    if resolved == mailbox or mailbox in resolved.parents:
        raise ValueError('Downloads is not persistent project authority')
    if root.is_symlink():
        raise ValueError('authority root symlink not accepted')
    if not root.is_dir():
        raise FileNotFoundError('source authority directory absent')
    # Once admitted, a stable existing root is needed to read authenticated bytes.
    if root.resolve(strict=True) != resolved:
        raise ValueError('source authority path changed during admission')
    total=0
    sources={}
    for member,digest in pinned.items():
        path=root/member
        if path.is_symlink():raise ValueError('source symlink forbidden: '+member)
        if any(parent.is_symlink() for parent in path.parents if parent != root and root in parent.parents):
            raise ValueError('parent symlink forbidden: '+member)
        if not path.is_file():raise FileNotFoundError('authority member absent: '+member)
        if resolved not in path.resolve(strict=True).parents:
            raise ValueError('source path escaped authority root')
        size=path.stat().st_size
        if size<=0 or size>MAX_TOTAL_UNPACKED-total:
            raise ValueError('authority source byte budget exceeded')
        contents=path.read_bytes()
        if len(contents)!=size:
            raise ValueError('source changed during read')
        if hashlib.sha256(contents).hexdigest()!=digest:
            raise ValueError('pinned source digest mismatch: '+member)
        sources[member]=contents
        total+=size
    if set(sources)!=set(pinned):raise AssertionError('source map incomplete')
    return sources


@contextmanager
def pinned_source_tree(source_root: str, *, workspace: str) -> Iterator[dict[str,Any]]:
    """Import only authenticated source members from ephemeral RAM extraction."""
    work=Path(workspace).resolve(strict=True)
    if work != SHM_ROOT and SHM_ROOT not in work.parents:
        raise ValueError('native working directory must be /dev/shm')
    sources=read_verified_tree(source_root)
    with tempfile.TemporaryDirectory(prefix='r20l_verified_tree_',dir=str(work)) as directory:
        root=Path(directory)
        for member,content in sources.items():
            target=root/member
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(content)
        paths=[str(root/'src'),str(root/'frozen_src'),str(root)]
        for name in MODULE_NAMES:
            if name in sys.modules:raise RuntimeError('parent module already loaded: '+name)
        sys.path[:0]=paths
        try:
            loaded={name:importlib.import_module(name) for name in MODULE_NAMES}
            for name,mod in loaded.items():
                if root not in Path(mod.__file__).resolve(strict=True).parents:
                    raise RuntimeError('parent module escaped authority: '+name)
            yield loaded
        finally:
            for name in MODULE_NAMES:sys.modules.pop(name,None)
            for p in paths:
                if p in sys.path:sys.path.remove(p)
