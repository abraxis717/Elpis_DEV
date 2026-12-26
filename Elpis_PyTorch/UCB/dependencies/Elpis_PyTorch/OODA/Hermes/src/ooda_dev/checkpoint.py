"""Pin-verified checkpoint and HARP weight loading for the consolidated candidate.

All upstream authorities are read-only. Loaders verify SHA-256 pins before and
optionally after use; the canonical ``elpis_ooda.checkpoint.load_core`` remains
the authority for Core checkpoints (file digest + state digest + profile
pairing). HARP weights migrate from an OrderHARP/prefix8 state with the
authenticated exclusion set (codebook, router, task_delta.*).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from elpis_ooda.checkpoint import load_core as _load_core
from elpis_ooda.checkpoint import sha as _sha
from elpis_ooda.checkpoint import state_sha as _state_sha

from .harp import Observe

# Authentication pins (task section 5).
PREFIX8_SHA256 = '534a91836b1bf2afd2106947f0fa689e2df6a8e873ecde01894ef02b3d020457'
R4A_STATE_SHA256 = '93fd2bc880a8bd7febe36c1f768f60e72c95bbc9ae11d8aec03d25a7b22dbe49'
R4A_FILE_SHA256 = '6f59e37af82657f8d59410b38f1558a8120fea251fd14c8c2078771b57508482'


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


def load_harp(weight, *, verify_pin: bool = True, expected: str = PREFIX8_SHA256):
    """Load the HARP Observe module from an authenticated prefix8-family state.

    Returns (harp, excluded_keys). Excluded keys are the historically excluded
    HARP tensors (codebook, router, task_delta); they are never activated.
    """
    path = Path(weight)
    if verify_pin:
        actual = _sha(path)
        if actual != expected:
            raise RuntimeError(f'HARP weight pin mismatch: {actual}')
    st = torch.load(path, map_location='cpu', weights_only=True)
    harp = Observe()
    active = set(harp.state_dict())
    need(active <= set(st), 'migration source keys missing')
    excluded = sorted(set(st) - active)
    harp.load_state_dict({k: st[k] for k in active}, strict=True)
    return harp, excluded


def freeze_auxiliary(model):
    """Freeze the historically frozen auxiliary tensors for paired/joint work.

    W5A/W5C1 freeze core.correction, backbone.writer and backbone.qatt while
    the joint path trains. Applied explicitly; never implicit.
    """
    model.core.correction.requires_grad_(False)
    model.core.backbone.writer.requires_grad_(False)
    model.core.backbone.qatt.requires_grad_(False)
    return model


def open_model(root, harp_weight=None, *, checkpoint: str = 'r4a_unified', trainable: bool = False):
    """Open the consolidated model from authenticated authorities.

    root: the canonical OODA root (CHECKPOINTS.json + checkpoints/).
    Returns (model, info) where info records pins, exclusions and parameter counts.
    """
    root = Path(root)
    core = _load_core(root, checkpoint, trainable=trainable)
    harp = None
    excluded: list[str] = []
    harp_sha = None
    if harp_weight is not None:
        harp, excluded = load_harp(harp_weight)
        harp_sha = _sha(Path(harp_weight))
    from .model import OODAModel
    model = OODAModel(core, harp)
    model.authority.capture()  # generation-0 pin at the open boundary
    if not trainable:
        model.eval()
        model.requires_grad_(False)
    info = {
        'checkpoint': checkpoint,
        'core_state_sha': _state_sha(core),
        'core_file_sha': _sha(root / 'checkpoints' / 'r4a_unified.pt') if checkpoint == 'r4a_unified' else None,
        'harp_weight_sha': harp_sha,
        'harp_excluded': excluded,
        'parameters': sum(p.numel() for p in model.parameters()),
        'trainable': trainable,
    }
    return model, info


def verify_upstream(root, *, full: bool = False):
    """Verify canonical OODA authority pins. full=True also walks the OODA SHA256SUMS."""
    root = Path(root)
    results = {}
    results['runtime.py'] = _sha(root / 'src/elpis_ooda/runtime.py') == 'db7fe87a0e18b5a70467d90b720600c7f8240e8f1b54c0f66387aa309017147c'
    results['CHECKPOINTS.json'] = _sha(root / 'CHECKPOINTS.json') == 'a330c91ce9493acdbc3fd64520979cb86e00593c61d8ac1789a9251862924696'
    results['r4a_unified.pt'] = _sha(root / 'checkpoints/r4a_unified.pt') == R4A_FILE_SHA256
    if full:
        for line in (root / 'SHA256SUMS').read_text().splitlines():
            h, n = line.split('  ', 1)
            results[n] = _sha(root / n) == h
    return results