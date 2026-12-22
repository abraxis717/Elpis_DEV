"""Profile-aware local checkpoint loading. No historical runner or external model invocation."""
import hashlib
import json
from pathlib import Path
import torch
from .runtime import Core, Session


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def state_sha(model):
    h = hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_core(root, checkpoint='r4c_one_only', *, trainable=False):
    """Strictly load one complete model; trainable=True exposes the Core for PyTorch DEV."""
    root = Path(root).resolve()
    entry = json.loads((root / 'CHECKPOINTS.json').read_text())[checkpoint]
    path = root / entry['file']
    if sha(path) != entry['sha256']:
        raise RuntimeError('checkpoint file digest mismatch')
    model = Core()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    if state_sha(model) != entry['state_sha256']:
        raise RuntimeError('checkpoint tensor digest mismatch')
    return model.train(trainable).requires_grad_(trainable)


def open_session(root, checkpoint='r4c_one_only', *, batch=1, profile='one'):
    """Enforce the measured checkpoint/profile pairing on the public inference path."""
    entry = json.loads((Path(root) / 'CHECKPOINTS.json').read_text())[checkpoint]
    if profile not in entry['profiles']:
        raise ValueError(f'profile {profile!r} is not admitted for {checkpoint!r}')
    return Session(load_core(root, checkpoint), batch=batch, profile=profile)
