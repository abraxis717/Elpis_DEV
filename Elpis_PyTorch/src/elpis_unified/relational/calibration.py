"""Fixed conditioning of the orientation inputs of the relational interfaces.

With some frozen faculties (synthetically pretrained ones) the orientation ``h`` has a large constant
component and very few directions of variance, which RMS normalization alone does not remove. The
calibration whitens ``h`` (and the APRA latent ``z``) as the interfaces see them, with statistics of the
frozen faculties over unlabeled byte streams (the caller's input distribution; never targets), or random
printable bytes: ``x' = (x - mean) @ Sigma^{-1/2}`` with a floor on the spectrum. It is not learned, not a
faculty change, and is stored as buffers of the substrate.
"""
from __future__ import annotations

import torch

from . import faculties as ops

SEED = 8_000_000          # the calibration stream; no fixture uses this seed range
INPUTS = ('h', 'z')


def statistics(values: torch.Tensor, floor: float) -> tuple:
    """``(mean, Sigma^{-1/2})`` of ``[N, D]`` values, eigenvalues floored at ``floor`` times their mean."""
    v = values.double()
    mean = v.mean(0)
    centred = v - mean
    eigenvalues, vectors = torch.linalg.eigh(centred.T @ centred / max(1, len(v) - 1))
    eigenvalues = eigenvalues.clamp(min=0)
    scale = (eigenvalues + floor * eigenvalues.mean()).rsqrt()
    matrix = (vectors * scale) @ vectors.T
    matrix = (matrix + matrix.T) / 2                              # exactly symmetric
    return mean.to(values.dtype), matrix.to(values.dtype)


@torch.no_grad()
def calibrate(tower, inputs: tuple = INPUTS, *, streams: list | None = None, seed: int = SEED,
              floor: float = 1e-2) -> dict:
    """Compute and install the calibration of ``inputs`` on every faculty interface that takes them, from
    ``streams`` (byte tensors ``[B, T]``; default: random printable bytes)."""
    if not set(inputs) <= set(INPUTS):
        raise ValueError(f'calibrated inputs in {INPUTS}')
    if streams is None:
        streams = [torch.randint(33, 127, (64, 64), generator=torch.Generator().manual_seed(seed))]
    h = torch.cat([ops.orient(tower, x, None)[0].reshape(-1, tower.core.backbone.embed.weight.shape[1])
                   for x in streams])
    values = {'h': h}
    values['z'] = ops.neutral(tower, h)
    report = {}
    for name in inputs:
        mean, matrix = statistics(values[name], floor)
        for faculty in tower.relational.faculties.values():
            if name in faculty.inputs:
                faculty.inputs[name].set_calibration(mean, matrix)
        report[name] = {'positions': len(values[name]), 'floor': floor}
    return report
