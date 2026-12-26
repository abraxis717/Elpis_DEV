"""APRA (DECIDE) refinement operators — anchored evidence-conditioned displacement.

Preserves the historical W5A anchored formulation exactly:

    neutral state   z = h + 0.5 * apra(cat(h, 0, 0))
    context query   q = query(cat(h, h))
    displacement    d = (0.5 * apra(cat(h, e, e*q)) - (z - h)) * gain
    capped step     d = d * (cap * rms(z) / rms(d)).clamp(max=1)
    refined state   z' = z + d          -> logits = read(z')

Historical diagnostic constants: gain=4.0, cap=0.125 (RMS cap as a fraction of
the neutral state). The displacement uses ACTUAL learned query conditioning;
Decode is tied to the embedding. W5A explicitly separated the latent output
(z') from Decode (read); this module preserves that separation.

No new learned parameter is introduced here; all operators reuse the Core's
trained apra/query tensors.
"""
from __future__ import annotations

import torch

GAIN = 4.0
CAP = 0.125


def rms(x):
    return x.square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()


def neutral_state(core, h):
    """The neutral (no-evidence) APRA latent state."""
    m = core.backbone
    zero = torch.zeros_like(h)
    return h + 0.5 * m.apra(torch.cat((h, zero, zero), -1))


def context_query(core, h):
    m = core.backbone
    return m.query(torch.cat((h, h), -1))


def refine_state(core, h, evidence, *, gain=GAIN, cap=CAP):
    """Evidence-conditioned refinement of the neutral latent state. Returns z'."""
    m = core.backbone
    zero = torch.zeros_like(h)
    z = h + 0.5 * m.apra(torch.cat((h, zero, zero), -1))
    q = m.query(torch.cat((h, h), -1))
    d = 0.5 * m.apra(torch.cat((h, evidence, evidence * q), -1)) - (z - h)
    d = d * gain
    d = d * (cap * rms(z) / rms(d)).clamp(max=1.)
    return z + d


def refine_logits(core, h, evidence, *, gain=GAIN, cap=CAP):
    """Full anchored refinement through tied Decode. Returns logits."""
    return core.read(refine_state(core, h, evidence, gain=gain, cap=cap))