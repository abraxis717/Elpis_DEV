"""Identity-preserving operand features for the HARP query composer (R18J).

Every feature compares bytes the computation can already see: a candidate segment against the request window,
the recalled byte, the accepted record's value bytes, the stored operands and the identities already queried. No
target, label, gold index or resident entry the action has not read enters them. Equality says that two visible
identities match; which match matters is a learned choice (``role`` conditions it on the composer's state).
"""
from __future__ import annotations

import torch
from torch import nn

MODES = ('exact', 'position', 'ordered', 'role', 'pointer', 'dense')
EXACT, POSITION, ORDERED = 11, 8, 9


def features(content, window, recall, present, record, has, slots, nslot, history, reads) -> torch.Tensor:
    """``[n, C, EXACT + POSITION + ORDERED]`` equality features of every candidate segment."""
    n, C, _ = content.shape
    S = slots.shape[1]
    first = content[..., 0]
    out = []
    eq = lambda a, b, ok: ((a == b) & ok & (a > 0))                                             # noqa: E731
    on = torch.ones_like(first, dtype=torch.bool)
    for j in range(window.shape[1]):                                                  # request window places
        out.append(eq(first, window[:, j, None], on))
    out.append(eq(first, recall[:, None], present[:, None].bool()))                   # the recalled byte
    out.append(eq(first, record[:, 25, None], has[:, None]))                          # the record's reference
    for s in range(S):                                                                # stored operand payloads
        out.append(eq(first, slots[:, s, 1, None], (nslot > s)[:, None]))
    asked = history[:, :, 0]                                                          # identities queried
    valid = torch.arange(history.shape[1])[None] < reads[:, None]
    out.append(((first[:, :, None] == asked[:, None]) & valid[:, None]).any(-1) & (first > 0))
    # position-aware byte equality: candidate byte places against window places and record bytes
    for p, j in ((0, -1), (1, -1), (0, -2), (1, -2), (2, -1)):
        out.append(eq(content[..., p], window[:, j, None], on))
    out.append(eq(content[..., 1], record[:, 26, None], has[:, None]))
    out.append(eq(content[..., 2], record[:, 27, None], has[:, None]))
    out.append((content == content[..., :1]).all(-1) & (first > 0))                   # one byte repeated
    # ordered segments: two and three byte spans in order, whole identities already queried
    for j in range(window.shape[1] - 1):
        out.append(eq(content[..., 0], window[:, j, None], on) & eq(content[..., 1], window[:, j + 1, None], on))
    for j in range(window.shape[1] - 2):
        out.append(eq(content[..., 0], window[:, j, None], on) & eq(content[..., 1], window[:, j + 1, None], on)
                   & eq(content[..., 2], window[:, j + 2, None], on))
    seg = history[:, :, :8]
    out.append(((content[:, :, None] == seg[:, None]).all(-1) & valid[:, None]).any(-1) & (first > 0))
    out.append(eq(content[..., 0], record[:, 25, None], has[:, None]) & eq(content[..., 1], record[:, 26, None],
                                                                              has[:, None]))
    same = (content[:, :, None] == content[:, None]).all(-1).float().sum(-1) - 1
    out.append(same > 0)
    out.append((content[..., 1] == 0) & (first > 0))                                    # a single byte padded
    stacked = torch.stack([o.float() for o in out], -1)
    assert stacked.shape[-1] == EXACT + POSITION + ORDERED, stacked.shape
    return stacked


class Identity(nn.Module):
    """A pointer bias (and for ``pointer`` mode the candidate keys themselves) from equality features, or for the
    matched control ``dense`` from the candidate's own embedding alone."""

    def __init__(self, mode: str, width: int, byte: int, candidates: int):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'unknown identity mode {mode!r}')
        self.mode = mode
        used = {'exact': EXACT, 'position': EXACT + POSITION}.get(mode, EXACT + POSITION + ORDERED)
        self.used = used
        inputs = 2 * byte if mode == 'dense' else used
        if mode == 'role':
            self.role = nn.Linear(2 * width, 2 * used)
            with torch.no_grad():
                self.role.weight.zero_()
                self.role.bias.zero_()
            self.base = nn.Parameter(torch.zeros(2, used))
        else:
            self.score = nn.Sequential(nn.Linear(inputs, 16), nn.GELU(), nn.Linear(16, 2))
            with torch.no_grad():
                self.score[-1].weight.zero_()
                self.score[-1].bias.zero_()
        if mode == 'pointer':
            self.keys = nn.Linear(used, width)

    def forward(self, hidden, feats, content_heads=None) -> torch.Tensor:
        """``[n, 2, C]`` pointer bias. ``hidden`` is the composer's pre-query state ``[n, 2w]``."""
        if self.mode == 'dense':
            return self.score(content_heads).transpose(1, 2)
        f = feats[..., :self.used]
        if self.mode == 'role':
            weight = self.role(hidden).reshape(len(hidden), 2, self.used) + self.base[None]
            return torch.einsum('nsf,ncf->nsc', weight, f)
        return self.score(f).transpose(1, 2)
