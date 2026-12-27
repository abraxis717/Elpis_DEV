"""Additive sufficiency (R18I): a correction to the already trained finish and unresolved scores.

``finish = base_finish + delta_finish`` and ``unresolved = base_unresolved + delta_unresolved``, both zero at
initialization, so removing the module restores the trained pathway exactly. Inputs are what the action can see:
its orientation, evidence, hypothesis and its change, status, bindings and the read counter. Hard execution limits
stay with the engine and cannot be overridden.
"""
from __future__ import annotations

import torch
from torch import nn

FINISH_OP, UNRESOLVED_OP = 4, 5


class Sufficiency(nn.Module):
    def __init__(self, width: int, slots: int, mode: str = 'both'):
        super().__init__()
        if mode not in ('finish', 'both'):
            raise ValueError(f'unknown sufficiency mode {mode!r}')
        self.mode = mode
        inputs = 4 * width + 7 + (slots + 1) + 1 + 1 + 3 + 1 + 17
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, 2))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, h, attr, zp, zp_before, status, slots_hot, has, seen, revised_hot, recalled, reads_hot):
        x = torch.cat((h, attr, zp, zp - zp_before, status, slots_hot, has[:, None], seen[:, None], revised_hot,
                       recalled[:, None], reads_hot), -1)
        delta = self.net(x)
        out = delta.new_zeros(len(delta), 6)
        out = out.index_add(1, torch.tensor([FINISH_OP]), delta[:, :1])
        if self.mode == 'both':
            out = out.index_add(1, torch.tensor([UNRESOLVED_OP]), delta[:, 1:])
        return out
