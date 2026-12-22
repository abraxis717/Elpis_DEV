"""Model-owned inference plans: frozen traced operators bound to one generation.

Replaces the W5C3B6 monkey-patched integration (limitation A) and its
`__closure__` introspection. The plan is constructed by the model at a
transaction boundary, traced from the actual canonical operators, immutable
after construction, and rejected outright once the authority generation
advances. Per-call dispatch performs the model's O(1) authority check before
entering the traced graph; no per-call full parameter enumeration.

Arithmetic: the T=1 block transition is the exact specialization qualified by
W5B4 (scan) and W5B7 (convolution); decision/read trace the canonical
`Core.decision(z,'one',None)` / `Core.read(z)` operators directly.
"""
from __future__ import annotations

import torch

from . import specialized


class PlanError(RuntimeError):
    pass


class InferencePlan:
    """Immutable inference operators for one model generation."""

    def __init__(self, model, authority):
        if model.training or authority.generation < 0:
            raise PlanError('plan requires an eval model')
        core = model.core
        m = core.backbone
        if len(m.blocks) != 1:
            raise PlanError('plan geometry: single block expected')
        block = m.blocks[0]
        mixer = block.ersa
        conv = mixer.conv
        if (conv.kernel_size != (4,) or conv.groups != conv.in_channels != conv.out_channels != 128
                or conv.bias is not None or conv.stride != (1,) or conv.dilation != (1,) or conv.padding != (0,)):
            raise PlanError('plan geometry: width-four depthwise conv expected')

        graph = specialized.build_block_graph(mixer, block)
        init = m.new_state(1)
        x0 = torch.zeros(1, 1, dtype=torch.long)
        example = (x0, init.cells[0], init.tails[0])
        self._encode = torch.jit.trace(lambda x, c, t: graph(m.embed(x), c, t), example, check_trace=True)
        h = m.embed(x0)[:, -1]  # (1,128) sample hidden state
        self._decision = torch.jit.trace(lambda z: core.decision(z, 'one', None), (h,), check_trace=True)
        self._read = torch.jit.trace(lambda z: core.read(z), (h,), check_trace=True)

        self.generation = authority.generation
        self.retired = False
        self.uses = 0
        self._example = example
        self._h = h
        self._authority = authority

    # -- dispatch (authority-checked by the model wrapper) ----------------------
    def encode_step(self, x, cells, tails):
        """Exact T=1 encode. Returns (z [1,1,128], new cells, new tails)."""
        self._use()
        return self._encode(x, cells, tails)

    def decision(self, z):
        self._use()
        return self._decision(z)

    def read(self, z):
        self._use()
        return self._read(z)

    def _use(self):
        if self.retired:
            raise PlanError('inference plan retired')
        self.uses += 1

    def retire(self):
        self.retired = True
        self._encode = self._decision = self._read = None

    def note(self):
        return {'generation': self.generation, 'retired': self.retired, 'uses': self.uses}