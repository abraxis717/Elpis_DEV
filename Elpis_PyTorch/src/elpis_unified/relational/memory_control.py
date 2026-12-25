"""The learned proposals of explicit memory operations (R14). Shared by every drone; the runtime executes.

The controller runs the orientation faculty's block once per position over the orientation ``h`` (the
faculty's own interface) and the current and previous byte embeddings, and reads every proposal from one
packed head. Gates start closed, so an untrained controller performs no operation in hard execution.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.func import functional_call

from ..config import DIM
from .memory import HEADS, MemoryConfig, unit

KEY_SOURCES = ('cur', 'prev', 'back2', 'const0', 'const1')     # the operand a key is made from
VALUE_SOURCES = ('cur', 'prev', 'retrieved')                    # what is stored
GATES = ('write_gate', 'erase_gate', 'read_gate', 'copy')
WINDOW_RANK = 16
# address inputs per temporal composition (each a 128-d vector with a map of its own, shared by the heads)
COMPONENTS = {'present': 1, 'displaced': 2, 'orientation': 2, 'multiscale': 4, 'history_control': 4,
              'subspaces': 1}
RETENTION_BIAS = 3.0                                          # subspace retention starts near 1


def _detached(module: nn.Module, *args) -> torch.Tensor:
    """The module's computation with its parameters held constant: gradients reach the inputs, never the weights."""
    weights = {name: p.detach() for name, p in module.named_parameters()}
    return functional_call(module, weights, args)


def layout(config: MemoryConfig) -> tuple:
    out = [('write_gate', 1), ('write_key', len(KEY_SOURCES)), ('write_value', len(VALUE_SOURCES)),
           ('erase_gate', 1), ('read_gate', 1), ('read_key', len(KEY_SOURCES)), ('copy', 1)]
    if config.policy == 'override':
        out.append(('protect', HEADS))
    if config.temporal == 'subspaces':
        out.append(('retention', HEADS))
    return tuple(out)


class MemoryController(nn.Module):
    def __init__(self, width: int, config: MemoryConfig):
        super().__init__()
        self.config = config
        self.window = nn.Sequential(nn.RMSNorm(2 * DIM, eps=1e-6), nn.Linear(2 * DIM, WINDOW_RANK, bias=False),
                                    nn.Linear(WINDOW_RANK, width, bias=False))
        self.embedding = nn.Parameter(torch.zeros(width))
        nn.init.normal_(self.embedding, std=0.02)
        self.outputs = layout(config)
        self.head = nn.Linear(width, sum(n for _, n in self.outputs))
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            at = 0
            for name, n in self.outputs:
                bias = -3.0 if name in ('write_gate', 'erase_gate', 'read_gate') else 0.0
                if name == 'retention':
                    bias = RETENTION_BIAS
                self.head.bias[at:at + n] = bias
                at += n
        # the estimate a read returns, as a message to the integration (a zero read gives a zero message)
        self.message = nn.Sequential(nn.RMSNorm(DIM, eps=1e-4), nn.Linear(DIM, width, bias=False))
        self.address = None
        if config.addressing == 'dense':
            e = config.width()
            self.address = nn.ModuleList(nn.Linear(DIM, e, bias=False) for _ in range(COMPONENTS[config.temporal]))
            self.constant_keys = nn.Parameter(torch.randn(config.constants, e) / e ** 0.5)

    def forward(self, faculty, h: torch.Tensor, current: torch.Tensor, previous: torch.Tensor) -> dict:
        """``{output: tensor}`` for the leading shape of ``h``.

        The orientation faculty's interface and block are used with their weights held constant: they are
        trained by the routing relationships only. Letting operation gradients into them (and clipping them with
        the rest of the substrate) starved retrieval and local prediction (evidence/R14/runs, first calibration).
        """
        shape = h.shape[:-1]
        flat = lambda x: x.reshape(-1, x.shape[-1])                 # noqa: E731
        projected = _detached(faculty.inputs['h'], flat(h)) \
            + self.window(torch.cat((flat(current), flat(previous)), -1))
        x = projected + self.embedding
        rep = x + _detached(faculty.block, _detached(faculty.norm, x), 0)
        values = self.head(rep).split([n for _, n in self.outputs], -1)
        return {name: v.reshape(*shape, v.shape[-1]) for (name, _), v in zip(self.outputs, values)}

    def dense_key(self, components: list) -> torch.Tensor:
        """Normalized ``[..., E]`` from the operand and its displaced or trace components (each ``[..., 128]``);
        all zero components give a zero key, which addresses nothing."""
        return unit(sum(module(x) for module, x in zip(self.address, components)))

    def constant(self) -> torch.Tensor:
        """``[constants, E]``."""
        return unit(self.constant_keys)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
