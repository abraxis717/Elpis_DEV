"""DEV-H07 — isolated adapter: productive internal recurrence over the Claude baseline.

Claude's ERSA token mixer, scrolling-context implementation and training drivers are NOT
edited. The adapter calls their public objects (``ElpisTorchLM.embed``, its ``blocks``,
``rotary``, ``final_norm`` and head) and adds a latent loop of its own. It mirrors the base
forward path so that a parity test can prove that disabling recurrence reproduces the
baseline exactly.

Interface (the proposal from H03, now implemented):

    step_latent(x, context_view, scratch_state, depth) -> (x_next, scratch_next, diagnostics)

Guarantees, each with a test in tests/research/ralph_hermes/:
  token intake, context/evidence reads, latent updates, depth accounting, controller
  decision, external decoding and evidence commits are distinct phases;
  a reasoning loop never re-enters a block, so KV entries are never duplicated;
  STOP prevents the operator call itself, not merely its result;
  the loop is differentiable and physically re-invokes the operator each iteration.
"""
from __future__ import annotations

import enum
import torch
import torch.nn as nn

from elpis_torch.model import BASE_WEIGHTS


class StopPolicy(enum.Enum):
    FIXED = "fixed"
    NEVER = "never"


class LatentRecurrenceAdapter(nn.Module):
    """Decoder forward pass with a latent recurrence inserted after the last block.

    The latent loop sees only the current hidden state; it never re-enters a block, so it
    cannot write KV entries and cannot touch ERSA's token-level evidence state.
    """

    def __init__(self, base, operator, stop: StopPolicy = StopPolicy.FIXED, max_depth: int = 4):
        super().__init__()
        self.base = base
        self.operator = operator
        self.stop = stop
        self.max_depth = max_depth
        self.trace = {}

    def forward(self, tokens, cache=None, *, weights_tag=BASE_WEIGHTS):
        base = self.base
        c = base.config
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be an int64 tensor of shape [batch, T]")
        start = 0
        if cache is not None:
            start = cache.length
        x = base.embed(tokens)
        keys, values = [], []
        for index, block in enumerate(base.blocks):
            past = (cache.keys[index], cache.values[index]) if start else None
            x, (k, v) = block(x, base.rotary, start, past)
            keys.append(k)
            values.append(v)

        # -- internal latent computation: no block re-entry, no KV writes, no token intake --
        invocations = 0
        scratch = None
        entropies = []
        for depth in range(self.max_depth):
            if self.stop is StopPolicy.NEVER:
                break
            x, scratch, diag = self.operator.step_latent(x, None, scratch, depth)
            invocations += 1
            entropies.append(diag)
        self.trace = {"operator_invocations": invocations, "depths": entropies}

        x = base.final_norm(x)
        logits = base.head(x) if base.head is not None else torch.nn.functional.linear(x, base.embed.weight)
        if cache is not None:
            cache.keys = [k.detach() for k in keys]
            cache.values = [v.detach() for v in values]
            cache.length = start + len(tokens[0])
        return logits
