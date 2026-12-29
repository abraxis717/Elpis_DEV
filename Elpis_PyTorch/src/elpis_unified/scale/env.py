"""The corpus runtime: R20's transaction environment, one transaction per byte, predicting the next byte.

The output distribution is a pointer-generator over the frozen Decode: ``P(b) = sum_c pi_c D[content_c, b] + pi_gen
softmax(Decode(compute))[b]`` with ``D[a, :] = softmax(Decode(emb[a]))``. Every byte must be predicted (no ``miss``) and
a byte's events are bounded (``budget``); SI still chooses every operation. ``CorpusPrior`` supervises early operation
and operand choice (read the resident context for the visible byte pair), fading out."""
from __future__ import annotations

import torch

from ..dispatch.banks import ACT, MISS, OBSERVE, SLOT
from ..dispatch.r20.env import R20Env
from ..dispatch.native_env import rms
from ..native.engine import ANSWER_SCALE


def copy_table(tower) -> torch.Tensor:
    """``[256, 256]``: the frozen Decode's distribution for each copied byte (immutable; computed once per model)."""
    with torch.no_grad():
        emb = tower.core.backbone.embed.weight.detach()
        return torch.softmax(tower.act(rms(emb)).float() * ANSWER_SCALE, -1)


class CorpusEnv(R20Env):
    def __init__(self, tower, x, pages, *, h, window, table: torch.Tensor, context: torch.Tensor | None = None,
                 budget: int = 4, sample: torch.Generator | None = None, **options):
        super().__init__(tower, x, pages, h=h, window=window, direct=None, **options)
        self.table_copy, self.budget = table, budget
        self.context = None if context is None else context.reshape(self.n, -1)
        self.byte_logprob = torch.zeros(self.n, 256)
        self.sample, self.chosen = sample, []                     # sampled operand choices: (rows, log probability)

    def _pick(self, rows, scores: torch.Tensor) -> torch.Tensor:
        if self.sample is None:
            return super()._pick(rows, scores)
        logp = torch.log_softmax(scores.float(), -1)
        u = torch.rand(logp.shape, generator=self.sample).clamp(1e-9, 1 - 1e-9)
        picked = (logp - torch.log(-torch.log(u))).argmax(-1)
        self.chosen.append((rows, logp.gather(1, picked[:, None])[:, 0]))
        return picked

    def legal(self, rows: torch.Tensor) -> torch.Tensor:
        legal = super().legal(rows)
        legal[:, MISS] = False
        last = self.events[rows] >= self.budget - 1
        if last.any():
            act = torch.zeros(legal.shape[1], dtype=torch.bool)
            act[ACT] = True
            legal = torch.where(last[:, None], act[None], legal)
        return legal

    def tokens(self, rows: torch.Tensor) -> tuple:
        out, valid = super().tokens(rows)
        if self.context is not None:
            out = out.clone()
            out[:, SLOT['orientation']] += self.context[rows].to(out.dtype)
        return out, valid

    def distribution(self, rows: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """``[m, 256]`` probabilities of the next byte."""
        bank = self.banks['act']
        content, mask = self.candidates(rows)
        feats = self.features(rows, content, mask)
        point = torch.einsum('mk,mck->mc', bank.query(u), bank.keys[None] + bank.phi(feats))
        point = point.masked_fill(~mask, -1e9)
        computed = None
        if self.cfg.compute == 'act':
            point = torch.cat((point, bank.computed(u).to(point.dtype)), 1)
            computed = self._compute(rows, u)
        pi = torch.softmax(point.float(), -1)
        C = mask.shape[1]
        copied = torch.zeros(len(rows), 256).scatter_add(1, content[:, :, 0], pi[:, :C])
        out = copied @ self.table_copy
        if computed is not None:
            generated = torch.softmax(self.tower.act(rms(computed)).float() * ANSWER_SCALE, -1)
            out = out + pi[:, C:] * generated
        return out

    def _act(self, rows, u, targets, forced, losses):
        logp = torch.log(self.distribution(rows, u).clamp_min(1e-12))
        self.byte_logprob = self.byte_logprob.index_copy(0, rows, logp)
        self.answer[rows] = logp.argmax(-1)
        self.logits[rows] = logp.detach()
        self.done[rows] = True
        self.outcome[rows] = 0


class CorpusPrior:
    """The fading architectural prior (§26): first read the resident context under the key (previous byte, current
    byte), then predict. It labels operations and that key; it never sees the target byte."""

    def __init__(self, env: CorpusEnv):
        w = env.window
        self.key = torch.cat((w[:, 2:3].expand(-1, 8), w[:, 3:4].expand(-1, 8)), 1)
        self.read = (w[:, 2] > 0) & (w[:, 3] > 0)

    def next_op(self, rows: torch.Tensor, env) -> torch.Tensor:
        events = env.events[rows]
        first = torch.where(self.read[rows], torch.full_like(events, OBSERVE), torch.full_like(events, ACT))
        gold = torch.where(events == 0, first, torch.full_like(events, ACT))
        legal = env.legal(rows).gather(1, gold[:, None])[:, 0]
        return torch.where(legal, gold, torch.full_like(gold, ACT))

    def category(self, rows: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
        return gold

    def arguments(self, op: str, picked: torch.Tensor, match: torch.Tensor, env):
        if op == 'observe':
            return match & self.read[picked], {'key': self.key[picked]}
        return None

    def advance(self, rows, choice, env) -> None:
        pass
