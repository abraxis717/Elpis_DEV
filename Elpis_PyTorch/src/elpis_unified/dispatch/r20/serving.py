"""R20 serving: one transaction per byte (``Session``), and a packed path for the decision SI takes most often.

``PackedSession`` runs the same SI controller for the first decision of a byte on the publications that can exist
then (compacted, so absent ones are not computed), and when SI commits a copy of a visible byte it finishes the byte
from tables of immutable projections. Any other choice runs the full transaction. Decisions and bytes are the
reference session's (checked byte for byte by the runtime tool); SI still makes them.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ...relational.session import RelationalSession
from .. import executor
from ..banks import ACT, ERASE, MISS, OBSERVE, RECALL, WRITE
from ..native_env import rms
from ..session import DirectPath, Session as Session19
from .banks import C20, OPS20, SLOT20
from .env import R20Env


class FastDirectPath(DirectPath):
    """The selected R13 direct path with its traced kernels (bit-identical to the eager ones)."""

    def __init__(self, tower, pages: torch.Tensor):
        self.session, self.pages, self.ticket = RelationalSession(tower, specialized=True), pages, None


class Session(Session19):
    """R19's session with R20's environment and the persistent objective carried between bytes."""

    direct_class = DirectPath

    def __init__(self, tower, pages: torch.Tensor, **options):
        super().__init__(tower, pages, **options)
        self.objective: dict | None = None

    def _direct(self, byte: int, direct, ablate) -> int | None:
        if direct is None and 'direct' not in ablate:
            if self.direct is None:
                self.direct = self.direct_class(self.tower, self.pages)
            direct = self.direct.step(byte)
        return direct

    def _prepare(self, byte: int):
        x = torch.tensor([[byte]])
        tables = self.tables
        if self.tables2 is not None and self.position >= self.switch:
            tables = self.tables2
            if self.position == self.switch:
                self.objective = None                      # INVALIDATE: stored against the replaced context
        window = torch.tensor([[*self.history, byte]])
        return x, tables, window

    def _finish(self, byte: int) -> None:
        self.history = [*self.history[1:], byte]
        self.position += 1

    def step(self, byte: int, *, direct: int | None = None, ablate: frozenset = frozenset(),
             trace: list | None = None) -> tuple:
        direct = self._direct(byte, direct, ablate)
        x, tables, window = self._prepare(byte)
        with torch.no_grad():
            h = self.tower.orient(x, self.state)
            env = self._environment(x, tables, window, h, direct, ablate)
            executor.run(self.tower.relational.r20.controller, env, trace=trace)
        self.commit, self.objective = env.commit_after, env.objective_after
        self._finish(byte)
        return int(env.answer[0]), env

    def _environment(self, x, tables, window, h, direct, ablate) -> R20Env:
        return R20Env(self.tower, x, tables.pages, tables=tables, h=h, window=window, memory=self.bank,
                      commit=self.commit, ablate=ablate, objective=self.objective,
                      direct=None if direct is None else torch.tensor([direct]))


class PackedTables:
    """Immutable projections of the loaded weights: the publications of a fresh transaction and the copy path."""

    def __init__(self, tower):
        banks = self.banks = tower.relational.r20
        si, act = banks['si'], banks['act']
        cfg = self.cfg = banks.cfg
        with torch.no_grad():
            emb = tower.core.backbone.embed.weight.detach()
            everything = torch.arange(256)
            si_byte = si.byte(emb, everything)
            self.window = si.window(torch.cat((si_byte, torch.ones(256, 1)), 1))
            self.similarity = si_byte @ si.count_code.weight[0]            # reads == 0
            weight, bias = si.resources.weight, si.resources.bias
            fresh = torch.cat((torch.zeros(3), F.one_hot(torch.tensor(0), 5).float(), torch.zeros(4),
                               torch.tensor([1., 1., 1., 1., 1., 0., 0., 0., 1.]), torch.zeros(1),
                               F.one_hot(torch.tensor(0), 6).float()))
            self.resources_similarity = weight[:, :4].clone()
            self.resources_constant = weight[:, 4:] @ fresh + bias
            if cfg.count_match:
                p = F.softmax(si.count_value(si_byte), -1)
                stated = 1.0 - p[:, 0]                       # P(count > 0 reads) and P(a count) coincide at 0 reads
                w = si.count_features.weight
                self.count = torch.stack([stated[:, None] * (w[:, 4 + j] + w[:, 12 + j]) for j in range(4)])
                self.resources_constant = self.resources_constant + si.count_features.bias
            else:
                self.count = None
            bits = torch.zeros(4, si.relations.in_features)
            bits[1, 15] = bits[3, 15] = 1.0                    # w3 == w2
            bits[2, 16] = bits[3, 16] = 1.0                    # w2 == w1
            self.relations = si.relations(bits) + si.relations2(torch.zeros(si.relations2.in_features))
            self.roles = banks.controller.roles.detach()
            self.copy_byte = tower.act(rms(emb)).argmax(-1)  # the byte Decode returns for a copied byte
            self.keys, self.phi = act.keys.detach(), act.phi


class PackedSession(Session):
    """The reference session with the packed first decision; ``stats`` counts which path each byte took."""

    direct_class = FastDirectPath

    def __init__(self, tower, pages: torch.Tensor, *, tables: PackedTables | None = None, **options):
        super().__init__(tower, pages, **options)
        self.packed = tables or PackedTables(tower)
        self.stats = {'packed': 0, 'full': 0}
        banks = self.packed.banks
        self.controller = banks.controller
        self.probe = R20Env(tower, torch.zeros(1, 1, dtype=torch.long), self.tables.pages, tables=self.tables,
                            h=torch.zeros(1, 1, 128), window=torch.zeros(1, 4, dtype=torch.long),
                            direct=torch.zeros(1, dtype=torch.long))

    def _decide(self, window: list, h: torch.Tensor, ablate: frozenset):
        """SI's first decision on the fresh publications (compacted): ``(operation, hidden, valid)``."""
        p, controller = self.packed, self.controller
        si = p.banks['si']
        bytes_ = [b for b in window if b > 0]
        roles = [0] + [1 + i for i, b in enumerate(window) if b > 0]
        parts = [controller.state0[None]] + [p.window[b][None] for b in bytes_]
        parts.append(si.orientation(rms(h.reshape(1, -1))))
        roles.append(1 + SLOT20['orientation'])
        w = torch.tensor(window)
        resources = p.resources_similarity @ p.similarity[w] + p.resources_constant
        if p.count is not None:
            resources = resources + p.count[0, window[0]] + p.count[1, window[1]] + p.count[2, window[2]] \
                + p.count[3, window[3]]
        parts.append(resources[None])
        roles.append(1 + SLOT20['resources'])
        same32, same21 = window[3] == window[2] and window[3] > 0, window[2] == window[1] and window[2] > 0
        parts.append(p.relations[int(same32) + 2 * int(same21)][None])
        roles.append(1 + SLOT20['relations'])
        x = torch.cat(parts) + p.roles[roles]
        valid = torch.ones(1, len(roles), dtype=torch.bool)
        h_ = controller.stack(x[None], valid)
        logits = controller.op_head(h_[:, 0])[0]
        legal = torch.zeros(len(OPS20), dtype=torch.bool)
        legal[[ACT, OBSERVE, RECALL, WRITE, ERASE, MISS]] = True
        return int(logits.masked_fill(~legal, float('-inf')).argmax()), h_, valid

    def step(self, byte: int, *, direct: int | None = None, ablate: frozenset = frozenset(),
             trace: list | None = None) -> tuple:
        direct = self._direct(byte, direct, ablate)
        x, tables, window = self._prepare(byte)
        with torch.no_grad():
            h = self.tower.orient(x, self.state)
            if not ablate and trace is None:
                op, hidden, valid = self._decide(window[0].tolist(), h, ablate)
                if op == ACT:
                    self.stats['packed'] += 1
                    answer = self._copy(window, hidden, valid, direct)
                    self._finish(byte)
                    return answer, None
            self.stats['full'] += 1
            env = self._environment(x, tables, window, h, direct, ablate)
            executor.run(self.controller, env, trace=trace)
        self.commit, self.objective = env.commit_after, env.objective_after
        self._finish(byte)
        return int(env.answer[0]), env

    def _copy(self, window: torch.Tensor, hidden: torch.Tensor, valid: torch.Tensor, direct: int) -> int:
        """ACT on a fresh transaction: only visible bytes and the direct path's byte can be copied."""
        p = self.packed
        act = p.banks['act']
        u = self.controller.destination('act', hidden, valid)
        probe = self.probe
        probe.window[0] = window[0]
        probe.direct[0] = direct
        rows = torch.zeros(1, dtype=torch.long)
        content, mask = probe.candidates(rows)
        keys = p.keys[None] + p.phi(probe.features(rows, content, mask))
        point = torch.einsum('mk,mck->mc', act.query(u), keys).masked_fill(~mask, -1e9)
        if self.cfg_compute == 'act':
            point = torch.cat((point, act.computed(u).to(point.dtype)), 1)
        picked = int(point.argmax(-1))
        if picked >= C20:                                      # a computed byte: run the compute head
            computed = probe._compute(rows, u)
            answer = int(self.tower.act(rms(computed)).argmax(-1)[0])
        else:
            answer = int(p.copy_byte[content[0, picked, 0]])
        keep = bool(act.retain(u)[0, 0] > 0)
        none = torch.full((1,), -1)
        no = torch.zeros(1, dtype=torch.bool)
        self.bank.step(none, none, no, no, probe.emb[torch.zeros(1, dtype=torch.long)].float(), none, none)
        if keep:
            self.commit = torch.tensor([answer])
        return answer

    @property
    def cfg_compute(self) -> str:
        return self.packed.cfg.compute
