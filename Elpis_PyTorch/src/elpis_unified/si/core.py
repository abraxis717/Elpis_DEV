"""The SI substrate and its per-action context.

SI reads *publications*: typed tokens built from native state that stays authoritative in the engine (record,
hypothesis, operand slots, recall, budgets, decode availability). It keeps its own recurrent state (and optionally a
bounded history of accepted states), transforms the token set with shared blocks, and addresses each destination
with a query whose read becomes a residual in that faculty's native contract. Native values are never replaced:
every residual is added to what the faculty's own interface computes, and starts at zero.

Ownership (see ``si.ownership``): the encoders into the common representation, the blocks, attention, depth and
history belong to the shared substrate ``si``; each adapter that writes into a native contract belongs to the
faculty it stimulates.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..config import DIM
from .attention import BlockAttnRes, DestinationRead, rms
from .blocks import AttentionBlock, CellBlock, DenseBlock, RMSNorm
from .config import SIConfig

SOURCES = ('si', 'objective', 'ersa', 'harp', 'apra', 'previous', 'operand0', 'operand1', 'operand2', 'operand3',
           'pending', 'decode')
INDEX = {name: i for i, name in enumerate(SOURCES)}
HISTORY_TYPE = len(SOURCES)
TYPES = len(SOURCES) + 1
READS = ('decide', 'composer', 'apra', 'output', 'compute', 'revision', 'dispatch')     # destination queries
OWN_TOKEN = {'decide': 'pending', 'composer': 'harp', 'apra': 'apra', 'output': 'decode', 'compute': 'operand0',
             'revision': 'apra', 'dispatch': 'pending'}                                  # the 'direct' control


def _zero(module: nn.Module) -> nn.Module:
    with torch.no_grad():
        for p in module.parameters():
            p.zero_()
    return module


class SICore(nn.Module):
    def __init__(self, cfg: SIConfig, width: int, byte: int, slots: int, candidates: int,
                 dense_hidden: int | None = None):
        super().__init__()
        self.cfg, self.slots, self.candidates = cfg, slots, candidates
        w = cfg.width
        S, C = slots, candidates
        # the common representation: how publications enter SI (shared substrate)
        self.byte = nn.Linear(DIM, byte, bias=False)
        self.encode = nn.ModuleDict({
            'objective': nn.Linear(width + DIM, w), 'ersa': nn.Linear(byte + 1, w),
            'harp': nn.Linear(7 + width + DIM + 2, w), 'apra': nn.Linear(3 * DIM, w), 'previous': nn.Linear(DIM, w),
            'operand': nn.Linear(2 * byte + 1, w), 'pending': nn.Linear(6 + 17 + 3 + 1 + 1 + 3, w),
            'decode': nn.Linear(C + 1 + (S + 1) + byte + 1, w)})
        self.types = nn.Parameter(torch.randn(TYPES, w) * 0.1)
        self.state0 = nn.Parameter(torch.zeros(w))
        self.age = nn.Parameter(torch.randn(cfg.history, w) * 0.1) if cfg.history else None
        tokens = len(SOURCES) + cfg.history
        if cfg.attention == 'dense':
            hidden = dense_hidden or cfg.dense_hidden or max(8, (4 * w * w) // (tokens * w))
            self.blocks = nn.ModuleList([DenseBlock(cfg, tokens, hidden) for _ in range(cfg.blocks)])
        elif cfg.attention == 'gru':
            self.blocks = nn.ModuleList([CellBlock(cfg) for _ in range(cfg.blocks)])
        else:
            self.blocks = nn.ModuleList([AttentionBlock(cfg, TYPES) for _ in range(cfg.blocks)])
        if cfg.depth in ('static', 'conditioned'):
            conditioned = cfg.depth == 'conditioned'
            self.depth = nn.ModuleDict({k: BlockAttnRes(w, conditioned) for k in ('attend', 'feed', 'final')})
        else:
            self.depth = None
        if cfg.attention == 'faculty':
            self.read = DestinationRead(w, cfg.heads, cfg.kv_heads, len(READS), cfg.queries == 'destination', TYPES,
                                        cfg.kv == 'component')
        elif cfg.attention == 'direct':
            self.read = nn.ModuleDict({d: nn.Linear(2 * w, w) for d in READS})
        else:
            self.read = nn.ModuleDict({d: nn.Linear(w, w) for d in (READS if cfg.queries == 'destination'
                                                                        else ('shared',))})
        self.read_norm = nn.LayerNorm(w)
        self.final = RMSNorm(w)                    # what is read and carried is normalized, so the state is bounded
        self.halt = nn.Linear(w, 1) if cfg.adaptive else None
        if self.halt is not None:
            nn.init.zeros_(self.halt.weight)
            nn.init.constant_(self.halt.bias, -2.0)
        # the adapters into native contracts (owned by the destination faculty; every one starts as a no-op)
        dests = set(cfg.destinations)
        adapters = {}
        if 'decide' in dests:
            adapters['decide'] = _zero(nn.Linear(w, 6))
        if 'composer' in dests:
            adapters['composer'] = _zero(nn.Linear(w, 2 * width))
        if 'apra' in dests:
            adapters['apra_fused'], adapters['apra_gate'] = _zero(nn.Linear(w, DIM)), _zero(nn.Linear(w, 2))
        if 'output' in dests:
            adapters['output'] = _zero(nn.Linear(w, width + 1))
        if 'compute' in dests:
            adapters['compute'] = _zero(nn.Linear(w, DIM))
        if 'revision' in dests:
            adapters['revision'] = _zero(nn.Linear(w, DIM))
        if cfg.pair:
            adapters['dispatch'] = _zero(nn.Linear(w, 1))
            nn.init.constant_(adapters['dispatch'].bias, -4.0)
            adapters['branch'] = _zero(nn.Linear(w, 2 * width))
            self.branch = nn.Parameter(torch.zeros(2 * width))
        self.adapters = nn.ModuleDict(adapters)

    def context(self, emb, n: int, persisted: dict | None = None, ablate=frozenset(), trace: list | None = None):
        return SIContext(self, emb, n, persisted, ablate, trace)

    def initial_state(self, n: int, dtype) -> dict:
        """The carried state of ``n`` sessions before anything was accepted."""
        H, w = self.cfg.history, self.cfg.width
        return {'s': self.state0.detach().expand(n, w).to(dtype).clone(), 'hist': torch.zeros(n, H, w, dtype=dtype),
                'hvalid': torch.zeros(n, H, dtype=torch.bool), 'answer': torch.zeros(n, dtype=torch.long),
                'answered': torch.zeros(n, dtype=torch.bool)}


class SIContext:
    """One batch of actions: the publication board, SI's recurrent state and history. Transaction-local except for
    the state returned by ``persisted`` (and only when the configuration persists it)."""

    def __init__(self, si: SICore, emb, n: int, persisted: dict | None, ablate, trace):
        cfg = si.cfg
        w = cfg.width
        self.si, self.emb, self.ablate, self.trace = si, emb, ablate, trace
        self.X = [emb.new_zeros(n, w) for _ in SOURCES]          # one column per publication slot
        self.valid = torch.zeros(n, len(SOURCES), dtype=torch.bool)
        self.version = torch.zeros(n, len(SOURCES), dtype=torch.long)
        self.generation = torch.zeros(n, dtype=torch.long)             # revisions seen by each row
        self.stamp = torch.zeros(n, len(SOURCES), dtype=torch.long)
        H = cfg.history
        if persisted is not None and cfg.persist and 'si_persist' not in ablate:
            self.s = persisted['s']
            self.hist, self.hvalid = persisted['hist'], persisted['hvalid']
            self.answer, self.answered = persisted['answer'], persisted['answered']
        else:
            self.s = si.state0.expand(n, w).to(emb.dtype)
            self.hist = emb.new_zeros(n, H, w)
            self.hvalid = torch.zeros(n, H, dtype=torch.bool)
            self.answer = torch.zeros(n, dtype=torch.long)
            self.answered = torch.zeros(n, dtype=torch.bool)
        self.transforms = torch.zeros(n, dtype=torch.long)             # internal SI transformations per row

    def persisted(self, answer: torch.Tensor, answered: torch.Tensor) -> dict:
        return {'s': self.s, 'hist': self.hist, 'hvalid': self.hvalid, 'answer': answer, 'answered': answered}

    # ------------------------------------------------------------- publications
    def byte(self, ids: torch.Tensor) -> torch.Tensor:
        return self.si.byte(self.emb[ids]) * (ids > 0)[..., None]

    def publish(self, name: str, rows: torch.Tensor, features: torch.Tensor, valid: torch.Tensor | None = None,
                encoder: str | None = None) -> None:
        if not len(rows):
            return
        slot = INDEX[name]
        token = self.si.encode[encoder or name](features) + self.si.types[slot]
        self.X[slot] = self.X[slot].index_copy(0, rows, token.to(self.X[slot].dtype))
        self.valid[rows, slot] = True if valid is None else valid
        self.version[rows, slot] += 1
        self.stamp[rows, slot] = self.generation[rows]

    def invalidate(self, name: str, rows: torch.Tensor) -> None:
        self.valid[rows, INDEX[name]] = False
        self.version[rows, INDEX[name]] += 1

    def revised(self, rows: torch.Tensor) -> None:
        self.generation[rows] += 1

    def publish_objective(self, rows, r, h0) -> None:
        self.publish('objective', rows, torch.cat((r, rms(h0).to(r.dtype)), -1))

    def publish_ersa(self, rows, recall, present) -> None:
        self.publish('ersa', rows, torch.cat((self.byte(recall * present), present[:, None].float()), -1),
                     valid=present.bool())

    def publish_harp(self, rows, status, attr, evidence, has, reads) -> None:
        x = torch.cat((status, attr, rms(evidence).to(attr.dtype), has[:, None].float(),
                       (reads > 0)[:, None].float()), -1)
        self.publish('harp', rows, x, valid=reads > 0)

    def publish_apra(self, rows, z, d, z_before, seen) -> None:
        x = torch.cat((rms(z), rms(d), rms(z - z_before)), -1).to(self.X[0].dtype)
        self.publish('apra', rows, x, valid=seen)
        self.publish('previous', rows, rms(z_before).to(self.X[0].dtype), valid=seen)

    def publish_operands(self, rows, slots, nslot) -> None:
        S = self.si.slots
        for k in range(S):
            held = nslot > k
            x = torch.cat((self.byte(slots[:, k, :2]).flatten(1), held[:, None].float()), -1)
            self.publish(f'operand{k}', rows, x, valid=held, encoder='operand')

    def publish_pending(self, rows, legal, reads, revised, seen, has, refines) -> None:
        hot = lambda v, k: F.one_hot(v.clamp(0, k - 1), k).float()                              # noqa: E731
        x = torch.cat((legal.float(), hot(reads, 17), hot(revised, 3), seen[:, None].float(), has[:, None].float(),
                       hot(refines, 3)), -1)
        self.publish('pending', rows, x)

    def publish_decode(self, rows, mask, nslot) -> None:
        S = self.si.slots
        x = torch.cat((mask.float(), mask.float().mean(-1, keepdim=True),
                       F.one_hot(nslot.clamp(0, S), S + 1).float(),
                       self.byte(self.answer[rows] * self.answered[rows]), self.answered[rows][:, None].float()), -1)
        self.publish('decode', rows, x)

    # ------------------------------------------------------------- transformation
    def _tokens(self, rows: torch.Tensor) -> tuple:
        si, cfg = self.si, self.si.cfg
        s = self.s[rows]
        if 'si_reset_events' in self.ablate:
            s = si.state0.expand(len(rows), cfg.width).to(s.dtype)
        if 'si_shuffle_state' in self.ablate and len(rows) > 1:
            s = s.roll(1, 0)
        x = torch.stack([(s + si.types[0]).to(self.X[0].dtype)] + [c[rows] for c in self.X[1:]], 1)
        valid = self.valid[rows].clone()
        valid[:, 0] = True
        for name in self.ablate:
            if name.startswith('si_source:'):
                valid[:, INDEX[name.split(':', 1)[1]]] = False
            if name.startswith('si_only:'):
                keep = torch.zeros(len(SOURCES), dtype=torch.bool)
                keep[[0, INDEX[name.split(':', 1)[1]]]] = True
                valid = valid & keep
        types = torch.arange(len(SOURCES))
        if cfg.history:
            age = torch.arange(cfg.history - 1, -1, -1)
            hist = self.hist[rows] + si.types[HISTORY_TYPE] + si.age[age][None]
            x = torch.cat((x, hist.to(x.dtype)), 1)
            seen = self.hvalid[rows] & ('si_history' not in self.ablate)
            valid = torch.cat((valid, seen), 1)
            types = torch.cat((types, torch.full((cfg.history,), HISTORY_TYPE)))
        return x, valid, types

    def _combine(self, key: str, completed: list, partial) -> torch.Tensor:
        cfg = self.si.cfg
        mode = 'residual' if 'si_depth' in self.ablate else cfg.depth
        sources = completed if partial is None else completed + [partial]
        if mode in ('static', 'conditioned') and len(sources) > 1:
            return self.si.depth[key](sources[:-1], sources[-1], self.trace)
        if mode == 'recent':
            return sources[-1]
        if mode == 'uniform':
            return torch.stack(sources).mean(0)
        return sum(sources)

    def _run(self, x, valid, types) -> list:
        """The state after each recurrence step (one entry per internal transformation)."""
        cfg = self.si.cfg
        R = 1 if 'si_recurrence' in self.ablate else cfg.recurrence
        states = []
        plain = cfg.depth == 'residual' or 'si_depth' in self.ablate
        completed, state = [x], x
        for i in range(R):
            block = self.si.blocks[i % len(self.si.blocks)]
            mixing = not ('si_attention' in self.ablate or cfg.attention == 'direct')
            if plain:
                if mixing:
                    state = state + block.mix(state, valid, types, self.trace)
                state = state + block.feed(state)
            else:                                                  # upstream composition over completed blocks
                inp = self._combine('attend', completed, None)
                partial = block.mix(inp, valid, types, self.trace) if mixing else torch.zeros_like(x)
                partial = partial + block.feed(self._combine('feed', completed, partial))
                completed = [completed[0]] + (completed[1:] + [partial])[-cfg.depth_blocks:]
                state = self._combine('final', completed[:-1], completed[-1])
            states.append(state)
        return states

    def control(self, rows: torch.Tensor, soft: bool) -> dict:
        """One control evaluation for ``rows``: transform the publications, accept the new SI state and read it for
        every destination. Returns the residual for each native contract (absent destinations are None) and, when
        adaptive recurrence is trained (``soft``), the expected number of transformations per row (``ponder``)."""
        si, cfg = self.si, self.si.cfg
        x, valid, types = self._tokens(rows)
        states = self._run(x, valid, types)
        state = states[-1]
        steps = torch.full((len(rows),), len(states))
        ponder = None
        if si.halt is not None and len(states) > 1:
            p = torch.stack([torch.sigmoid(si.halt(z[:, 0]))[:, 0] for z in states], 1)        # [m, R]
            left = torch.cumprod(torch.cat((torch.ones_like(p[:, :1]), 1 - p[:, :-1]), 1), 1)
            q = torch.cat((p[:, :-1] * left[:, :-1], left[:, -1:]), 1)
            stop = torch.where(p > 0.5, torch.arange(len(states)), len(states) - 1).amin(1)
            stack = torch.stack(states, 1)                                                     # [m, R, K, w]
            hard = stack[torch.arange(len(rows)), stop]
            expected = (q[:, :, None, None] * stack).sum(1)
            state = hard + (expected - expected.detach()) if soft else hard
            steps = stop + 1
            if soft:
                ponder = (q * torch.arange(1, len(states) + 1)).sum(1)
        self.transforms[rows] += steps
        state = si.final(state)                                     # as upstream's norm ahead of its output head
        s = state[:, 0] - si.types[0]
        self.s = self.s.index_copy(0, rows, s.to(self.s.dtype))
        if cfg.history:
            self.hist = self.hist.index_copy(0, rows, torch.cat((self.hist[rows, 1:], s[:, None]), 1))
            self.hvalid[rows] = torch.cat((self.hvalid[rows, 1:], torch.ones(len(rows), 1, dtype=torch.bool)), 1)
        out = self._read(state, valid, types)
        out['ponder'] = ponder
        return out

    def _read(self, x, valid, types) -> dict:
        si, cfg = self.si, self.si.cfg
        s = x[:, 0]
        wanted = [d for d in READS if d in cfg.destinations or (d == 'dispatch' and cfg.pair)]
        if cfg.attention == 'faculty':
            index = torch.tensor([READS.index(d) for d in wanted])
            u = si.read(s, x, valid, types, index, self.trace)
        elif cfg.attention == 'direct':
            u = torch.stack([F.gelu(si.read[d](torch.cat((s, x[:, INDEX[OWN_TOKEN[d]]] *
                                                          valid[:, INDEX[OWN_TOKEN[d]], None]), -1)))
                             for d in wanted], 1)
        else:
            u = torch.stack([F.gelu(si.read[d if d in si.read else 'shared'](s)) for d in wanted], 1)
        u = si.read_norm(u)
        out: dict = {k: None for k in ('decide', 'composer', 'apra_fused', 'apra_gate', 'output', 'compute',
                                       'revision', 'dispatch', 'branch')}
        removed = {a.split(':', 1)[1] for a in self.ablate if a.startswith('si_query:')}
        for i, d in enumerate(wanted):
            if d in removed:
                continue
            names = {'apra': ('apra_fused', 'apra_gate'), 'dispatch': ('dispatch',),
                     'composer': ('composer', 'branch') if cfg.pair else ('composer',)}.get(d, (d,))
            for name in names:
                if name in si.adapters:
                    out[name] = si.adapters[name](u[:, i])
        if self.trace is not None:
            self.trace.append({'residual_norms': {k: float(v.detach().norm(dim=-1).mean()) for k, v in out.items()
                                                  if v is not None}})
        return out
