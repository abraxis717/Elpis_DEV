"""R17 opt-in component routing and recurrent evidence selection, on top of the R16 native control.

``R17Config`` is separate from ``NativeConfig``: a tower built without it is byte-identical to R16 (parameters,
initialization stream, serialization and execution). Every addition is owned by its destination (composer, decide,
output, apra) or by the shared event reader, is built from its own seeded stream after the R16 modules, and starts
as an exact no-op (zero-initialized additive path) unless stated.

Cheap controls (D): a destination-owned projection of the latest valid APRA hypothesis into the composer state
(``composer_z``), a full-segment candidate encoder (``segment``), factored stopping (``stop``) and an explicit
recall-validity input (``recall_valid``).

Event reader (E): up to eight width-``w`` rows of accepted facts (request, ERSA recall, current record, previous
record, APRA hypothesis, APRA correction, retained bindings, revision), each encoded once per accepted change, read
by a destination query immediately before the composer forms its segment queries and before the decision router
scores operations. ``attention`` swaps the reader for one shared attention block over the same rows.
"""
from __future__ import annotations

import dataclasses

import torch
from torch import nn
from torch.nn import functional as F

from ..config import DIM
from ..tower import seeded

ROWS = ('request', 'recall', 'current', 'previous', 'hypothesis', 'correction', 'binding', 'revision')
REQUEST, RECALL, CURRENT, PREVIOUS, HYPOTHESIS, CORRECTION, BINDING, REVISION = range(8)
K = len(ROWS)
ACCESS = {'composer': (REQUEST, RECALL, CURRENT, PREVIOUS, HYPOTHESIS, BINDING),
          'decide': (REQUEST, CURRENT, HYPOTHESIS, CORRECTION, BINDING, REVISION)}
FIXED = {'composer': HYPOTHESIS, 'decide': CURRENT}             # predeclared fixed sources (arm 01)
HISTORY = (PREVIOUS, BINDING, REVISION)
CHOICES = {'composer_z': ('none', 'z', 'r', 'zshuf'), 'segment': ('two', 'full'), 'stop': ('joint', 'factored'),
           'reader': ('none', 'composer', 'decide', 'both'),
           'mix': ('static', 'conditional', 'mean', 'last', 'concat', 'fixed'), 'condition': ('objective', 'state'),
           'access': ('all', 'typed'), 'gate': ('none', 'constant', 'scalar', 'grouped', 'head'),
           'layout': ('full', 'current', 'nohistory', 'grouped'), 'anchor': ('none', 'blend', 'first', 'current'),
           'rms': ('off', 'pre', 'post', 'sandwich'),
           'attention': ('none', 'block', 'noff', 'onequery', 'noattn'),
           'expert': ('none', 'pair', 'narrow', 'matched'), 'count_view': ('onehot', 'window', 'hidden')}


@dataclasses.dataclass(frozen=True)
class R17Config:
    composer_z: str = 'none'
    segment: str = 'two'
    stop: str = 'joint'
    recall_valid: bool = False
    reader: str = 'none'
    mix: str = 'static'
    condition: str = 'objective'
    typed_keys: bool = False
    access: str = 'all'
    gate: str = 'scalar'
    layout: str = 'full'
    anchor: str = 'none'
    rms: str = 'off'
    key_norm: bool = True
    rank: int = 8
    attention: str = 'none'
    kv_heads: int = 1
    expert: str = 'none'
    expert_rank: int = 16
    count_view: str = 'onehot'          # decision router: the read counter, or only its match with window bytes

    def __post_init__(self):
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f'invalid R17 option {name}={getattr(self, name)!r}')
        if self.kv_heads not in (1, 2) or self.rank < 1:
            raise ValueError('invalid R17 reader geometry')

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @property
    def consumers(self) -> tuple:
        return ('composer', 'decide') if self.reader == 'both' else () if self.reader == 'none' else (self.reader,)

    @property
    def uses_rows(self) -> bool:
        return self.reader != 'none'


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def masked_softmax(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Softmax over valid entries of the last dimension; all-invalid rows get zero weights."""
    any_valid = valid.any(-1, keepdim=True)
    safe = torch.where(valid, scores, torch.full_like(scores, float('-inf')))
    safe = torch.where(any_valid, safe, torch.zeros_like(safe))
    return torch.softmax(safe, -1) * valid


def sanitize(X: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return torch.where(valid[..., None], torch.nan_to_num(X.float(), nan=0.0, posinf=0.0, neginf=0.0),
                       torch.zeros_like(X, dtype=torch.float32))


def _zero(module: nn.Module) -> nn.Module:
    with torch.no_grad():
        for p in module.parameters():
            p.zero_()
    return module


def _small(module: nn.Linear, std: float = 1e-2) -> nn.Linear:
    nn.init.normal_(module.weight, std=std)
    return module


class Reader(nn.Module):
    """One destination's read of the event rows: ``out = u + gate(u) * Bo(Ao(v))`` with ``v`` a masked,
    query-weighted mixture of the raw row values (keys are RMS-normalized with a learned gain)."""

    def __init__(self, width: int, cond: int, cfg: R17Config):
        super().__init__()
        self.cfg, self.width = cfg, width
        heads = 4 if cfg.gate == 'head' else 1
        self.heads = heads
        self.q0 = nn.Parameter(torch.zeros(width))
        self.gain = nn.Parameter(torch.ones(width))
        if cfg.mix == 'conditional':
            self.Aq = _small(nn.Linear(cond, cfg.rank, bias=False), 1.0 / cond ** 0.5)
            self.Bq = _small(nn.Linear(cfg.rank, width, bias=False), 0.1)
        if cfg.typed_keys:
            self.types = nn.Parameter(torch.zeros(K, width))
        if cfg.mix == 'concat':          # budget-matched control: all rows in, no selection (rank 4 ~ the
            self.concat = nn.Sequential(nn.Linear(K * width + K, 4, bias=False), nn.GELU(),       # conditional
                                        _small(nn.Linear(4, width, bias=False), 0.1))              # reader)
        else:
            self.Ao = nn.Linear(width, cfg.rank, bias=False)
            self.Bo = _small(nn.Linear(cfg.rank, width, bias=False))
        outputs = {'scalar': 1, 'grouped': 4, 'head': 4}.get(cfg.gate)
        if outputs:
            self.g = nn.Linear(width, outputs, bias=False)
        if cfg.gate == 'constant':
            self.c = nn.Parameter(torch.zeros(()))

    def scale(self, u: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        gate = self.cfg.gate
        if gate == 'none':
            return delta
        if gate == 'constant':
            return torch.sigmoid(self.c) * delta
        g = torch.sigmoid(self.g(u))
        if gate == 'scalar':
            return g * delta
        return g.repeat_interleave(self.width // g.shape[1], 1) * delta

    def forward(self, u, X, valid, cond, recency, access=None, fixed=None, trace=None) -> torch.Tensor:
        cfg = self.cfg
        if access is not None:
            valid = valid & access
        X = sanitize(X, valid)
        has = valid.any(-1)
        head = self.width // self.heads
        keys = (rms(X.reshape(*X.shape[:2], self.heads, head)).reshape(X.shape) if cfg.key_norm else X)
        keys = keys * self.gain.float()
        if cfg.typed_keys:
            keys = keys + self.types.float()[None]
        q = self.q0.float().expand(len(u), -1)
        if cfg.mix == 'conditional':
            c = rms(cond) if cfg.rms in ('pre', 'sandwich') else cond
            q = q + self.Bq(self.Aq(c)).float()
        if cfg.mix in ('mean',):
            weights = valid.float() / valid.float().sum(-1, keepdim=True).clamp_min(1)
        elif cfg.mix == 'last':
            stamp = torch.where(valid, recency, torch.full_like(recency, -1))
            weights = F.one_hot(stamp.argmax(-1), K).float() * has[:, None]
        elif cfg.mix == 'fixed':
            weights = F.one_hot(torch.full((len(u),), fixed), K).float() * valid[:, fixed:fixed + 1]
            has = valid[:, fixed]
        elif cfg.mix != 'concat':
            if self.heads == 1:
                weights = masked_softmax(torch.einsum('nd,nkd->nk', q, keys), valid)
            else:
                qh = q.reshape(len(u), self.heads, head)
                kh = keys.reshape(len(u), K, self.heads, head)
                weights = masked_softmax(torch.einsum('nhd,nkhd->nhk', qh, kh), valid[:, None].expand(-1, self.heads, -1))
        if cfg.mix == 'concat':
            v = self.concat(torch.cat((X.flatten(1), valid.float()), 1))
        elif self.heads == 1 or cfg.mix in ('mean', 'last', 'fixed'):
            v = torch.einsum('nk,nkd->nd', weights, X)
        else:
            v = torch.einsum('nhk,nkhd->nhd', weights, X.reshape(len(u), K, self.heads, head)).reshape(len(u), -1)
        delta = v.to(u.dtype) if cfg.mix == 'concat' else self.Bo(self.Ao(v.to(u.dtype)))
        if cfg.rms in ('post', 'sandwich'):
            delta = rms(delta).to(u.dtype)
        out = u + self.scale(rms(u).to(u.dtype) if cfg.rms in ('pre', 'sandwich') else u, delta)
        if trace is not None:
            trace.append({'weights': weights.detach() if cfg.mix != 'concat' else None, 'valid': valid,
                          'step_norm': out.detach().norm(dim=-1)})
        return torch.where(has[:, None], out, u)


class Block(nn.Module):
    """One shared attention block over the rows (arm 07): four 16-wide query heads, one or two key/value heads,
    per-query-head sigmoid gate, a compact SwiGLU. ``noattn`` replaces attention by the masked mean."""

    def __init__(self, width: int, cfg: R17Config):
        super().__init__()
        self.cfg = cfg
        self.nq = 1 if cfg.attention == 'onequery' else 4
        self.nkv = 1 if cfg.attention == 'onequery' else cfg.kv_heads
        d = width // 4
        self.d = d
        if cfg.attention != 'noattn':
            self.q = nn.Linear(width, self.nq * d, bias=False)
            self.k = nn.Linear(width, self.nkv * d, bias=False)
            self.v = nn.Linear(width, self.nkv * d, bias=False)
            self.g = nn.Linear(width, self.nq, bias=False)
        self.o = _small(nn.Linear(self.nq * d if cfg.attention != 'noattn' else width, width, bias=False))
        if cfg.attention != 'noff':
            hidden = width * 3 // 2
            self.gate = nn.Linear(width, hidden, bias=False)
            self.up = nn.Linear(width, hidden, bias=False)
            self.down = _small(nn.Linear(hidden, width, bias=False))

    def forward(self, u, X, valid, trace=None) -> torch.Tensor:
        X = sanitize(X, valid)
        has = valid.any(-1)
        x = rms(u).to(u.dtype)
        if self.cfg.attention == 'noattn':
            pooled = X.sum(1) / valid.float().sum(-1, keepdim=True).clamp_min(1)
            out = u + self.o(pooled.to(u.dtype))
        else:
            n, d = len(u), self.d
            q = rms(self.q(x).reshape(n, self.nq, d))
            k = rms(self.k(X).reshape(n, K, self.nkv, d))
            v = self.v(X).reshape(n, K, self.nkv, d)
            group = self.nq // self.nkv
            k, v = k.repeat_interleave(group, 2), v.repeat_interleave(group, 2)
            scores = torch.einsum('nhd,nkhd->nhk', q, k) / d ** 0.5
            weights = masked_softmax(scores, valid[:, None].expand(-1, self.nq, -1))
            y = torch.einsum('nhk,nkhd->nhd', weights, v.float()).to(u.dtype)
            y = y * torch.sigmoid(self.g(x))[..., None]
            out = u + self.o(y.reshape(n, -1))
            if trace is not None:
                trace.append({'weights': weights.detach(), 'valid': valid, 'step_norm': out.detach().norm(dim=-1)})
        if self.cfg.attention != 'noff':
            h = rms(out).to(u.dtype)
            out = out + self.down(F.silu(self.gate(h)) * self.up(h))
        return torch.where(has[:, None], out, u)


class Encoders(nn.Module):
    """Source encoders: each row's accepted fact into the shared width; existing width-``w`` features pass through."""

    def __init__(self, width: int, byte: int, slots: int):
        super().__init__()
        self.recall = nn.Linear(byte, width, bias=False)
        self.status = nn.Linear(7, width, bias=False)
        self.hypothesis = nn.Linear(DIM, width, bias=False)
        self.correction = nn.Linear(DIM, width, bias=False)
        self.binding = nn.Linear(slots * (2 * byte) + slots, width, bias=False)
        self.revision = nn.Linear(DIM, width, bias=False)


def additions(nat, cfg: R17Config, seed: int) -> None:
    """Register the R17 parameters on the native interfaces (own seeded stream, after every R16 module)."""
    conf = nat.config
    w, b, S = conf.width, conf.byte, conf.slots
    with seeded(seed, 'relational-r17'):
        if cfg.composer_z != 'none':
            nat.composer['z17'] = _zero(nn.Linear(2 * DIM // 2 + 1, w))          # [z or (r, r), valid]
        if cfg.composer_z == 'r' and w * 2 != DIM:
            raise ValueError('the equally sized r projection needs width 64')
        if cfg.segment == 'full':
            nat.composer['segment'] = _zero(nn.Linear(6 * b, w, bias=False))      # bytes 2..7 of each candidate
        if cfg.recall_valid:
            nat.composer['present'] = _zero(nn.Linear(1, w))
            nat.output['present'] = _zero(nn.Linear(1, w))
        if cfg.stop == 'factored':
            suff = w + w + w + w + 7 + (S + 1) + 1 + 1 + 3 + 1 + 4
            nat.decide['suff'] = nn.Sequential(nn.Linear(suff, w), nn.GELU(), _small(nn.Linear(w, 1, bias=False), 0.1))
        if cfg.stop == 'factored' or cfg.count_view == 'window':
            nat.decide['count_byte'] = nn.Linear(DIM, b, bias=False)
            nat.decide['count_code'] = nn.Embedding(17, b)
        if cfg.count_view == 'window':
            nat.decide['count_in'] = _zero(nn.Linear(4, w, bias=False))
        if cfg.anchor != 'none':
            nat.apra['anchor'] = nn.ParameterList([nn.Parameter(torch.tensor(-2.0))])
        if cfg.expert != 'none':
            r = cfg.expert_rank
            make = lambda rank: nn.Sequential(nn.Linear(w, rank), nn.GELU(), _zero(nn.Linear(rank, w)))   # noqa: E731
            if cfg.expert == 'pair':
                nat.composer['experts'] = nn.ModuleList([make(r), make(r)])
                nat.composer['route'] = _zero(nn.Linear(w, 2))
            else:
                nat.composer['experts'] = nn.ModuleList([make(r if cfg.expert == 'narrow' else 2 * r)])
        if cfg.uses_rows:
            nat.reader = nn.ModuleDict({'encode': Encoders(w, b, S)})
            if cfg.attention != 'none':
                nat.reader['block'] = Block(w, cfg)
            else:
                for name in cfg.consumers:
                    nat.reader[name] = Reader(w, w, cfg)
    nat.r17 = cfg


class Rows:
    """The event rows of one batch of actions: encoded once per accepted change, with validity, dependency version
    and the read that produced each row. Transaction scratch: nothing persists across bytes."""

    def __init__(self, nat, cfg: R17Config, emb, n: int):
        w = nat.config.width
        self.nat, self.cfg, self.emb = nat, cfg, emb
        self.X = emb.new_zeros(n, K, w)
        self.valid = torch.zeros(n, K, dtype=torch.bool)
        self.version = torch.zeros(n, K, dtype=torch.long)
        self.origin = torch.full((n, K), -1, dtype=torch.long)       # read index that produced the row
        self.recency = torch.full((n, K), -1, dtype=torch.long)
        self.clock = 0

    def put(self, row: int, rows: torch.Tensor, value: torch.Tensor, valid: torch.Tensor, origin) -> None:
        self.clock += 1
        where = (rows, torch.full_like(rows, row))
        self.X = self.X.index_put(where, value.to(self.X.dtype))
        self.valid[rows, row] = valid
        self.version[rows, row] += 1
        self.origin[rows, row] = origin
        self.recency[rows, row] = self.clock

    def drop(self, row: int, rows: torch.Tensor) -> None:
        self.valid[rows, row] = False
        self.version[rows, row] += 1

    def encode_recall(self, recall, present) -> torch.Tensor:
        enc = self.nat.reader['encode']
        return enc.recall(self.nat.bytes_of('composer', self.emb, recall))

    def encode_record(self, attr, status) -> torch.Tensor:
        return attr + self.nat.reader['encode'].status(status)

    def encode_binding(self, slots, nslot) -> torch.Tensor:
        S = self.nat.config.slots
        content = self.nat.bytes_of('composer', self.emb, slots[:, :, :2]).flatten(1)
        occupied = (torch.arange(S)[None, :] < nslot[:, None]).float()
        return self.nat.reader['encode'].binding(torch.cat((content, occupied), 1))

    def vector(self, name: str, value: torch.Tensor) -> torch.Tensor:
        return getattr(self.nat.reader['encode'], name)(value)

    def read(self, consumer: str, u: torch.Tensor, cond: torch.Tensor, rows: torch.Tensor, trace=None):
        cfg = self.cfg
        X, valid = self.X[rows], self.valid[rows]
        if cfg.layout == 'current':
            keep = torch.zeros(K, dtype=torch.bool)
            keep[[REQUEST, CURRENT, HYPOTHESIS]] = True
            valid = valid & keep
        elif cfg.layout == 'nohistory':
            keep = torch.ones(K, dtype=torch.bool)
            keep[PREVIOUS] = False
            valid = valid & keep
        if cfg.attention != 'none':
            return self.nat.reader['block'](u, X, valid, trace)
        access = None
        if cfg.access == 'typed':
            access = torch.zeros(K, dtype=torch.bool)
            access[list(ACCESS[consumer])] = True
        module = self.nat.reader[consumer]
        recency = self.recency[rows]
        if cfg.layout == 'grouped':                               # current facts and history read separately
            history = torch.zeros(K, dtype=torch.bool)
            history[list(HISTORY)] = True
            u = module(u, X, valid & ~history, cond, recency, access, FIXED[consumer], trace)
            return module(u, X, valid & history, cond, recency, access, FIXED[consumer], trace)
        return module(u, X, valid, cond, recency, access, FIXED[consumer], trace)


# ------------------------------------------------------------------ the two consumers
def candidate_keys(nat, cfg, emb, content) -> torch.Tensor:
    keys = nat._keys(nat.composer, 'composer', emb, content)
    if cfg.segment == 'full':
        tail = nat.bytes_of('composer', emb, content[..., 2:8]).flatten(2)
        keys = keys + nat.composer['segment'](tail)
    return keys


def compose(nat, cfg, emb, r, h0, attr, status, slots_hot, reads_hot, content, mask, *, z=None, z_valid=None,
            present=None, rows=None, at=None, trace=None, bias=None, identity=None) -> torch.Tensor:
    h = nat.h['composer'](h0)
    state = torch.cat((r, h, attr, status, slots_hot, reads_hot), -1)
    net = nat.composer['state']
    hidden = net[0](state)
    summary = None
    if rows is not None and cfg.condition == 'state':            # the destination's state without the request
        summary = net[1](net[0](torch.cat((torch.zeros_like(r), h, attr, status, slots_hot, reads_hot), -1)))
    if cfg.composer_z != 'none':
        source = torch.cat((r, r), -1) if cfg.composer_z == 'r' else z * z_valid[:, None]
        valid = torch.ones_like(z_valid) if cfg.composer_z == 'r' else z_valid
        hidden = hidden + nat.composer['z17'](torch.cat((source, valid[:, None].float()), -1))
    if cfg.recall_valid:
        hidden = hidden + nat.composer['present'](present[:, None].float())
    hidden = net[1](hidden)
    if cfg.expert != 'none':
        hidden = hidden + specialists(nat, cfg, hidden, trace)
    if rows is not None and 'composer' in cfg.consumers:        # the query is formed from the summary u
        hidden = rows.read('composer', hidden, hidden if summary is None else summary, at, trace)
    for layer in net[2:]:
        hidden = layer(hidden)
    if bias is not None:
        hidden = hidden + bias
    query = hidden.reshape(len(r), 2, -1)
    keys = candidate_keys(nat, cfg, emb, content)
    pointer = nat.pointer_scores(emb, query, keys, hidden, content, identity)
    pointer = pointer.masked_fill(~mask[:, None, :], -1e9)
    return torch.cat((pointer, nat.composer['literal'](query)), -1)


def specialists(nat, cfg, hidden: torch.Tensor, trace=None) -> torch.Tensor:
    experts = nat.composer['experts']
    if cfg.expert != 'pair':
        return experts[0](hidden)
    logits = nat.composer['route'](hidden)
    soft = F.softmax(logits, -1)
    hard = F.one_hot(logits.argmax(-1), 2).float()
    weight = hard + soft - soft.detach()                          # forward top-1, straight-through gradient
    out = torch.stack([e(hidden) for e in experts], 1)
    if trace is not None:
        trace.append({'expert_load': hard.mean(0).detach(), 'route_entropy': float(
            -(soft * soft.clamp_min(1e-9).log()).sum(-1).mean())})
    return (weight[..., None] * out).sum(1)


def decide(nat, cfg, emb, window, r, h0, attr, z, status, has, reads_hot, slots_hot, seen, revised_hot, recalled, *,
           z_before=None, legal=None, rows=None, at=None, trace=None) -> torch.Tensor:
    """Operation logits (the R16 router, optionally read the event rows and factored into evidence sufficiency
    times a ranking of the other legal operations)."""
    h = nat.h['decide'](h0)
    zp = nat.decide['z'](z)
    shown = reads_hot if cfg.count_view == 'onehot' else reads_hot * 0       # the resource counter, if visible
    x = torch.cat((r, h, attr, zp, status, has[:, None], shown, slots_hot, seen[:, None], revised_hot,
                   recalled[:, None], *nat._counted('decide', emb, window, shown)), -1)
    net = nat.decide['net']
    counted = None
    if 'count_byte' in nat.decide:                                # does a window byte name the number of reads made?
        code = reads_hot @ nat.decide['count_code'].weight
        counted = (nat.decide['count_byte'](emb[window]) * (window > 0)[..., None] * code[:, None]).sum(-1)
    pre = net[0](x)
    if cfg.count_view == 'window':
        pre = pre + nat.decide['count_in'](counted)
    hidden = net[1](pre)
    if rows is not None and 'decide' in cfg.consumers:
        summary = hidden
        if cfg.condition == 'state':
            summary = net[1](net[0](torch.cat((torch.zeros_like(r), x[:, r.shape[1]:]), -1)))
        hidden = rows.read('decide', hidden, summary, at, trace)
    for layer in net[2:]:
        hidden = layer(hidden)
    if cfg.stop != 'factored':
        return hidden
    change = nat.decide['z'](z) - nat.decide['z'](z_before)
    s = nat.decide['suff'](torch.cat((h, attr, zp, change, status, slots_hot, has[:, None], seen[:, None],
                                      revised_hot, recalled[:, None], counted), -1))[:, 0]
    finish = 4
    other = legal.clone()
    other[:, finish] = False
    rank = F.log_softmax(hidden.masked_fill(~other, -1e9), -1)
    out = F.logsigmoid(-s)[:, None] + rank
    out = out.clone()
    out[:, finish] = F.logsigmoid(s)
    return out


def point(nat, cfg, emb, window, r, h0, attr, status, slots_hot, reads_hot, z, content, mask, *, present,
          bias=None) -> torch.Tensor:
    """The R16 output router with the explicit recall-validity input added to its hidden state."""
    x = torch.cat((r, nat.h['output'](h0), attr, nat.output['z'](z), status, slots_hot, reads_hot,
                   *nat._counted('output', emb, window, reads_hot)), -1)
    net = nat.output['state']
    hidden = net[1](net[0](x) + nat.output['present'](present[:, None]))
    for layer in net[2:]:
        hidden = layer(hidden)
    if bias is not None:
        hidden = hidden + bias
    keys = nat._keys(nat.output, 'output', emb, content)
    pointer = torch.einsum('nw,ncw->nc', hidden[:, :-1], keys) * keys.shape[-1] ** -0.5
    return torch.cat((pointer.masked_fill(~mask, -1e9), hidden[:, -1:]), -1)


ADAPTERS = {'count': ('count_view', 'hidden'), 'composer_z': ('composer_z', 'none'), 'segment': ('segment', 'two'), 'reader': ('reader', 'none'),
            'suff': ('stop', 'joint'), 'present': ('recall_valid', False), 'anchor': ('anchor', 'none'),
            'expert': ('expert', 'none')}


def without(cfg: R17Config, ablate) -> R17Config:
    """The configuration with the named adapters bypassed (``adapter:NAME``; their parameters stay unused)."""
    changes = {}
    for item in ablate:
        if item.startswith('adapter:'):
            field, off = ADAPTERS[item.split(':', 1)[1]]
            changes[field] = off
    return dataclasses.replace(cfg, **changes) if changes else cfg


def donors(z: torch.Tensor, reads: torch.Tensor, rows: torch.Tensor) -> tuple:
    """For the shuffled control: each queried row receives another row's hypothesis, preferring a row at the same
    read count; a row without any donor gets an invalid (zeroed) input."""
    out, valid = [], []
    n = len(reads)
    for row in rows.tolist():
        same = [k for k in range(row + 1, row + n) if reads[k % n] == reads[row] and reads[row] > 0]
        other = same or [k for k in range(row + 1, row + n) if reads[k % n] > 0]
        out.append(z[other[0] % n] if other else torch.zeros_like(z[row]))
        valid.append(bool(other) and bool(reads[row] > 0))
    return torch.stack(out), torch.tensor(valid)
