"""The trainable faculty interfaces of the native control path: each owner builds its own inputs from what it
may observe and speaks its destination's native contract.

=========== =====================================================================================================
owner       responsibility -> native output
=========== =====================================================================================================
orient      is control needed; the request representation r (window bytes, orientation, recalled byte)
memory      ERSA bank gates and operand sources at every byte
composer    HARP query: two 8-byte key segments, each a pointer over visible bytes or a literal byte
observe     the selected record -> status class, attributes, evidence vector for APRA
apra        fusion of evidence with hypothesis and request, and the hypothesis update gates
decide      next operation: query, store, refine, revise, finish, unresolved
revision    a bounded orientation change from orientation, hypothesis, evidence, APRA correction and request
output      the answer: copy one visible byte, or the computed latent
compute     relation over stored operands -> latent for the frozen Decode
=========== =====================================================================================================
"""
from __future__ import annotations

import dataclasses

import torch
from torch import nn
from torch.nn import functional as F

from ..config import DIM
from ..tower import seeded

WINDOW = 4
STATUSES, OPERATIONS = 7, 6
APRA_VARIANTS = ('anchored', 'recursive', 'gated', 'successor', 'interpretation')


@dataclasses.dataclass(frozen=True)
class NativeConfig:
    width: int = 64
    byte: int = 16
    slots: int = 4
    compute: int = 192
    counter: bool = False                 # decide and output compare the read count with the window bytes
    depth: int = 0                        # residual blocks in every owner's network
    compute_depth: int = 0                # further residual blocks in the relation computation
    shared_projections: bool = False      # one byte and one orientation projection for all owners (compact arm)
    apra: str = 'successor'
    addressing: str = 'slots'
    max_reads: int = 16
    max_events: int = 48
    version: int = 1

    def __post_init__(self):
        if self.apra not in APRA_VARIANTS or self.addressing not in ('slots', 'modulo') or self.slots < 1:
            raise ValueError('invalid native control configuration')

    @property
    def candidates(self) -> int:
        return 16 + 2 * self.slots

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# capacity is added through width and depth; nothing else changes between the arms. Totals with R13 compact
# (250,185): compact 275,011; distributed 725,419; expanded 1,190,539; large 11.5M; xl 48.8M.
BUDGETS = {'compact': dict(width=8, byte=5, compute=12, shared_projections=True),
           'distributed': dict(),
           'expanded': dict(width=96, byte=24, compute=320),
           'large': dict(width=192, byte=32, compute=512, depth=3, compute_depth=1),
           'xl': dict(width=320, byte=48, compute=1024, depth=4, compute_depth=2)}


class _Block(nn.Module):
    """A pre-normalized residual block; starts as the identity, so depth starts where the shallow network does."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up, self.down = nn.Linear(width, 2 * width), nn.Linear(2 * width, width)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(self.norm(x))))


def _mlp(inputs: int, width: int, outputs: int, depth: int = 0) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), *[_Block(width) for _ in range(depth)],
                         nn.Linear(width, outputs))


class NativeInterfaces(nn.Module):
    OWNERS = ('orient', 'memory', 'composer', 'observe', 'apra', 'decide', 'revision', 'output', 'compute')

    def __init__(self, config: NativeConfig):
        super().__init__()
        self.config = config
        w, b, S, C = config.width, config.byte, config.slots, config.candidates
        byte_owners = ('orient', 'memory', 'composer', 'observe', 'output', 'compute')
        h_owners = ('orient', 'memory', 'composer', 'decide', 'revision', 'output')
        if config.shared_projections:
            shared_byte, shared_h = nn.Linear(DIM, b, bias=False), nn.Linear(DIM, w)
            self.byte = nn.ModuleDict({k: shared_byte for k in byte_owners})
            self.h = nn.ModuleDict({k: shared_h for k in h_owners})
        else:
            self.byte = nn.ModuleDict({k: nn.Linear(DIM, b, bias=False) for k in byte_owners})
            self.h = nn.ModuleDict({k: nn.Linear(DIM, w) for k in h_owners})
        extra = 0
        if config.counter:                                  # a learned count-to-byte comparison per window place
            self.byte['decide'] = nn.Linear(DIM, b, bias=False)
            self.count = nn.ModuleDict({k: nn.Embedding(17, b) for k in ('decide', 'output')})
            extra = WINDOW
        D = config.depth
        self.orient = _mlp(WINDOW * b + w + b + 1, w, w + 1, D)
        self.memory = _mlp(3 * b + w, w, 3 + 5 + 3 + 5, D)
        state = w + w + w + STATUSES + (S + 1) + 17                 # r, h0, attr, status, slots, reads
        self.composer = nn.ModuleDict({'state': _mlp(state, w, 2 * w, D), 'literal': nn.Linear(w, 256),
                                       'kind': nn.Embedding(C, w), 'content': nn.Linear(2 * b, w)})
        records = 8 * b + 2 * b + 2 * b + 3                          # value bytes, key heads, query heads, match
        self.observe = nn.ModuleDict({'trunk': nn.Sequential(nn.Linear(records, 2 * w), nn.GELU(),
                                                             *[_Block(2 * w) for _ in range(D)],
                                                             nn.Linear(2 * w, 2 * w), nn.GELU()),
                                      'status': nn.Linear(2 * w, STATUSES), 'attr': nn.Linear(2 * w, w),
                                      'evidence': nn.Linear(2 * w, DIM)})
        self.apra = nn.ModuleDict({'z': nn.Linear(DIM, w, bias=False), 'fuse': nn.Linear(3 * w, DIM),
                                   'gate': nn.Linear(3 * w, 2)})
        decide = w + w + w + w + STATUSES + 1 + 17 + (S + 1) + 1 + 3 + 1 + extra
        self.decide = nn.ModuleDict({'z': nn.Linear(DIM, w, bias=False), 'net': _mlp(decide, w, OPERATIONS, D)})
        self.revision = nn.ModuleDict({'z': nn.Linear(DIM, w, bias=False), 'd': nn.Linear(DIM, w, bias=False),
                                       'net': _mlp(5 * w + STATUSES, w, DIM, D)})
        output = w + w + w + w + STATUSES + (S + 1) + 17 + extra
        self.output = nn.ModuleDict({'z': nn.Linear(DIM, w, bias=False), 'state': _mlp(output, w, w + 1, D),
                                     'kind': nn.Embedding(C, w), 'content': nn.Linear(2 * b, w)})
        pairs = S * (S - 1) // 2
        compute = w + 2 * S * b + S + 2 * pairs + 2 * WINDOW * S + w + w
        k = config.compute
        self.compute = nn.ModuleDict({'z': nn.Linear(DIM, w, bias=False),
                                      'net': nn.Sequential(nn.Linear(compute, k), nn.GELU(), nn.Linear(k, k),
                                                           nn.GELU(),
                                                           *[_Block(k) for _ in range(D + config.compute_depth)],
                                                           nn.Linear(k, DIM))})
        if config.apra == 'interpretation':
            from elpis_tower.components.apra import Interpretation
            self.interpretation = Interpretation(DIM, 256)
            self.interpretation.reset_from_seed(0)
        self.register_buffer('pairs', torch.tensor([(i, j) for i in range(S) for j in range(i + 1, S)],
                                                   dtype=torch.long).reshape(-1, 2), persistent=False)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def by_owner(self) -> dict:
        """Trainable parameters by owner (shared projections are counted under 'shared')."""
        out: dict = {}
        for name, p in self.named_parameters():
            top, rest = name.split('.', 1)
            owner = rest.split('.')[0] if top in ('byte', 'h', 'count') else top
            if self.config.shared_projections and top in ('byte', 'h'):
                owner = 'shared'
            out[owner] = out.get(owner, 0) + p.numel()
        return out

    # ------------------------------------------------------------- shared features
    def bytes_of(self, owner: str, embedding: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.byte[owner](embedding[ids]) * (ids > 0)[..., None]

    # ------------------------------------------------------------- per byte
    def request(self, embedding, h, window, recall, present) -> tuple:
        """``(engage logit, r)`` from the window bytes, orientation and recalled byte."""
        x = torch.cat((self.bytes_of('orient', embedding, window).flatten(1), self.h['orient'](h),
                       self.bytes_of('orient', embedding, recall), present[:, None].float()), -1)
        out = self.orient(x)
        return out[:, 0], out[:, 1:]

    def memory_ops(self, embedding, h, x3) -> dict:
        x = torch.cat((self.bytes_of('memory', embedding, x3).flatten(1), self.h['memory'](h)), -1)
        out = self.memory(x)
        return {'write': out[:, 0], 'erase': out[:, 1], 'read': out[:, 2],
                'key': out[:, 3:8], 'value': out[:, 8:11], 'read_key': out[:, 11:16]}

    # ------------------------------------------------------------- per action
    def compose(self, embedding, r, h0, attr, status, slots_hot, reads_hot, content, mask, *, bias=None,
                identity=None) -> torch.Tensor:
        """Segment logits ``[n, 2, C + 256]``: a visible candidate or a literal byte, for each key segment.
        ``bias [n, 2w]`` (SI) is added to the pre-query state; ``identity`` (R18) adds pointer evidence."""
        state = torch.cat((r, self.h['composer'](h0), attr, status, slots_hot, reads_hot), -1)
        hidden = self.composer['state'](state)
        if bias is not None:
            hidden = hidden + bias
        query = hidden.reshape(len(r), 2, -1)
        keys = self._keys(self.composer, 'composer', embedding, content)
        pointer = self.pointer_scores(embedding, query, keys, hidden, content, identity)
        pointer = pointer.masked_fill(~mask[:, None, :], -1e9)
        return torch.cat((pointer, self.composer['literal'](query)), -1)

    def pointer_scores(self, embedding, query, keys, hidden, content, identity) -> torch.Tensor:
        """Query-key scores ``[n, 2, C]``, plus the identity evidence of ``identity = (module, features)``."""
        if identity is None:
            return torch.einsum('nsw,ncw->nsc', query, keys) * keys.shape[-1] ** -0.5
        module, feats = identity
        if module.mode == 'pointer':
            keys = self.composer['kind'].weight[None] + module.keys(feats[..., :module.used])
        scores = torch.einsum('nsw,ncw->nsc', query, keys) * keys.shape[-1] ** -0.5
        heads = None
        if module.mode == 'dense':
            heads = self.bytes_of('composer', embedding, content[..., :2]).flatten(2)
        return scores + module(hidden, feats, heads)

    def _keys(self, module, owner, embedding, content) -> torch.Tensor:
        heads = self.bytes_of(owner, embedding, content[..., :2]).flatten(2)
        return module['kind'].weight[None] + module['content'](heads)

    def interpret(self, embedding, record, key, top, margin, found) -> tuple:
        """``(status logits, attributes, evidence vector)`` of a selected record."""
        value = self.bytes_of('observe', embedding, record[:, 24:32]).flatten(1)
        stored = self.bytes_of('observe', embedding, record[:, (8, 16)]).flatten(1)
        asked = self.bytes_of('observe', embedding, key[:, (0, 8)]).flatten(1)
        match = torch.stack((top, margin, found.float()), -1)
        x = self.observe['trunk'](torch.cat((value, stored, asked, match), -1))
        return self.observe['status'](x), self.observe['attr'](x), self.observe['evidence'](x)

    def apra_inputs(self, attr, z, r, fused_delta=None, gate_delta=None) -> tuple:
        x = torch.cat((attr, self.apra['z'](z), r), -1)
        fused, gate = self.apra['fuse'](x), self.apra['gate'](x) + x.new_tensor((0.0, 2.0))
        if fused_delta is not None:
            fused = fused + fused_delta
        if gate_delta is not None:
            gate = gate + gate_delta
        return fused, torch.sigmoid(gate)

    def _counted(self, owner, embedding, window, reads_hot) -> tuple:
        """Similarity of each window byte to a learned code of the number of reads made."""
        if not self.config.counter:
            return ()
        code = reads_hot @ self.count[owner].weight
        return ((self.bytes_of(owner, embedding, window) * code[:, None]).sum(-1),)

    def next_operation(self, embedding, window, r, h0, attr, z, status, has, reads_hot, slots_hot, seen, revised_hot,
                       recalled) -> torch.Tensor:
        x = torch.cat((r, self.h['decide'](h0), attr, self.decide['z'](z), status, has[:, None], reads_hot,
                       slots_hot, seen[:, None], revised_hot, recalled[:, None],
                       *self._counted('decide', embedding, window, reads_hot)), -1)
        return self.decide['net'](x)

    def revise(self, h0, z, d, attr, r, status) -> torch.Tensor:
        x = torch.cat((self.h['revision'](h0), self.revision['z'](z), self.revision['d'](d), attr, r, status), -1)
        return self.revision['net'](x)

    def point(self, embedding, window, r, h0, attr, status, slots_hot, reads_hot, z, content, mask, *,
              bias=None) -> torch.Tensor:
        """``[n, C + 1]``: copy the first byte of a visible candidate, or (last) use the computed latent."""
        x = torch.cat((r, self.h['output'](h0), attr, self.output['z'](z), status, slots_hot, reads_hot,
                       *self._counted('output', embedding, window, reads_hot)), -1)
        out = self.output['state'](x)
        if bias is not None:
            out = out + bias
        keys = self._keys(self.output, 'output', embedding, content)
        pointer = torch.einsum('nw,ncw->nc', out[:, :-1], keys) * keys.shape[-1] ** -0.5
        return torch.cat((pointer.masked_fill(~mask, -1e9), out[:, -1:]), -1)

    def relation(self, embedding, r, slots, nslot, window, attr, z) -> torch.Tensor:
        """The computed latent from stored operands (their value bytes), their similarities and the request."""
        S = self.config.slots
        n = len(r)
        value = slots[:, :, :2]                                                      # [n, S, 2] bytes
        content = self.bytes_of('compute', embedding, value).flatten(1)
        occupied = (torch.arange(S)[None, :] < nslot[:, None]).float()
        unit = F.normalize(embedding[value], dim=-1) * occupied[:, :, None, None]     # [n, S, 2, D]
        i, j = self.pairs[:, 0], self.pairs[:, 1]
        pairwise = (unit[:, i] * unit[:, j]).sum(-1).reshape(n, -1)                  # equality of operands
        asked = F.normalize(embedding[window], dim=-1) * (window > 0)[..., None]      # [n, W, D]
        against = torch.einsum('nwd,nsvd->nwsv', asked, unit).reshape(n, -1)
        x = torch.cat((r, content, occupied, pairwise, against, attr, self.compute['z'](z)), -1)
        return self.compute['net'](x)


def attach(tower, config: NativeConfig, *, seed: int | None = None, r17=None) -> NativeInterfaces:
    """Build the interfaces deterministically under ``tower.relational.native``. ``r17`` (an ``R17Config``) adds
    the opt-in R17 routing modules from their own seeded stream, after every R16 module."""
    if tower.relational is None:
        raise ValueError('native control needs the relational substrate (the direct path)')
    seed = tower.config.seed if seed is None else seed
    with seeded(seed, 'relational-r16'):
        module = NativeInterfaces(config)
    if r17 is not None:
        from .r17 import additions
        additions(module, r17, seed)
    tower.relational.native = module.to(tower.device, tower.dtype)
    tower.authority.capture()
    return tower.relational.native
