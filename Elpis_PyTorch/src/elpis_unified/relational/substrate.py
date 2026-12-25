"""The learnable relational substrate: one small network per faculty, shared by every drone.

A faculty substrate reads its typed inputs through input interfaces (one per
input, RMS-normalized and projected to ``width``), adds the embedding of the
relationship it is computing for, applies its block, and emits through that
relationship's head. The block is a dense SwiGLU or a sparse expert bank with
its own router, so *expert* routing (which computation) is separate from
*relational* routing (which destination), which the ``*.route``, ``*.continue``
and ``*.gate`` heads decide.

Every head starts at zero: payloads are zero (queries equal the orientation,
messages and integration vanish) and routers answer 'no', so an untrained
substrate is exactly neutral. Publication gates start closed (``gate_bias``), so
a published result is not washed out by half-open writes while training; an
untrained gate publishes zeros, so neutrality is unaffected.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..config import DIM
from .config import RelationalConfig

GEOMETRY_WIDTH = 128          # the addressed column S k of the four heads, flattened
TEMPORAL_WIDTH = 2            # published signal and its presence

# faculty -> (input interfaces {name: width}, relationship heads {name: output width; 0 = width})
MESSAGES = ('orient.guide', 'decide.correct', 'geometry.condition', 'temporal.condition', 'state.recall')
# the integration's input for each message, each normalized on its own: one large message must not squash
# the others
MESSAGE_INPUTS = ('guide', 'correct', 'geometry', 'temporal', 'recall')


def faculty_layout(config: RelationalConfig) -> dict:
    w, r = config.width, config.register_width
    return {
        'orient': ({'h': DIM}, {'orient.route': 1, 'orient.route.value': 3, 'orient.query': DIM, 'orient.guide': w,
                                'orient.publish': r, 'orient.publish.gate': 1}),
        'observe': ({'code': DIM, 'h': DIM}, {'observe.evidence': DIM, 'observe.publish': r,
                                              'observe.publish.gate': 1, 'observe.stimulate': DIM}),
        'decide': ({'d': DIM, 'z': DIM, 'h': DIM}, {'decide.correct': w, 'decide.continue': 1, 'decide.query': DIM}),
        'act': ({'z': DIM, **{name: w for name in MESSAGE_INPUTS}}, {'act.integrate': DIM}),
        'geometry': ({'a': GEOMETRY_WIDTH}, {'geometry.condition': w}),
        'temporal': ({'s': TEMPORAL_WIDTH}, {'temporal.condition': w}),
        'state': ({'r': r}, {'state.recall': w}),
    }


def relation_of(head: str) -> str:
    return head.removesuffix('.gate').removesuffix('.value')


class Interface(nn.Sequential):
    """``RMSNorm`` then a projection. ``set_calibration`` adds a fixed affine conditioning before them
    (buffers, computed from the frozen faculties; see ``calibration``); without it the arithmetic is R12's."""

    def set_calibration(self, mean: torch.Tensor, matrix: torch.Tensor) -> None:
        self.register_buffer('calibration_mean', mean.clone())
        self.register_buffer('calibration_matrix', matrix.clone())

    def add_bounded_calibration(self, size: int) -> None:
        """R14I: learned per-dimension gain in [0.5, 1.5] and shift of at most half the input's RMS."""
        self.register_parameter('gain', nn.Parameter(torch.zeros(size)))
        self.register_parameter('shift', nn.Parameter(torch.zeros(size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = getattr(self, 'calibration_mean', None)
        if mean is not None:                 # linear, so exact batching computes it item by item
            x = F.linear(x - mean, self.calibration_matrix)          # the matrix is symmetric
        gain = getattr(self, 'gain', None)
        if gain is not None:
            x = bounded_calibration(x, gain, self.shift)
        return super().forward(x)


def bounded_calibration(x: torch.Tensor, gain: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    rms = x.pow(2).mean(-1, keepdim=True).clamp_min(1e-24).sqrt()      # zero inputs keep a zero gradient path
    return x * (1 + 0.5 * torch.tanh(gain)) + 0.5 * torch.tanh(shift) * rms


class DenseBlock(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.out = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor, relation: int) -> torch.Tensor:
        return self.out(F.silu(self.gate(x)) * self.up(x))

    def active_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ExpertBlock(nn.Module):
    """``experts`` SwiGLU experts with a router of their own; ``top_k`` run per row."""

    def __init__(self, width: int, experts: int, hidden: int, top_k: int, relations: int):
        super().__init__()
        self.width, self.hidden, self.experts, self.top_k = width, hidden, experts, top_k
        self.up = nn.Parameter(torch.empty(experts, 2 * hidden, width))
        self.down = nn.Parameter(torch.empty(experts, width, hidden))
        self.router = nn.Linear(width, experts, bias=False)
        self.relation_bias = nn.Parameter(torch.zeros(relations, experts))
        nn.init.normal_(self.up, std=width ** -0.5)
        nn.init.normal_(self.down, std=hidden ** -0.5)
        nn.init.normal_(self.router.weight, std=0.02)
        self.disabled_experts: tuple = ()          # runtime ablation switch
        self.counts = None                         # optional [relations, experts] utilization tally

    def route(self, x: torch.Tensor, relation: int):
        scores = self.router(x) + self.relation_bias[relation]
        if self.disabled_experts:
            scores = scores.index_fill(-1, torch.tensor(self.disabled_experts, device=x.device), float('-inf'))
        values, ids = scores.topk(self.top_k, dim=-1, sorted=True)
        return ids, values.softmax(-1), scores

    def expert(self, x: torch.Tensor, i: int) -> torch.Tensor:
        gate, value = F.linear(x, self.up[i]).chunk(2, -1)
        return F.linear(F.silu(gate) * value, self.down[i])

    def forward(self, x: torch.Tensor, relation: int) -> torch.Tensor:
        ids, p, _ = self.route(x, relation)
        if self.counts is not None:
            self.counts[relation] += torch.bincount(ids.detach().reshape(-1), minlength=self.experts)
        out = torch.zeros_like(x)
        for i in ids.unique().tolist():
            row, slot = (ids == i).nonzero(as_tuple=True)
            out = out.index_add(0, row, self.expert(x.index_select(0, row), i) * p[row, slot, None])
        return out

    def active_parameters(self) -> int:
        per = self.up[0].numel() + self.down[0].numel()
        return self.top_k * per + self.router.weight.numel() + self.relation_bias.shape[1]


class FacultySubstrate(nn.Module):
    def __init__(self, faculty: str, inputs: dict, heads: dict, config: RelationalConfig, sparse: bool):
        super().__init__()
        w = config.width
        self.faculty, self.sparse = faculty, sparse
        self.relations = tuple(dict.fromkeys(relation_of(h) for h in heads))
        self.inputs = nn.ModuleDict({name: Interface(nn.RMSNorm(size, eps=1e-6), nn.Linear(size, w, bias=False))
                                     for name, size in inputs.items()})
        if config.interface_calibration == 'bounded':
            for name, size in inputs.items():
                self.inputs[name].add_bounded_calibration(size)
        self.relation = nn.Parameter(torch.zeros(len(self.relations), w))
        nn.init.normal_(self.relation, std=0.02)
        self.norm = nn.RMSNorm(w, eps=1e-6)
        self.block = ExpertBlock(w, config.experts, config.expert_hidden, config.top_k, len(self.relations)) \
            if sparse else DenseBlock(w, config.dense_hidden)
        self.heads = nn.ModuleDict({h.replace('.', '_'): nn.Linear(w, size) for h, size in heads.items()})
        for name, head in self.heads.items():
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, config.gate_bias if name.endswith('_gate') else 0.0)

    def project(self, values: dict) -> torch.Tensor:
        """The summed input interfaces, shared by every relationship of one call."""
        return sum(self.inputs[name](values[name]) for name in self.inputs)

    def represent(self, relation: str, projected: torch.Tensor) -> torch.Tensor:
        """The faculty's computation for ``relation`` (its embedding conditions the block)."""
        r = self.relations.index(relation)
        x = projected + self.relation[r]
        return x + self.block(self.norm(x), r)

    def emit_many(self, heads: tuple, values: dict) -> dict:
        projected = self.project(values)
        reps: dict = {}
        out = {}
        for head in heads:
            relation = relation_of(head)
            if relation not in reps:
                reps[relation] = self.represent(relation, projected)
            out[head] = self.heads[head.replace('.', '_')](reps[relation])
        return out


def second_hop_module(config: RelationalConfig) -> nn.Sequential:
    """The R14E head on the second correction ``d2``: a message of width ``w`` ('message') or a value-content
    readout of width 128 tied to the byte embedding ('content'). Zero output weights: neutral until trained."""
    size = config.width if config.second_hop == 'message' else DIM
    module = nn.Sequential(nn.RMSNorm(DIM, eps=1e-6), nn.Linear(DIM, size, bias=False))
    nn.init.zeros_(module[1].weight)
    return module


class RelationalSubstrate(nn.Module):
    """All faculty substrates of one tower. Parameters are shared; drones own only activations,
    their register and their pending proposals."""

    def __init__(self, config: RelationalConfig):
        super().__init__()
        self.config = config
        sparse = set(config.expert_faculties())
        self.faculties = nn.ModuleDict({name: FacultySubstrate(name, inputs, heads, config, name in sparse)
                                        for name, (inputs, heads) in faculty_layout(config).items()})
        self.extension = None               # R13 relationships, attached by the tower when configured
        self.memory = None                  # R14 memory controller, attached by the tower when configured
        self.second_hop = None              # R14E head on the second correction, when configured

    def emit_many(self, heads: tuple, **values) -> dict:
        """Run several heads of one faculty on tensors of any leading shape."""
        faculty = heads[0].split('.')[0]
        shape = next(iter(values.values())).shape[:-1]
        flat = {k: v.reshape(-1, v.shape[-1]) for k, v in values.items()}
        out = self.faculties[faculty].emit_many(heads, flat)
        return {head: v.reshape(*shape, v.shape[-1]) for head, v in out.items()}

    def emit(self, head: str, **values) -> torch.Tensor:
        return self.emit_many((head,), **values)[head]

    def integrate(self, z: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
        """The integration's raw correction from ``z`` and the concatenated ``messages``."""
        parts = dict(zip(MESSAGE_INPUTS, messages.split(self.config.width, -1)))
        return self.emit('act.integrate', z=z, **parts)

    def zero(self, like: torch.Tensor, width: int | None = None) -> torch.Tensor:
        return like.new_zeros(*like.shape[:-1], self.config.width if width is None else width)

    def expert_blocks(self) -> dict:
        return {n: f.block for n, f in self.faculties.items() if f.sparse}

    # ------------------------------------------------------------ accounting
    def parameter_report(self) -> dict:
        out = {}
        for name, f in self.faculties.items():
            groups = {'interfaces': sum(p.numel() for p in f.inputs.parameters()),
                      'relationship_embeddings': f.relation.numel(),
                      'block_norm': f.norm.weight.numel()}
            if f.sparse:
                groups['experts'] = f.block.up.numel() + f.block.down.numel()
                groups['expert_router'] = f.block.router.weight.numel() + f.block.relation_bias.numel()
            else:
                groups['dense_ffn'] = sum(p.numel() for p in f.block.parameters())
            routers = [h for h in f.heads if h.endswith(('_route', '_continue', '_gate', '_value'))]
            groups['relational_routers'] = sum(p.numel() for h in routers for p in f.heads[h].parameters())
            groups['output_heads'] = sum(p.numel() for h, m in f.heads.items() if h not in routers
                                         for p in m.parameters())
            groups['total'] = sum(groups.values())
            groups['active_per_relationship'] = (groups['interfaces'] + f.block.active_parameters()
                                                 + f.norm.weight.numel())
            out[name] = groups
        if self.extension is not None:
            out['extension'] = {'embeddings': sum(p.numel() for p in self.extension.embeddings.values()),
                                'output_heads': sum(p.numel() for p in self.extension.heads.parameters()),
                                'interfaces': sum(p.numel() for p in self.extension.inputs.parameters()),
                                'total': self.extension.parameter_count()}
        if self.second_hop is not None:
            out['second_hop'] = {'total': sum(p.numel() for p in self.second_hop.parameters())}
        if self.memory is not None:
            out['memory'] = {'interfaces': sum(p.numel() for p in self.memory.window.parameters()),
                             'relationship_embedding': self.memory.embedding.numel(),
                             'output_heads': sum(p.numel() for p in self.memory.head.parameters()),
                             'read_message': sum(p.numel() for p in self.memory.message.parameters()),
                             'address': 0 if self.memory.address is None else
                             sum(p.numel() for p in self.memory.address.parameters())
                             + self.memory.constant_keys.numel(),
                             'total': self.memory.parameter_count()}
        return out
