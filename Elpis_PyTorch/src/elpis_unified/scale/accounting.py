"""Analytical parameter, activation, FLOP and memory-traffic accounting of a ``ScaleConfig``.

Specialist banks and the context are closed forms; the R20 interface (controller, encoders, native heads) is counted by
building it on the meta device, which is exact. Qualification checks both against instantiated models."""
from __future__ import annotations

import functools

import torch

from ..config import DIM
from .config import FACULTIES, OWNERS, BankSpec, ContextSpec, ScaleConfig

FROZEN_PARAMETERS = 903_157          # core 652,972 + the R13 compact reference 250,185 (verified when a model is built)
SI_TOKENS = 23                       # state, 16 R19 publications, 5 R20 publications, the retained objective
DESTINATIONS = ('observe', 'orient', 'decide', 'act')
# publication encoders of other faculties that run while SI reads their publications
PUBLISHERS = ('observe.record', 'observe.status', 'observe.key_token', 'observe.byte', 'orient.recall', 'orient.byte',
              'decide.record', 'decide.hypothesis', 'decide.operand', 'decide.result', 'decide.byte', 'act.commit',
              'act.byte')


def expert_parameters(width: int, hidden: int) -> int:
    return 3 * width * hidden


def layer_parameters(width: int, experts: int, hidden: int) -> int:
    return width + width * experts + experts * expert_parameters(width, hidden)


def bank_parameters(interface: int, spec: BankSpec) -> int:
    return interface + interface * spec.width + spec.layers * layer_parameters(spec.width, spec.experts, spec.hidden) \
        + spec.width + spec.width * interface


def bank_active(interface: int, spec: BankSpec) -> int:
    """Parameters one row executes: the shared translations, every router and ``active`` experts per layer."""
    per_layer = spec.width + spec.width * spec.experts + spec.active * expert_parameters(spec.width, spec.hidden)
    return 2 * interface * spec.width + interface + spec.width + spec.layers * per_layer


def bank_expert_active(spec: BankSpec) -> int:
    return spec.layers * spec.active * expert_parameters(spec.width, spec.hidden)


def context_block_parameters(width: int, spec: ContextSpec, *, active: bool = False) -> int:
    dim = width // spec.heads
    n = width + 2 * width * width + 2 * width * spec.kv_heads * dim + 2 * dim + spec.heads * spec.length \
        + width + 3 * width * spec.dense
    if spec.experts:
        n += layer_parameters(width, spec.experts, spec.hidden) if not active else \
            width + width * spec.experts + expert_parameters(width, spec.hidden)
    return n


def context_parameters(width: int, spec: ContextSpec | None, byte: int, *, active: bool = False) -> int:
    if spec is None:
        return 0
    return DIM * byte + (4 * byte + DIM) * width + width + spec.layers * context_block_parameters(
        width, spec, active=active) + width + width * width


@functools.lru_cache(maxsize=256)
def _interface(width: int, blocks: int, heads: int, kv_heads: int, ffn: int, byte: int, bank: int, keys: int,
               compute: str) -> tuple:
    from ..dispatch.r20.banks import R20Banks
    from ..dispatch.r20.config import R20Config
    cfg = R20Config(width=width, blocks=blocks, heads=heads, kv_heads=kv_heads, hidden=ffn, byte=byte, bank=bank,
                    keys=keys, compute=compute)
    with torch.device('meta'):
        banks = R20Banks(cfg)
    return tuple((name, p.numel()) for name, p in banks.named_parameters())


def interface_parameters(cfg: ScaleConfig) -> dict:
    """``{r20 parameter name: count}`` of the interface at this configuration."""
    return dict(_interface(cfg.width, cfg.blocks, cfg.heads, cfg.kv_heads, cfg.ffn, cfg.byte, cfg.bank, cfg.keys,
                           cfg.compute))


def count(cfg: ScaleConfig) -> dict:
    """Unique parameters of a model: frozen, interface and substrate per owner, and the total."""
    by_owner = {o: 0 for o in OWNERS}
    interface = 0
    for name, n in interface_parameters(cfg).items():
        by_owner[name.split('.', 1)[0]] += n
        interface += n
    substrate = {}
    if cfg.si is not None:
        substrate['si.specialists'] = bank_parameters(cfg.width, cfg.si)
    if cfg.context is not None:
        substrate['si.context'] = context_parameters(cfg.width, cfg.context, cfg.byte)
    for name in FACULTIES:
        if getattr(cfg, name) is not None:
            substrate[name] = bank_parameters(cfg.width, getattr(cfg, name))
    for name, n in substrate.items():
        by_owner[name.split('.')[0]] += n
    trainable = interface + sum(substrate.values())
    experts = sum((getattr(cfg, o).experts * getattr(cfg, o).layers) for o in OWNERS if getattr(cfg, o) is not None) \
        + (cfg.context.experts * cfg.context.layers if cfg.context is not None else 0)
    return {'frozen': FROZEN_PARAMETERS, 'interface': interface, 'substrate': substrate, 'by_owner': by_owner,
            'trainable': trainable, 'total': trainable + FROZEN_PARAMETERS, 'experts': experts}


def active(cfg: ScaleConfig, destination: str | None = None) -> dict:
    """Upper bound of the parameters one SI event executes when it selects ``destination`` (None: internal event).

    ``always`` runs on every event whatever the routing: the SI blocks, heads and publication encoders, and the SI
    bank's shared parts and routers. ``native`` counts every frozen parameter. The context runs once per byte, not per
    event, and is reported separately."""
    names = interface_parameters(cfg)
    always = 0
    for name, n in names.items():
        owner = name.split('.', 1)[0]
        if owner == 'si':
            if name.startswith('si.controller.read.query.') and name.split('.')[4] != (destination or ''):
                continue
            if destination is None and name.startswith('si.controller.read.'):
                continue
            always += n
        elif any(name == p or name.startswith(p + '.') for p in PUBLISHERS):
            always += n
    si_experts = 0
    if cfg.si is not None:
        always += bank_active(cfg.width, cfg.si) - bank_expert_active(cfg.si)
        si_experts = bank_expert_active(cfg.si)
    faculty = 0
    if destination is not None:
        faculty = sum(n for name, n in names.items() if name.split('.', 1)[0] == destination
                      and not any(name == p or name.startswith(p + '.') for p in PUBLISHERS))
        spec = getattr(cfg, destination)
        if spec is not None:
            faculty += bank_active(cfg.width, spec)
    experts = si_experts + (bank_expert_active(getattr(cfg, destination))
                            if destination and getattr(cfg, destination) is not None else 0)
    total = always + si_experts + faculty + FROZEN_PARAMETERS
    return {'always': always, 'si_experts': si_experts, 'faculty': faculty, 'native': FROZEN_PARAMETERS,
            'experts': experts, 'per_event': total,
            'context_per_byte': context_parameters(cfg.width, cfg.context, cfg.byte, active=True)}


# ------------------------------------------------------------------ transactions
SCENARIOS = {
    'direct_act': ('act',),
    'observe_only': ('observe',),
    'orient_only': ('orient',),
    'decide_only': ('decide',),
    'internal_recurrence': (None,),
    'observe_act': ('observe', 'act'),
    'orient_observe_act': ('orient', 'observe', 'act'),
    'multi_component': ('orient', 'observe', 'observe', 'decide', 'decide', 'act'),
}


def scenario(cfg: ScaleConfig, events: tuple) -> dict:
    """Unique parameters touched in a byte (upper bound: distinct experts at every event), applications and FLOPs."""
    per_event = [active(cfg, d) for d in events]
    always = max(e['always'] for e in per_event)
    faculties = {d for d in events if d}
    unique = always + FROZEN_PARAMETERS + (per_event[0]['context_per_byte'])
    if cfg.si is not None:
        layer = expert_parameters(cfg.si.width, cfg.si.hidden)
        unique += min(cfg.si.experts, cfg.si.active * len(events)) * cfg.si.layers * layer
    for d in faculties:
        names = interface_parameters(cfg)
        unique += sum(n for name, n in names.items() if name.split('.', 1)[0] == d
                      and not any(name == p or name.startswith(p + '.') for p in PUBLISHERS))
        spec = getattr(cfg, d)
        if spec is not None:
            shared = bank_active(cfg.width, spec) - bank_expert_active(spec)
            calls = sum(1 for x in events if x == d)
            unique += shared + min(spec.experts, spec.active * calls) * spec.layers * expert_parameters(
                spec.width, spec.hidden)
    applications = sum(e['per_event'] - e['native'] for e in per_event) + FROZEN_PARAMETERS * len(events) \
        + per_event[0]['context_per_byte']
    flops = sum(flops_per_event(cfg, d) for d in events) + context_flops(cfg)
    return {'events': [d or 'internal' for d in events], 'unique_active_per_byte': unique,
            'parameter_applications_per_byte': applications, 'flops_per_byte': flops,
            'active_per_event': [e['per_event'] for e in per_event]}


def flops_per_event(cfg: ScaleConfig, destination: str | None) -> int:
    """Analytical multiply-adds x 2: linear layers apply their parameters to every token they read (the event stack
    reads ``SI_TOKENS``), the banks to one query per row."""
    w, k = cfg.width, SI_TOKENS
    dim = w // cfg.heads
    attention = k * (w * w + 2 * w * cfg.kv_heads * dim + w * w) + k * k * w * 2
    mlp = k * 3 * w * cfg.ffn
    stack = cfg.blocks * (attention + mlp)
    read = w * cfg.heads * dim + k * 2 * w * cfg.kv_heads * dim + k * w * 2 + w * w if destination else 0
    bank = 0
    for name in ('si', destination):
        spec = getattr(cfg, name) if name else None
        if spec is None:
            continue
        bank += 2 * w * spec.width + spec.layers * (spec.width * spec.experts
                                                    + spec.active * expert_parameters(spec.width, spec.hidden))
    native = FROZEN_PARAMETERS
    return 2 * (stack + read + bank + native)


def context_flops(cfg: ScaleConfig) -> int:
    spec = cfg.context
    if spec is None:
        return 0
    w, dim = cfg.width, cfg.width // spec.heads
    block = 2 * w * w + 2 * w * spec.kv_heads * dim + 2 * spec.length * w + 3 * w * spec.dense
    if spec.experts:
        block += w * spec.experts + expert_parameters(w, spec.hidden)
    return 2 * ((4 * cfg.byte + DIM) * w + spec.layers * block + w * w)


def memory_traffic(cfg: ScaleConfig, destination: str | None, *, bytes_per_weight: int = 2) -> int:
    """Estimated bytes read per event: every active weight once, plus token activations of the event stack."""
    weights = active(cfg, destination)['per_event'] * bytes_per_weight
    activations = SI_TOKENS * cfg.width * bytes_per_weight * (6 * cfg.blocks + 4)
    return weights + activations


def measured_active(modules: torch.nn.Module, output: torch.Tensor) -> int:
    """Parameters reached by the differentiable path of ``output`` (autograd reachability; frozen ones excluded)."""
    params = [p for p in modules.parameters() if p.requires_grad]
    grads = torch.autograd.grad(output, params, allow_unused=True, retain_graph=True)
    return sum(p.numel() for p, g in zip(params, grads) if g is not None)
