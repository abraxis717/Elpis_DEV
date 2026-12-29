"""Deterministic, sparse-first architecture planning (R21 §16-17, §40-45).

Independent budgets: total (or trainable-only) parameters, active parameters per SI event, always-active share, experts
executed per event, and the recurrent budget per byte. The planner:

1. picks the widest SI interface and event stack whose always-active size stays within its share of the active budget;
2. sizes one expert so that the selected experts, shared parts, interfaces and the frozen components fit the active
   budget;
3. spends the remaining total budget on more experts (not wider dense tensors), by allocation policy;
4. trims expert widths so the unique total lands on the target.

Nothing is padded: every counted parameter belongs to a module that executes when routed to. Infeasible requests raise
``PlanError`` with the arithmetic."""
from __future__ import annotations

import dataclasses
import math

from . import accounting as acc
from .config import FACULTIES, OWNERS, BankSpec, ContextSpec, ScaleConfig

POLICIES = {
    'balanced_native': {'si': 0.20, 'observe': 0.25, 'orient': 0.15, 'decide': 0.30, 'act': 0.10},
    'retrieval_heavy': {'si': 0.15, 'observe': 0.40, 'orient': 0.15, 'decide': 0.22, 'act': 0.08},
    'reasoning_heavy': {'si': 0.28, 'observe': 0.18, 'orient': 0.12, 'decide': 0.34, 'act': 0.08},
    'memory_heavy': {'si': 0.18, 'observe': 0.20, 'orient': 0.34, 'decide': 0.20, 'act': 0.08},
}
# provisional active-parameter targets per SI event (§41)
ACTIVE_TARGETS = ((200e6, 20e6), (500e6, 35e6), (1e9, 60e6), (4e9, 150e6))
WIDTHS = (64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 2048)
ALWAYS_SHARE = 0.40            # of the active budget, for the SI blocks, heads and publication encoders
MIN_SPECIALISTS = 16           # experts per bank at preset sizes: specialization before wider experts (§42)
EXPERT_WIDTHS = (64, 4096)
MAX_EXPERTS = 1024             # per bank and layer (router size)
TOLERANCE = 0.005
# experts executed per bank and event: top-2 beat top-1 by 0.030 mean development joint on the small sparse model
# (margin 0.01 declared first; evidence/R21/ROUTING.json)
DEFAULT_EXPERTS = 2


class PlanError(ValueError):
    """The requested budgets cannot be met; the message states why."""


def parse_count(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().upper().replace('_', '').replace(',', '')
    scale = {'K': 1e3, 'M': 1e6, 'B': 1e9, 'G': 1e9}.get(text[-1:], None)
    number = float(text[:-1] if scale else text)
    return int(round(number * (scale or 1)))


def default_active(total: int) -> int:
    """§41's targets, interpolated (log-log) between presets; 10% below 200M, the last slope beyond 4B."""
    points = ACTIVE_TARGETS
    if total <= points[0][0]:
        return int(min(points[0][1], max(total * 0.1, 3e6)))
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if total <= x1:
            break
    slope = math.log(y1 / y0) / math.log(x1 / x0)
    return int(y0 * (total / x0) ** slope)


def _heads(width: int) -> tuple:
    heads = 4 if width <= 192 else 8 if width <= 512 else 16
    return heads, heads // 2


def _interface_config(width: int, blocks: int, compute: str, overrides: dict) -> ScaleConfig:
    heads, kv = _heads(width)
    return ScaleConfig(width=width, blocks=blocks, heads=overrides.get('heads', heads),
                       kv_heads=overrides.get('kv_heads', kv), ffn=overrides.get('ffn', 2 * width),
                       byte=overrides.get('byte', min(64, max(16, width // 8))),
                       bank=overrides.get('bank', min(256, max(64, width // 4))),
                       keys=overrides.get('keys', min(128, max(32, width // 8))), compute=compute)


def _round(value: float, step: int, low: int = None, high: int = None) -> int:
    out = max(step, int(round(value / step)) * step)
    if low is not None:
        out = max(low, out)
    return out if high is None else min(high, out)


def _expert_shape(params: int) -> tuple:
    """``(width, hidden)`` of an expert of about ``params`` parameters, SwiGLU ratio near 4."""
    width = _round(math.sqrt(params / 12), 64, *EXPERT_WIDTHS)
    return width, _round(params / (3 * width), 8, 16)


def _default_context(total: int, width: int, length: int | None, layers: int | None) -> tuple:
    """(layers, length, heads, kv_heads) of the cross-byte context for a model of ``total`` parameters."""
    if length == 0 or layers == 0:
        return None
    length = length or (64 if total < 4e8 else 128 if total < 2e9 else 256)
    layers = layers or (1 if total < 4e8 else 2)
    heads, kv = _heads(width)
    return layers, length, heads, kv


@dataclasses.dataclass
class Plan:
    config: ScaleConfig
    target: int
    trainable_target: bool
    active_budget: int
    policy: dict
    counts: dict
    active: dict
    notes: list
    hardware: dict | None = None

    @property
    def total(self) -> int:
        return self.counts['total']

    @property
    def error(self) -> float:
        realized = self.counts['trainable'] if self.trainable_target else self.counts['total']
        return (realized - self.target) / self.target

    def summary(self) -> dict:
        per_event = {d: a['per_event'] for d, a in self.active.items()}
        c = self.config
        return {'name': c.name, 'target': self.target, 'mode': 'trainable' if self.trainable_target else 'total',
                'total': self.counts['total'], 'error_percent': round(100 * self.error, 4),
                'frozen': self.counts['frozen'], 'trainable': self.counts['trainable'],
                'interface': self.counts['interface'], 'by_owner': self.counts['by_owner'],
                'substrate': self.counts['substrate'], 'experts_total': self.counts['experts'],
                'active_budget_per_event': self.active_budget, 'active_per_event': per_event,
                'always_active': max(a['always'] for a in self.active.values()),
                'within_active_budget': max(per_event.values()) <= self.active_budget,
                'si_geometry': {'width': c.width, 'blocks': c.blocks, 'heads': c.heads, 'kv_heads': c.kv_heads,
                                'ffn': c.ffn},
                'banks': {o: None if getattr(c, o) is None else dataclasses.asdict(getattr(c, o)) for o in OWNERS},
                'context': None if c.context is None else dataclasses.asdict(c.context),
                'recurrence': {'max_events_per_byte': c.events, 'max_reads': c.max_reads},
                'policy': self.policy, 'notes': self.notes}


def _per_event(cfg: ScaleConfig) -> dict:
    return {d: acc.active(cfg, d) for d in acc.DESTINATIONS}


def _shares(policy: dict, capacity: int, limits: dict, notes: list) -> dict:
    """Capacity per owner by weight, honouring per-bank ``min``/``max`` and redistributing the rest."""
    weights = {o: max(0.0, float(policy.get(o, 0.0))) for o in OWNERS}
    fixed, free = {}, dict(weights)
    for _ in range(len(OWNERS)):
        left = capacity - sum(fixed.values())
        total = sum(free.values()) or 1.0
        out = {o: int(left * w / total) for o, w in free.items()}
        broken = {o: limits[o].get('min', 0) if out[o] < limits.get(o, {}).get('min', 0) else limits[o]['max']
                  for o in out if o in limits and not limits[o].get('min', 0) <= out[o] <= limits[o].get('max', 1 << 62)}
        if not broken:
            return {**fixed, **out}
        for o, v in broken.items():
            fixed[o] = v
            free.pop(o)
            notes.append(f'{o} capacity held at its {"minimum" if v == limits[o].get("min", 0) else "maximum"} {v:,}')
    return {**fixed, **{o: 0 for o in free}}


def plan_architecture(target_parameters, allocation_policy='balanced_native', hardware_profile: dict | None = None,
                      active_parameter_budget=None, *, trainable_only: bool = False, experts_per_event=None,
                      context_length: int | None = None, context_layers: int | None = None, compute: str = 'act',
                      dense: bool = False, overrides: dict | None = None, limits: dict | None = None,
                      name: str | None = None) -> Plan:
    """Derive a sparse architecture for ``target_parameters`` (total, or trainable only)."""
    overrides, limits, notes = dict(overrides or {}), dict(limits or {}), []
    target = parse_count(target_parameters)
    if isinstance(allocation_policy, str):
        if allocation_policy not in POLICIES:
            raise PlanError(f'unknown allocation policy {allocation_policy!r}; one of {sorted(POLICIES)} or a mapping')
        policy = dict(POLICIES[allocation_policy], name=allocation_policy)
    else:
        policy = dict(allocation_policy, name='custom')
        if sum(policy.get(o, 0) for o in OWNERS) <= 0:
            raise PlanError('a custom allocation needs positive weights for si and the faculties')
    if experts_per_event is None:
        experts_per_event = DEFAULT_EXPERTS
    k = {o: experts_per_event for o in OWNERS} if isinstance(experts_per_event, int) else \
        {o: experts_per_event.get(o, DEFAULT_EXPERTS) for o in OWNERS}
    if min(k.values()) < 1:
        raise PlanError('experts per event must be at least 1')
    frozen = acc.FROZEN_PARAMETERS
    budget = target if trainable_only else target - frozen
    active_budget = parse_count(active_parameter_budget) if active_parameter_budget is not None \
        else default_active(target + (frozen if trainable_only else 0))
    blocks = overrides.get('blocks', 2)

    # 1. SI interface: the widest whose always-active parts fit their share
    def always_of(width):
        cfg = _interface_config(width, blocks, compute, overrides)
        return cfg, max(acc.active(cfg, d)['always'] for d in acc.DESTINATIONS), acc.count(cfg)['interface']
    candidates = [overrides['width']] if 'width' in overrides else list(WIDTHS)
    cfg, always, interface = always_of(candidates[0])
    for width in candidates[1:]:
        c, a, i = always_of(width)
        if a > ALWAYS_SHARE * active_budget or i > 0.3 * budget:
            break
        cfg, always, interface = c, a, i
    width = cfg.width
    if interface >= budget:
        raise PlanError(f'the {"trainable" if trainable_only else "total"} target {target:,} leaves {budget:,} '
                        f'trainable parameters; the smallest interface (width {width}) alone has {interface:,} '
                        f'(frozen components: {frozen:,})')

    # context (once per byte)
    shape = None if dense else _default_context(target, width, context_length, context_layers)
    specialists_share = 2 / 3 if shape else 1.0

    faculty_interface = {d: acc.active(cfg, d)['faculty'] for d in acc.DESTINATIONS}
    fixed_active = always + max(faculty_interface.values()) + frozen
    si_layers, layers = overrides.get('si_layers', 1), overrides.get('layers', 1)
    routed = k['si'] * si_layers + max(k[f] for f in FACULTIES) * layers
    room = active_budget - fixed_active
    if room <= routed * 3 * EXPERT_WIDTHS[0] * 16:
        raise PlanError(f'active budget {active_budget:,} per event is below the minimum: always-active {always:,}, '
                        f'faculty interface up to {max(faculty_interface.values()):,}, frozen {frozen:,}, plus experts')

    def build(params_per_expert: int) -> tuple:
        d, h = _expert_shape(params_per_expert)
        d = overrides.get('expert_width', d)
        h = overrides.get('expert_hidden', _round(params_per_expert / (3 * d), 8, 16))
        unit = 3 * d * h + d
        shared = {o: 2 * width * d + width + d + (si_layers if o == 'si' else layers) * d for o in OWNERS}
        context = None
        context_fixed = 0
        if shape:
            n_layers, length, heads, kv = shape
            dense_hidden = overrides.get('context_dense', width)
            context_fixed = acc.context_parameters(width, ContextSpec(length, n_layers, heads, kv, dense_hidden),
                                                   cfg.byte)
        capacity = budget - interface - context_fixed - sum(shared.values())
        if capacity <= 0:
            raise PlanError(f'no capacity left for experts: interface {interface:,}, context {context_fixed:,}, '
                            f'bank translations {sum(shared.values()):,} of {budget:,} trainable')
        share = _shares(policy, capacity, limits, notes if params_per_expert == first else [])
        specs = {}
        for o in OWNERS:
            depth = si_layers if o == 'si' else layers
            want = share[o] * (specialists_share if o == 'si' else 1.0)
            count = int(want // (depth * unit))
            specs[o] = (d, h, count, depth)
        if shape:
            n_layers, length, heads, kv = shape
            count = int(share['si'] * (1 - specialists_share) // (n_layers * unit))
            context = ContextSpec(length, n_layers, heads, kv, overrides.get('context_dense', width),
                                  count, h if count else 0) if count >= 2 else \
                ContextSpec(length, n_layers, heads, kv, overrides.get('context_dense', width))
        return d, h, specs, context

    params = first = int(0.9 * room / routed)
    wanted = int(MIN_SPECIALISTS * max(1.0, math.sqrt(target / 1e9))) if target >= 150e6 else \
        max(2, int(MIN_SPECIALISTS * math.sqrt(target / 200e6)))
    floor = max(3 * EXPERT_WIDTHS[0] * 16, min(3 * 256 * 1024, budget // 500))       # expert size not worth going below
    for _ in range(96):
        d, h, specs, context = build(params)
        if dense:
            break
        minimum = {o: max(wanted, k[o] + 1) for o in OWNERS if policy.get(o, 0) > 0}
        short = [o for o, (_, _, count, _) in specs.items() if o in minimum and count < minimum[o]]
        over = [o for o, (_, _, count, _) in specs.items() if count > MAX_EXPERTS]
        if short and int(params * 0.9) >= floor:
            params = int(params * 0.9)
            continue
        if over and int(params * 1.15) * routed < room:
            params = int(params * 1.15)
            continue
        if short:
            notes.append(f'fewer than {wanted} specialists in {short}: experts are at the size floor')
        break
    if dense:
        unit = 3 * 64 * 64
        specs = {o: (min(width, 64), max(16, min(width, 64)), 1, 1) for o in OWNERS}
        context = None

    def config(specs, context) -> ScaleConfig:
        banks = {}
        for o, (d_, h_, count, depth) in specs.items():
            count = min(count, MAX_EXPERTS)
            banks[o] = None if count < 1 else BankSpec(d_, count, h_, depth, min(k[o], count))
        return dataclasses.replace(cfg, name=name or f'elpis-{target}', context=context, **banks,
                                   events=overrides.get('events', 72), max_reads=overrides.get('max_reads', 16))

    model = config(specs, context)
    # 2. respect the active budget (shrink experts) before trimming
    for _ in range(40):
        worst = max(a['per_event'] for a in _per_event(model).values())
        if worst <= active_budget or dense:
            break
        params = int(params * 0.92)
        d, h, specs, context = build(params)
        model = config(specs, context)
    # 3. land on the target: trim expert widths, largest capacity first, then one expert of one bank
    def realized(m):
        c = acc.count(m)
        return c['trainable'] if trainable_only else c['total']
    if not dense:
        for _ in range(3):
            order = sorted((o for o in OWNERS if getattr(model, o) is not None),
                           key=lambda o: -(getattr(model, o).experts * getattr(model, o).width))
            for o in order:
                spec = getattr(model, o)
                per_step = 3 * spec.width * spec.experts * spec.layers * 8
                delta = int((target - realized(model)) / per_step) * 8
                if delta and spec.hidden + delta >= 16:
                    model = dataclasses.replace(model, **{o: dataclasses.replace(spec, hidden=spec.hidden + delta)})
            residual = target - realized(model)
            if abs(residual) <= TOLERANCE * target / 2:
                break
            small = min((o for o in OWNERS if getattr(model, o) is not None),
                        key=lambda o: getattr(model, o).experts * getattr(model, o).width)
            spec = getattr(model, small)
            step = 1 if residual > 0 else -1
            if spec.experts + step >= max(2, spec.active + 1):
                model = dataclasses.replace(model, **{small: dataclasses.replace(spec, experts=spec.experts + step)})
    counts, per_event = acc.count(model), _per_event(model)
    worst = max(a['per_event'] for a in per_event.values())
    if worst > active_budget:
        notes.append(f'ACTIVE BUDGET EXCEEDED: {worst:,} > {active_budget:,} per event (interface and frozen parts '
                     f'{fixed_active:,})')
    plan = Plan(model, target, trainable_only, active_budget, policy, counts, per_event, notes, hardware_profile)
    if not dense and abs(plan.error) > 0.01:
        raise PlanError(f'cannot land within 1% of {target:,}: best {realized(model):,} ({100 * plan.error:+.2f}%)')
    return plan
