"""Training memory estimate before any large allocation (§22-23).

Weights, gradients and optimizer state come from the meta-device inventory of the exact configuration. Activations
are ``rows x events x per-event floats``; the per-event coefficient (``STACK_FLOATS``) was measured with autograd's
saved-tensor hooks on built models (the q21 suite re-measures it). Every figure is an upper bound where it can be:
all experts hold gradients and moments, every byte uses its whole event budget."""
from __future__ import annotations

from . import accounting as acc
from .config import ScaleConfig
from .experts import ExpertLayer

GIB = 1024 ** 3
STACK_FLOATS = 32                    # saved floats per (SI block x workspace token x width) per event row
RUNTIME_GIB = {'cpu': 0.0, 'cuda': 1.0}          # accelerator context and kernels
HOST_PROCESS_GIB = 1.5                           # python, torch, corpus buffers
ORIENTATION_BYTES, ERSA_BANK_BYTES = 17_920, 9_472   # frozen recurrent state per stream (measured)
ALLOCATOR_RESERVE = 0.10


def inventory(cfg: ScaleConfig) -> list:
    """``[(name, shape, expert)]`` of every trainable tensor, from a meta build."""
    from .factory import build_elpis
    model = build_elpis(config=cfg, device='meta')
    return [(n, tuple(p.shape), '.experts.' in n) for n, p in model.modules.named_parameters()]


def _numel(shape) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


def optimizer_bytes(params: list, optimizer: str) -> tuple:
    """``(device bytes, host bytes)`` of the optimizer state once every parameter has been updated."""
    n = sum(_numel(s) for _, s, _ in params)
    if optimizer == 'adamw':
        return 8 * n, 0
    if optimizer == 'adamw-host':
        return 0, 8 * n
    if optimizer == 'adafactor':                 # row and column second moments per matrix, full for vectors
        small = sum(4 * (sum(s) if len(s) > 1 else _numel(s)) for _, s, _ in params)
        return small, 0
    raise ValueError(optimizer)


def event_floats(cfg: ScaleConfig) -> int:
    """Saved floats per event row: the SI workspace stack, routed specialists and the destination bank."""
    W = cfg.width
    stack = STACK_FLOATS * cfg.blocks * acc.SI_TOKENS * W
    routed = 0
    faculties = [x for x in (cfg.observe, cfg.orient, cfg.decide, cfg.act) if x is not None]
    for spec in (cfg.si, max(faculties, key=lambda x: x.layers * x.active * x.hidden, default=None)):
        if spec is not None:
            routed += spec.layers * spec.active * (3 * spec.hidden + 2 * spec.width) + 4 * spec.width
    return int(stack + routed)


def context_floats(cfg: ScaleConfig, streams: int, length: int) -> int:
    c = cfg.context
    if c is None:
        return 0
    W, L = cfg.width, c.length
    per_layer = streams * (2 * (length + L) * W + c.heads * length * (length + L) + length * (3 * W * 2 + 6 * W))
    if c.experts:
        per_layer += streams * length * (3 * c.hidden + 2 * W)
    return int(c.layers * per_layer)


def estimate(cfg: ScaleConfig, *, streams: int, length: int, budget: int, precision: str = 'fp32',
             optimizer: str = 'adamw', checkpointing: bool = False, device: str = 'cpu', keep: int = 3,
             routing: str = 'reference') -> dict:
    params = inventory(cfg)
    n = sum(_numel(s) for _, s, _ in params)
    rows = streams * length
    events = rows * budget
    if checkpointing:                            # each event's graph is rebuilt in backward; inputs are kept
        saved = events * acc.SI_TOKENS * cfg.width * 2 + event_floats(cfg) * min(rows, events)
    else:
        saved = events * event_floats(cfg)
    act_bytes = 4 * (saved + context_floats(cfg, streams, length))
    frozen = 4 * acc.FROZEN_PARAMETERS
    weights, grads = 4 * n, 4 * n
    opt_device, opt_host = optimizer_bytes(params, optimizer)
    experts = [s for _, s, e in params if e]
    hidden = max((spec.hidden for spec in (cfg.observe, cfg.orient, cfg.decide, cfg.act) if spec), default=0)
    count = max((spec.experts for spec in (cfg.observe, cfg.orient, cfg.decide, cfg.act) if spec), default=0)
    stacked = 4 * min(rows, count) * 3 * cfg.width * hidden            # packed routing stacks the chosen weights
    temporaries = stacked if experts and routing == 'packed' else 4 * rows * (3 * hidden + 2 * cfg.width)
    context_cache = 0 if cfg.context is None else 2 * 4 * cfg.context.layers * cfg.context.length * cfg.width
    sessions = streams * (ORIENTATION_BYTES + ERSA_BANK_BYTES + context_cache + 4 * cfg.width)
    cuda = device.startswith('cuda')
    tensors = frozen + weights + grads + opt_device + act_bytes + temporaries + sessions
    reserve = ALLOCATOR_RESERVE * tensors if cuda else 0
    runtime = RUNTIME_GIB['cuda' if cuda else 'cpu'] * GIB
    state_on_disk = weights + opt_device + opt_host
    device_peak = tensors + reserve + runtime
    host_peak = HOST_PROCESS_GIB * GIB + opt_host + min(2 * GIB, state_on_disk)
    if not cuda:
        host_peak += device_peak
        device_peak = 0
    parts = {'frozen_weights': frozen, 'trainable_weights': weights, 'gradients': grads,
             'optimizer_device': opt_device, 'optimizer_host': opt_host, 'activations': act_bytes,
             'routing_temporaries': temporaries, 'session_state': sessions, 'allocator_reserve': reserve,
             'runtime': runtime, 'checkpoint_staging': min(2 * GIB, state_on_disk)}
    return {'trainable_parameters': n, 'precision': precision, 'optimizer': optimizer,
            'activation_checkpointing': checkpointing, 'streams': streams, 'length': length, 'budget': budget,
            'gib': {k: round(v / GIB, 3) for k, v in parts.items()},
            'device_peak_gib': round(device_peak / GIB, 3), 'host_peak_gib': round(host_peak / GIB, 3),
            'checkpoint_gib': round(state_on_disk / GIB, 3), 'checkpoint_storage_gib': round(keep * state_on_disk / GIB, 3),
            'weight_storage_gib': round((frozen + weights) / GIB, 3)}


def feasibility(estimate_: dict, *, device: str, capacity_gib: float, host_gib: float,
                storage_free_gib: float | None = None) -> dict:
    """Margins against what is available; ``feasible`` needs every margin non-negative (5% headroom on device and
    host: a machine without swap dies rather than slows when host memory runs out)."""
    out = {}
    if device.startswith('cuda'):
        out['device_margin_gib'] = round(0.95 * capacity_gib - estimate_['device_peak_gib'], 3)
    out['host_margin_gib'] = round(0.95 * host_gib - estimate_['host_peak_gib'], 3)
    if storage_free_gib is not None:
        out['storage_margin_gib'] = round(storage_free_gib - estimate_['checkpoint_storage_gib'], 3)
    out['feasible'] = all(v >= 0 for v in out.values())
    return out


def choose_microbatch(cfg: ScaleConfig, *, length: int, budget: int, precision: str, optimizer: str,
                      device: str, capacity_gib: float, host_gib: float, streams=(8, 4, 2, 1),
                      lengths: tuple | None = None) -> tuple:
    """The largest ``(streams, length, checkpointing)`` that fits, preferring no checkpointing; ``None`` if nothing
    fits."""
    lengths = lengths or (length, max(8, length // 2), max(8, length // 4))
    for checkpointing in (False, True):
        for t in dict.fromkeys(lengths):
            for b in streams:
                e = estimate(cfg, streams=b, length=t, budget=budget, precision=precision, optimizer=optimizer,
                             checkpointing=checkpointing, device=device)
                if feasibility(e, device=device, capacity_gib=capacity_gib, host_gib=host_gib)['feasible']:
                    return b, t, checkpointing
    return None
