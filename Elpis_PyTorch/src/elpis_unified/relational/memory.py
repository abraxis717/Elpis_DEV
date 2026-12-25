"""R14 explicit ERSA memory: typed operations over the conserved associative operator.

The operator is the ERSA kernel's (``delta_step`` and ``read_cells``); nothing here allocates a second
associative matrix. Explicit operations act on an *explicit column slice* of the drone's own state; the
protected columns (0..2) and, under the partition policy, the byte-driven columns are never touched by them.

Authority policies (what happens when a byte arrives after an explicit write):

``augment``    the frozen byte step is unchanged: it retains about 0.85 of every column and writes its own
               value along its own dense key, so explicit content decays.
``override``   per head, a gate ``p`` moves the byte step toward identity: ``retain' = retain + p (1 - retain)``,
               ``write' = (1 - p) write``, ``erase' = (1 - p) erase``. ``p = 1`` leaves that head unchanged.
``partition``  byte keys and queries are restricted (and renormalized) to columns ``[3, 3 + byte_columns)`` and
               the byte update touches only those; explicit operations use ``[3 + byte_columns, 32)``. The
               byte-driven orientation never sees explicit content and never changes it.

The frozen controller keeps every parameter; only which columns and how strongly it acts differ, and only
under an opt-in configuration.
"""
from __future__ import annotations

import dataclasses

import torch

from elpis_tower.components.ersa.kernel import chunked_scan, delta_step, read_cells

HEADS, KEY, VALUE, PROTECTED = 4, 32, 32, 3
POLICIES = ('augment', 'override', 'partition')
ADDRESSING = ('exact', 'dense')
CONTROLLERS = ('learned', 'oracle', 'fixed', 'random')
TEMPORAL = ('present', 'displaced', 'multiscale', 'subspaces', 'history_control', 'orientation')
KINDS = ('noop', 'read', 'overwrite', 'erase', 'accumulate', 'retain')
NORM_TOLERANCE = 1e-4
VALUE_NORM_MAX = 1e3


@dataclasses.dataclass(frozen=True)
class MemoryConfig:
    policy: str = 'partition'
    byte_columns: int = 11            # partition: byte keys and queries use columns [3, 3 + byte_columns)
    addressing: str = 'exact'
    controller: str = 'learned'
    constants: int = 2                # constant (register) addresses
    addresses: int = 16               # byte-keyed exact cells: column of byte b is b % addresses
    read_access: bool = True          # False: every explicit read returns zero (parameter-matched control)
    value_gain: float = 32.0          # stored values are gain x the frozen byte embedding, one chunk per head
    temporal: str = 'present'         # how a dense address is composed
    traces: tuple = (0.5, 0.9)        # multiscale: decay of the two exponential embedding traces
    value_retrieval: bool = True      # False: the retrieved value source is unavailable (its writes are blocked)

    def __post_init__(self):
        object.__setattr__(self, 'traces', tuple(float(t) for t in self.traces))
        if self.policy not in POLICIES or self.addressing not in ADDRESSING or self.controller not in CONTROLLERS \
                or self.temporal not in TEMPORAL:
            raise ValueError('unknown memory configuration')
        if self.temporal != 'present' and self.addressing != 'dense':
            raise ValueError('temporal composition is defined for dense addresses')
        if not (1 <= self.byte_columns <= KEY - PROTECTED) or self.constants < 0 or self.addresses < 1 \
                or not self.value_gain > 0 or len(self.traces) != 2 or not all(0 < t < 1 for t in self.traces):
            raise ValueError('invalid memory geometry')
        if self.constants + self.addresses > self.width():
            raise ValueError('the explicit region does not hold the address map')

    def start(self) -> int:
        """First explicit column."""
        return PROTECTED + (self.byte_columns if self.policy == 'partition' else 0)

    def width(self) -> int:
        return KEY - self.start()

    def explicit(self) -> slice:
        return slice(self.start(), KEY)

    def byte_slice(self) -> slice:
        """The columns the byte-driven controller addresses."""
        return slice(PROTECTED, PROTECTED + self.byte_columns if self.policy == 'partition' else KEY)


# ------------------------------------------------------------------ addresses
def exact_key(config: MemoryConfig, operand: torch.Tensor, constant: torch.Tensor) -> torch.Tensor:
    """One-hot keys ``[..., 4, E]`` shared by the heads: constant ``i`` (``constant >= 0``) is explicit column
    ``i``; byte ``b`` is column ``constants + b % addresses``."""
    column = torch.where(constant >= 0, constant, config.constants + operand.remainder(config.addresses))
    key = torch.nn.functional.one_hot(column, config.width()).to(torch.float32)
    return key[..., None, :].expand(*key.shape[:-1], HEADS, key.shape[-1])


def narrow_key(config: MemoryConfig, head: int, column: int) -> torch.Tensor:
    """A key addressing one head's explicit column (a narrow cell); ``[4, E]``, zero in the other heads."""
    key = torch.zeros(HEADS, config.width())
    key[head, column] = 1.0
    return key


def unit(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-12)


# ------------------------------------------------------------------ values
def byte_value(embedding: torch.Tensor, operand: torch.Tensor, gain: float) -> torch.Tensor:
    """``gain x embed(b)`` split over the heads ``[..., 4, 32]``."""
    v = gain * embedding[operand]
    return v.reshape(*operand.shape, HEADS, VALUE)


def estimate(read: torch.Tensor, gain: float) -> torch.Tensor:
    """The 128-d embedding estimate of a read ``[..., 4, 32]``."""
    return read.flatten(-2) / gain


# ------------------------------------------------------------------ operations on the explicit slice
def apply(state: torch.Tensor, key: torch.Tensor, value: torch.Tensor | None, *, erase: torch.Tensor,
          write: torch.Tensor, retain: torch.Tensor | None = None) -> torch.Tensor:
    """One explicit transition of an explicit slice ``[..., 4, 32, E]``: the kernel's delta step with retain 1
    unless given. ``key`` ``[..., 4, E]``; gates ``[..., 4]`` (broadcastable)."""
    shape = state.shape[:-2]
    erase = erase.expand(shape)
    write = write.expand(shape)
    retain = torch.ones_like(erase) if retain is None else retain.expand(shape)
    value = state.new_zeros(*state.shape[:-1]) if value is None else value
    return delta_step(state, key, value, retain=retain, erase=erase, write=write)


def read(state: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """``[..., 4, 32]``."""
    return read_cells(state, query)


# ------------------------------------------------------------------ the typed contract (serving)
@dataclasses.dataclass(frozen=True)
class MemoryRevisions:
    """What a proposal was built from. ``memory`` counts committed explicit transitions of this drone."""
    position: int
    context: int
    epoch: int
    generation: int
    memory: int


@dataclasses.dataclass(frozen=True)
class MemoryOp:
    """One typed operation proposed by the controller and executed (or refused) by the runtime.

    ``key`` ``[4, E]`` (explicit-slice coordinates), ``value`` ``[4, 32]``; ``coefficient`` ``[4]`` is the
    erase, write or retain strength per head; ``heads`` the participating heads (bool ``[4]``)."""
    kind: str
    revisions: MemoryRevisions
    sequence: int
    key: torch.Tensor | None = None
    value: torch.Tensor | None = None
    coefficient: torch.Tensor | None = None
    heads: tuple = (True, True, True, True)


def validate(op: MemoryOp, config: MemoryConfig, current: MemoryRevisions, last_sequence: int,
             budget: int) -> str | None:
    """None if the operation may execute, else the reason. Nothing is mutated here."""
    if op.kind not in KINDS:
        return 'unknown operation'
    if op.sequence <= last_sequence:
        return 'duplicate or out-of-order operation'
    if budget <= 0:
        return 'operation budget exhausted'
    if op.revisions != current:
        return 'stale revision'
    if len(op.heads) != HEADS or not all(isinstance(h, bool) for h in op.heads):
        return 'head mask'
    if op.kind in ('overwrite', 'erase', 'accumulate', 'retain') and not any(op.heads):
        return 'no participating head'
    if op.kind == 'noop':
        return None
    if op.kind in ('read', 'overwrite', 'erase', 'accumulate'):
        key = op.key
        if not isinstance(key, torch.Tensor) or key.shape != (HEADS, config.width()) or key.dtype != torch.float32 \
                or not bool(torch.isfinite(key).all()):
            return 'key'
        participating = key[torch.tensor(op.heads, device=key.device)]
        if config.addressing == 'exact':
            if not bool(((participating == 0) | (participating == 1)).all()) \
                    or not bool((participating.sum(-1) == 1).all()):
                return 'exact key is not one-hot'
        elif not bool(((participating.norm(dim=-1) - 1).abs() <= NORM_TOLERANCE).all()):
            return 'dense key is not normalized'
    if op.kind in ('overwrite', 'accumulate'):
        v = op.value
        if not isinstance(v, torch.Tensor) or v.shape != (HEADS, VALUE) or v.dtype != torch.float32 \
                or not bool(torch.isfinite(v).all()) or float(v.norm()) > VALUE_NORM_MAX:
            return 'value'
    if op.kind in ('overwrite', 'erase', 'accumulate', 'retain'):
        c = op.coefficient
        if not isinstance(c, torch.Tensor) or c.shape != (HEADS,) or not bool(torch.isfinite(c).all()) \
                or not bool(((c >= 0) & (c <= 1)).all()):
            return 'coefficient outside [0, 1]'
    return None


def prepare(cells: torch.Tensor, op: MemoryOp, config: MemoryConfig) -> tuple | None:
    """The operator call a validated operation needs: ``(name, tensors)`` on the explicit slice of
    ``cells [1, 4, 32, 32]`` (None for a no-operation). ``read`` takes ``(slice, key)``; ``apply`` takes
    ``(slice, key, value, erase, write, retain)``. Nothing is mutated."""
    if op.kind == 'noop':
        return None
    part = cells[0][..., config.explicit()]                                 # [4, 32, E]
    if op.kind == 'read':
        return 'read', (part, op.key.to(part.dtype))
    c = op.coefficient.to(part.dtype)
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    value = part.new_zeros(part.shape[:-1])
    if op.kind == 'retain':
        return 'apply', (part, part.new_zeros(HEADS, part.shape[-1]), value, zero, zero, c)
    if op.kind != 'erase':
        value = op.value.to(part.dtype)
    erase = zero if op.kind == 'accumulate' else c
    write = zero if op.kind == 'erase' else c
    return 'apply', (part, op.key.to(part.dtype), value, erase, write, one)


def operator(name: str, args: tuple) -> torch.Tensor:
    """The operator over one operation (``args`` as ``prepare`` gives them) or over a stack of them."""
    if name == 'read':
        return read(*args)
    part, key, value, erase, write, retain = args
    return apply(part, key, value, erase=erase, write=write, retain=retain)


def finish(cells: torch.Tensor, op: MemoryOp, config: MemoryConfig, result: torch.Tensor | None) -> tuple:
    """``(new cells, read)`` from the operator's result. The input tensor is never modified; a read returns the
    input tensor itself. Only the explicit slice of participating heads changes."""
    if op.kind == 'noop':
        return cells, None
    mask = torch.tensor(op.heads, device=cells.device)
    if op.kind == 'read':
        return cells, result * mask[:, None]
    explicit = config.explicit()
    part = cells[0][..., explicit]
    new = torch.where(mask[:, None, None], result, part)
    if not bool(torch.isfinite(new).all()):
        raise FloatingPointError('the transition would leave the state non-finite; nothing was changed')
    out = cells.clone()
    out[0][..., explicit] = new
    if not torch.equal(out[..., :PROTECTED], cells[..., :PROTECTED]):
        raise RuntimeError('protected columns changed')
    return out, None


def execute(cells: torch.Tensor, op: MemoryOp, config: MemoryConfig) -> tuple:
    """``(new cells, read)`` for a validated operation on ``cells [1, 4, 32, 32]``."""
    request = prepare(cells, op, config)
    return finish(cells, op, config, None if request is None else operator(*request))


# ------------------------------------------------------------------ the byte step under a policy
def byte_step(tower, z: torch.Tensor, cells: torch.Tensor, tail: torch.Tensor, config: MemoryConfig,
              protect: torch.Tensor | None = None) -> tuple:
    """The frozen block over byte inputs ``z [B, T, 128]`` under the memory policy: ``(h, cells, tail)``.

    ``augment`` is the canonical block. ``override`` moves the gates toward identity by ``protect [B, 4]``.
    ``partition`` restricts the byte keys, queries and update to the byte columns."""
    block = tower.core.backbone.blocks[0]
    if config.policy == 'augment':
        return block(z, cells, tail)
    ersa = block.ersa
    x = block.norm(z)
    query, key, value, retain, erase, write, opened, new_tail = ersa.signals(x, tail)
    columns = config.byte_slice()
    if config.policy == 'partition':
        q = unit(query[..., columns])
        k = unit(key[..., columns])
        active = cells[..., columns]
    else:                                                   # override: every unprotected column, gates moved
        q, k = query, key
        active = torch.cat((torch.zeros_like(cells[..., :PROTECTED]), cells[..., PROTECTED:]), -1)
        if protect is not None:
            p = protect[:, None, :].to(retain.dtype)
            retain = retain + p * (1 - retain)
            write, erase = write * (1 - p), erase * (1 - p)
    precision = cells.dtype
    signals = [t.to(precision) for t in (q, k, value, retain, erase, write)]
    out, after = chunked_scan(active, *signals, block=ersa.scan_block)
    if ersa.read_norm:
        out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    if opened is not None:
        out = out * opened[..., None]
    y = ersa.out(out.flatten(-2))
    mixed = z + y
    h = mixed + block.channel(block.channel_norm(mixed))
    if config.policy == 'partition':
        new_cells = cells.clone()
        new_cells[..., columns] = after
    else:
        new_cells = torch.cat((cells[..., :PROTECTED], after[..., PROTECTED:]), -1)
    return h, new_cells, new_tail


def orient(tower, x: torch.Tensor, signal: torch.Tensor | None) -> tuple:
    """Partition-policy orientation over ``x [B, T]`` from a fresh state: ``(h, geometry, final cells)``.
    Explicit columns never influence it, so it is computed for all positions at once, chunk by chunk as
    serving computes it (``UnifiedTower.encode_bytes`` applies the partitioned byte step)."""
    state = tower.new_state(len(x))
    if signal is not None:
        tower.condition(state, signal)
    geometry = tower.geometry.addressed(state.cells[0]).flatten(1)
    h = tower.orient(x, state)
    return h, geometry, state.cells[0]
