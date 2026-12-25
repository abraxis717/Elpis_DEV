"""R14: explicit-memory execution over episodes, batched, for training and hard evaluation.

Per position the controller proposes typed operations from the orientation and the current and previous byte
embeddings. They execute as the ERSA kernel's delta step on the explicit column slice of each row's own state
(the kernel's serial reference, so one-hot keys and binary gates are bit-exact). The read at a position follows
that position's write. A read reaches the decision two ways: a message to the integration, and a gated copy of
the estimate's direction into the decision latent.

Proposals come from the learned controller, from fixture annotations (oracle: diagnostic only), from a fixed
rule, or at random. ``hard`` proposals (threshold, argmax) are what serving executes; ``sample`` draws the same
discrete operations with an exploration floor and passes gradients straight through (training); ``soft`` is the
relaxation, reported beside hard execution and never served.

Interventions added to ``forward``'s: ``memory`` (reads return zero) and ``resident`` (no resident read returns
anything, so the retrieved value source is empty as well); ``ersa`` and ``ersa_recurrence`` act on the policy's
own orientation before the controller sees it.
"""
from __future__ import annotations

import dataclasses

import torch
from torch.nn import functional as F

from elpis_tower.components.ersa.kernel import chunked_scan, delta_step, read_cells, serial_scan

from . import evolution, faculties as ops, forward
from .memory import HEADS, PROTECTED, VALUE, MemoryConfig, orient as partition_orient, unit
from .memory_control import KEY_SOURCES, VALUE_SOURCES

MODES = ('soft', 'hard', 'st', 'sample')
OFFSETS = (0, 1, 2)                  # byte sources of KEY_SOURCES: the byte at t, t-1, t-2
TRACES = 2


@dataclasses.dataclass
class Proposals:
    write: torch.Tensor                        # [B, T] gate values used forward
    erase: torch.Tensor
    read: torch.Tensor
    copy: torch.Tensor
    write_key: torch.Tensor                    # [B, T, 5] source weights (one-hot when discrete)
    read_key: torch.Tensor
    write_value: torch.Tensor                  # [B, T, 3]
    retain: torch.Tensor | None = None         # [B, T, 4] (subspaces)
    protect: torch.Tensor | None = None        # [B, T, 4] (override)
    logits: dict | None = None

    def detached_operations(self) -> 'Proposals':
        """No task gradient into operation decisions (immediate-supervision-only credit)."""
        d = lambda t: None if t is None else t.detach()         # noqa: E731
        return dataclasses.replace(self, write=d(self.write), erase=d(self.erase), read=d(self.read),
                                   write_key=d(self.write_key), read_key=d(self.read_key),
                                   write_value=d(self.write_value), retain=d(self.retain), protect=d(self.protect))


def gate(logit: torch.Tensor, mode: str, generator=None, floor: float = 0.0, temperature: float = 1.0):
    """A binary operation gate: relaxed, thresholded, or sampled; straight-through forms are exactly 0 or 1
    forward."""
    if mode == 'soft':
        return torch.sigmoid(logit / temperature)
    hard = (logit > 0).to(logit.dtype)
    if mode == 'hard':
        return hard
    p = torch.sigmoid(logit)
    if mode == 'st':
        return hard + (p - p.detach())
    behaviour = (1 - floor) * p.detach() + floor / 2
    sample = (torch.rand(p.shape, generator=generator) < behaviour).to(p.dtype)
    return sample + (p - p.detach())


def choose(logits: torch.Tensor, mode: str, generator=None, floor: float = 0.0, temperature: float = 1.0):
    """A source selection over the last dimension, as weights."""
    if mode == 'soft':
        return torch.softmax(logits / temperature, -1)
    n = logits.shape[-1]
    if mode in ('hard', 'st'):
        hard = F.one_hot(logits.argmax(-1), n).to(logits.dtype)
        if mode == 'hard':
            return hard
        p = torch.softmax(logits, -1)
        return hard + (p - p.detach())
    p = torch.softmax(logits, -1)
    behaviour = (1 - floor) * p.detach() + floor / n
    index = torch.multinomial(behaviour.reshape(-1, n), 1, generator=generator).reshape(p.shape[:-1])
    return F.one_hot(index, n).to(p.dtype) + (p - p.detach())


def shift(t: torch.Tensor, k: int) -> torch.Tensor:
    """``t`` moved ``k`` positions later (dimension 1), zero filled."""
    if k == 0:
        return t
    return torch.cat((torch.zeros_like(t[:, :k]), t[:, :-k]), 1)


def available(B: int, T: int, k: int, dtype, device) -> torch.Tensor:
    """``[B, T]``: whether position ``t - k`` exists."""
    return (torch.arange(T, device=device) >= k).to(dtype).expand(B, T)


def traces(emb: torch.Tensor, decays: tuple) -> list:
    """Causal exponential traces of the byte embeddings, one per decay."""
    out = []
    for a in decays:
        state, rows = torch.zeros_like(emb[:, 0]), []
        for t in range(emb.shape[1]):
            state = a * state + (1 - a) * emb[:, t]
            rows.append(state)
        out.append(torch.stack(rows, 1))
    return out


def key_table(config: MemoryConfig, controller, x: torch.Tensor, emb: torch.Tensor,
              h: torch.Tensor | None, history: list | None = None) -> torch.Tensor:
    """``[B, T, 5, E]``: the key each source would give at each position (zero: no operand, no address).
    ``history`` supplies the multiscale traces when ``x`` is a window of a longer stream."""
    B, T = x.shape
    E = config.width()
    keys = []
    if config.addressing == 'exact':
        for k in OFFSETS:
            column = config.constants + shift(x, k).remainder(config.addresses)
            keys.append(F.one_hot(column, E).to(emb.dtype) * available(B, T, k, emb.dtype, emb.device)[..., None])
        for i in range(2):
            keys.append(F.one_hot(torch.full((B, T), i, device=emb.device), E).to(emb.dtype))
    else:
        if history is None and config.temporal == 'multiscale':
            history = traces(emb, config.traces)
        for k in OFFSETS:
            operand = shift(emb, k)
            if config.temporal in ('present', 'subspaces'):
                parts = [operand]
            elif config.temporal == 'displaced':
                parts = [operand, shift(emb, k + 1)]
            elif config.temporal == 'multiscale':
                parts = [operand, shift(emb, k + 1), shift(history[0], k), shift(history[1], k)]
            elif config.temporal == 'history_control':
                parts = [operand] * 4
            else:                                              # the orientation preceding the operand
                if h is None:
                    raise ValueError('orientation-composed addresses need the orientation before the operand')
                parts = [operand, shift(h, k + 1)]
            keys.append(controller.dense_key(parts) * available(B, T, k, emb.dtype, emb.device)[..., None])
        constant = controller.constant()
        keys += [constant[i].expand(B, T, E) for i in range(2)]
    return torch.stack(keys, 2)


def value_table(tower, config: MemoryConfig, x: torch.Tensor, emb: torch.Tensor,
                retrieved: tuple) -> tuple:
    """``([B, T, 3, 128] gain-scaled values, [B, T, 3] availability)`` for the value sources."""
    B, T = x.shape
    value, has = retrieved
    if not config.value_retrieval:
        has = torch.zeros_like(has)
    values = torch.stack((emb, shift(emb, 1), value), 2) * config.value_gain
    present = torch.stack((available(B, T, 0, emb.dtype, emb.device), available(B, T, 1, emb.dtype, emb.device), has), 2)
    return values * present[..., None], present


def retrieved_value(tower, h: torch.Tensor, pages: tuple, ablate, generator, gold=None) -> tuple:
    """The byte embedding of the value byte of the page the current query selects (first hop), and whether one
    was selected. Gradient to the query passes through the softmax over the same candidates. ``gold`` (oracle
    operands) selects that page instead."""
    keys, values, mask = pages
    if gold is not None:
        has = (gold >= 0) & (torch.zeros_like(gold) if 'resident' in ablate else torch.ones_like(gold)).bool()
        value = tower.core.backbone.embed.weight[torch.gather(values, 1, gold.clamp_min(0))]
        return value * has[..., None], has.to(value.dtype)
    sub = tower.relational
    cfg = sub.config
    u = h + sub.emit('orient.query', h=h) if cfg.enabled('orient.query') and 'relation:orient.query' not in ablate \
        else h
    if 'query_noise' in ablate:
        noise = torch.randn(u.shape, generator=generator, dtype=u.dtype, device='cpu').to(u.device)
        u = u + 0.5 * u.norm(dim=-1, keepdim=True) / u.shape[-1] ** 0.5 * noise
    s = ops.scores(tower, u, keys, mask)
    has = torch.isfinite(s).any(-1)
    safe = s.masked_fill(~has[..., None], 0.0)
    table = tower.core.backbone.embed.weight[values]                              # [B, P, 128]
    soft = torch.einsum('btp,bpd->btd', torch.softmax(safe * cfg.temperature, -1), table)
    hard = torch.gather(table, 1, safe.argmax(-1)[..., None].expand(-1, -1, table.shape[-1]))
    value = hard + (soft - soft.detach())
    if 'resident' in ablate:
        has = torch.zeros_like(has)
    return value * has[..., None], has.to(value.dtype)


def page_table(tower, ep, ablate) -> tuple:
    keys = ops.page_keys(tower, ep.pages)
    values = ep.pages[:, :, tower.relational.config.cursor].long()
    mask = ops.cue_mask(ep.pages, tower.relational.config.namespace.encode())
    if 'evidence_substitution' in ablate:
        keys, values, mask = keys.roll(1, 0), values.roll(1, 0), mask.roll(1, 0)
    return keys, values, mask


def proposals(config: MemoryConfig, controller, out: dict, mode: str, generator, floor: float,
              temperature: float, shape: tuple, annotations: dict | None, rates: tuple | None) -> Proposals:
    """Operations from the controller outputs ``out`` (leading shape ``shape = [B, T']``) under the configured
    source of decisions."""
    g = lambda name: gate(out[name][..., 0], mode, generator, floor, temperature)   # noqa: E731
    c = lambda name: choose(out[name], mode, generator, floor, temperature)           # noqa: E731
    retain = torch.sigmoid(out['retention']) if 'retention' in out else None
    protect = gate(out['protect'], mode, generator, floor, temperature) if 'protect' in out else None
    source = config.controller
    if source == 'learned':
        return Proposals(g('write_gate'), g('erase_gate'), g('read_gate'), g('copy'), c('write_key'),
                         c('read_key'), c('write_value'), retain, protect, out)
    B, T = shape
    dtype, device = out['copy'].dtype, out['copy'].device
    zero, one = torch.zeros(B, T, dtype=dtype, device=device), torch.ones(B, T, dtype=dtype, device=device)
    onehot = lambda index, n: F.one_hot(index, n).to(dtype)                        # noqa: E731
    if source == 'oracle':
        a = annotations
        read = a['read'].to(dtype)
        return Proposals(a['write'].to(dtype), a['erase'].to(dtype), read, read, onehot(a['key'], len(KEY_SOURCES)),
                         onehot(a['read_key'], len(KEY_SOURCES)), onehot(a['value'], len(VALUE_SOURCES)),
                         None, protect, out)
    if source == 'fixed':
        back2 = torch.full((B, T), KEY_SOURCES.index('back2'), device=device)
        prev = torch.full((B, T), KEY_SOURCES.index('prev'), device=device)
        cur = torch.full((B, T), VALUE_SOURCES.index('cur'), device=device)
        return Proposals(one, zero, one, g('copy'), onehot(back2, len(KEY_SOURCES)),
                         onehot(prev, len(KEY_SOURCES)), onehot(cur, len(VALUE_SOURCES)), None, protect, out)
    if rates is None:
        raise ValueError('random operations need their rates')
    draw = lambda p: (torch.rand(B, T, generator=generator, device='cpu') < p).to(dtype).to(device)   # noqa: E731
    pick = lambda n: onehot(torch.randint(0, n, (B, T), generator=generator, device='cpu').to(device), n)  # noqa
    return Proposals(draw(rates[0]), draw(rates[1]), draw(rates[2]), g('copy'), pick(len(KEY_SOURCES)),
                     pick(len(KEY_SOURCES)), pick(len(VALUE_SOURCES)), None, protect, out)


def selected(props: Proposals, keys: torch.Tensor, values: torch.Tensor, present: torch.Tensor) -> dict:
    """The operations the proposals denote: keys ``[B, T, E]``, value ``[B, T, 128]``, effective gates. A write
    of an absent value is blocked; a write erases what its key holds (overwrite), an erase alone removes it."""
    write = props.write * (props.write_value * present).sum(-1)
    return {'write_key': torch.einsum('bts,btse->bte', props.write_key, keys),
            'read_key': torch.einsum('bts,btse->bte', props.read_key, keys),
            'value': torch.einsum('btv,btvd->btd', props.write_value, values),
            'write': write, 'erase': 1 - (1 - props.erase) * (1 - write), 'retain': props.retain}


def _expand(t: torch.Tensor) -> torch.Tensor:
    return t[..., None, :].expand(*t.shape[:-1], HEADS, t.shape[-1])


def recurrence(chosen: dict, exact: bool = True) -> tuple:
    """The explicit memory over all positions (partition policy): reads ``[B, T, 4, 32]`` and the final explicit
    state ``[B, 4, 32, E]``. ``exact`` is the kernel's serial reference (bit-exact for one-hot keys and binary
    gates, used to evaluate); otherwise its chunked form, algebraically equal and much faster to differentiate
    (training)."""
    B, T, E = chosen['write_key'].shape
    state = chosen['write_key'].new_zeros(B, HEADS, VALUE, E)
    write = chosen['write'][..., None].expand(B, T, HEADS)
    erase = chosen['erase'][..., None].expand(B, T, HEADS)
    retain = torch.ones_like(write) if chosen['retain'] is None else chosen['retain']
    scan = serial_scan if exact else chunked_scan
    return scan(state, _expand(chosen['read_key']), _expand(chosen['write_key']),
                chosen['value'].reshape(B, T, HEADS, VALUE), retain, erase, write)


def interleaved(tower, config: MemoryConfig, signals: tuple, z: torch.Tensor, cells: torch.Tensor,
                step) -> tuple:
    """The augment and override policies: the frozen byte step and the explicit operations share columns, so
    positions run one at a time. ``signals`` are the byte signals of every position (they do not depend on the
    state); ``step(t, h_t)`` returns the position's chosen explicit operations (``selected`` form, ``[B, 1]``)
    and its protect gate. Returns ``(h, reads, final cells)``."""
    block = tower.core.backbone.blocks[0]
    ersa = block.ersa
    query, key, value, retain, erase, write, opened = signals
    B, T = z.shape[:2]
    protect = z.new_zeros(B, HEADS)
    hs, reads = [], []
    for t in range(T):
        kept = cells[..., :PROTECTED]
        active = torch.cat((torch.zeros_like(kept), cells[..., PROTECTED:]), -1)
        r, e, w = retain[:, t], erase[:, t], write[:, t]
        if config.policy == 'override':
            r = r + protect * (1 - r)
            w, e = w * (1 - protect), e * (1 - protect)
        after = delta_step(active, key[:, t], value[:, t], retain=r, erase=e, write=w)
        out = read_cells(after, query[:, t])
        if ersa.read_norm:
            out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        if opened is not None:
            out = out * opened[:, t][..., None]
        mixed = z[:, t:t + 1] + ersa.out(out.flatten(-2))[:, None, :]
        h = mixed + block.channel(block.channel_norm(mixed))
        hs.append(h)
        chosen, gates_protect = step(t, h)
        explicit = after[..., PROTECTED:]
        k = _expand(chosen['write_key'])[:, 0]
        v = chosen['value'][:, 0].reshape(B, HEADS, VALUE)
        g = lambda name: chosen[name][:, :1].expand(B, HEADS)                  # noqa: E731
        r2 = torch.ones_like(g('write')) if chosen['retain'] is None else chosen['retain'][:, 0]
        explicit = delta_step(explicit, k, v, retain=r2, erase=g('erase'), write=g('write'))
        cells = torch.cat((kept, explicit), -1)
        reads.append(read_cells(explicit, _expand(chosen['read_key'])[:, 0]))
        if gates_protect is not None:
            protect = gates_protect[:, 0]                   # decides how the next byte treats the state
    return torch.cat(hs, 1), torch.stack(reads, 1), cells


def readout(controller, estimate: torch.Tensor, read: torch.Tensor, copy: torch.Tensor) -> tuple:
    """``(message [B, T, w], copy gate [B, T], copy direction [B, T, 128])``; a zero read contributes nothing."""
    message = controller.message(estimate) * read[..., None]
    size = estimate.pow(2).mean(-1, keepdim=True)
    direction = estimate / (size + 1e-8).sqrt() * (size > 0)
    return message, read * copy, direction


def assemble(trace: forward.Trace, message: torch.Tensor, gate_: torch.Tensor,
             direction: torch.Tensor) -> evolution.Trace:
    """The plan traces with the read's message added to the recall slot and its copy."""
    width = message.shape[-1]
    messages = torch.cat((trace.messages[..., :-width], trace.messages[..., -width:] + message), -1)
    fields = {f.name: getattr(trace, f.name) for f in dataclasses.fields(trace)}
    if fields.get('copy_value') is not None:
        raise ValueError('one copy route: the register copy and the memory copy are not combined')
    fields.update(messages=messages, copy_gate=gate_, copy_value=direction)
    return evolution.Trace(**fields)


@dataclasses.dataclass
class Record:
    """What the memory did on one episode, for supervision, credit, ablations and measurement."""
    props: Proposals
    chosen: dict
    reads: torch.Tensor                       # [B, T, 4, 32]
    estimate: torch.Tensor                    # [B, T, 128]
    h: torch.Tensor
    keys: torch.Tensor                        # [B, T, 5, E]
    values: torch.Tensor                      # [B, T, 3, 128]
    present: torch.Tensor                     # [B, T, 3]
    base: forward.Trace                       # the plan traces without memory
    signals: tuple | None = None              # byte signals (interleaved policies)
    cells: torch.Tensor | None = None         # final state


def run(tower, ep, *, routes: forward.Routes = forward.Routes(), decisions: str = 'soft', mode: str = 'hard',
        ablate=frozenset(), generator: torch.Generator | None = None, floor: float = 0.0,
        temperature: float = 1.0, gate_temperature: float = 1.0, rates: tuple | None = None,
        oracle_pages: bool = False, detach: bool = False) -> tuple:
    """``(trace, record)`` of episode ``ep`` under the tower's memory configuration. ``decisions`` are the
    plan decisions of ``forward.run``; ``mode`` the memory operations'."""
    cfg = tower.relational.config
    config = cfg.memory
    controller = tower.relational.memory
    if config is None:
        raise ValueError('the tower has no memory configuration')
    if mode not in MODES:
        raise ValueError(f'memory mode in {MODES}')
    if tower.lexical is not None and tower.lexical.enabled:
        raise ValueError('explicit memory does not combine with lexical fusion')
    B, T = ep.x.shape
    x = ep.x
    model = tower.core.backbone
    emb = model.embed(x)
    previous = shift(emb, 1)
    pages = page_table(tower, ep, ablate)
    orient_faculty = tower.relational.faculties['orient']
    annotations = getattr(ep, 'ops', None)
    if config.controller == 'oracle' and annotations is None:
        raise ValueError('oracle operations need annotated episodes')
    zero_read = not config.read_access or 'memory' in ablate

    if config.policy == 'partition':
        h, geometry, _ = partition_orient(tower, x, ep.signal)
        if 'ersa_recurrence' in ablate:
            state = tower.new_state(B * T)
            if ep.signal is not None:
                tower.condition(state, ep.signal.repeat_interleave(T))
            z = emb.reshape(B * T, 1, -1)
            from .memory import byte_step
            h = byte_step(tower, z, state.cells[0], state.tails[0], config)[0].reshape(B, T, -1)
        if 'ersa' in ablate:
            h = h.roll(1, 0)
        out = controller(orient_faculty, h, emb, previous)
        props = proposals(config, controller, out, mode, generator, floor, temperature, (B, T), annotations, rates)
        if detach:
            props = props.detached_operations()
        keys = key_table(config, controller, x, emb, h)
        gold = ep.gold[..., 0] if config.controller == 'oracle' or oracle_pages else None
        retrieved = retrieved_value(tower, h, pages, ablate, generator, gold)
        values, present = value_table(tower, config, x, emb, retrieved)
        chosen = selected(props, keys, values, present)
        reads, final = recurrence(chosen, exact=mode == 'hard')
        signals, cells = None, final
    else:
        if 'ersa_recurrence' in ablate:
            raise ValueError('ersa_recurrence is defined for the partition policy')
        state = tower.new_state(B)
        if ep.signal is not None:
            tower.condition(state, ep.signal)
        geometry = tower.geometry.addressed(state.cells[0]).flatten(1)
        block = model.blocks[0]
        query, key, value, retain, erase, write, opened, _ = block.ersa.signals(block.norm(emb), state.tails[0])
        signals = (query, key, value, retain, erase, write, opened)
        keys = key_table(config, controller, x, emb, None)
        collected: dict = {'props': [], 'values': [], 'present': [], 'chosen': []}

        def step(t, h_t):
            out_t = controller(orient_faculty, h_t, emb[:, t:t + 1], previous[:, t:t + 1])
            one = None if annotations is None else {k: v[:, t:t + 1] for k, v in annotations.items()}
            props_t = proposals(config, controller, out_t, mode, generator, floor, temperature, (B, 1), one, rates)
            if detach:
                props_t = props_t.detached_operations()
            gold = ep.gold[:, t:t + 1, 0] if config.controller == 'oracle' or oracle_pages else None
            retrieved = retrieved_value(tower, h_t, pages, ablate, generator, gold)
            values_t, present_t = _value_row(config, x, emb, retrieved, t)
            chosen_t = selected(props_t, keys[:, t:t + 1], values_t, present_t)
            for name, item in (('props', props_t), ('values', values_t), ('present', present_t),
                               ('chosen', chosen_t)):
                collected[name].append(item)
            return chosen_t, props_t.protect

        h, reads, cells = interleaved(tower, config, signals, emb, state.cells[0], step)
        h = tower.expert('orient', h)
        props = _join_props(collected['props'])
        values, present = torch.cat(collected['values'], 1), torch.cat(collected['present'], 1)
        chosen = {k: None if collected['chosen'][0][k] is None else
                  torch.cat([c[k] for c in collected['chosen']], 1) for k in collected['chosen'][0]}
        if 'ersa' in ablate:
            h = h.roll(1, 0)

    estimate = reads.flatten(-2) / config.value_gain
    if zero_read:
        estimate = torch.zeros_like(estimate)
    passed = frozenset(a for a in ablate if a not in ('ersa', 'ersa_recurrence', 'memory'))
    if cfg.extension is not None:                     # R14J: operand lookups beside explicit memory
        if cfg.extension.stimulates():
            raise ValueError('explicit memory is not combined with stimulation')
        base = evolution.run(tower, ep, routes=routes, decisions=decisions, oracle_pages=oracle_pages,
                             ablate=passed, generator=generator, gate_temperature=gate_temperature,
                             orientation=(h, geometry))
    else:
        base = forward.run(tower, ep, routes=routes, decisions=decisions, oracle_pages=oracle_pages, ablate=passed,
                           generator=generator, gate_temperature=gate_temperature, orientation=(h, geometry))
    message, copy_gate, direction = readout(controller, estimate, props.read, props.copy)
    trace = assemble(base, message, copy_gate, direction)
    return trace, Record(props, chosen, reads, estimate, h, keys, values, present, base, signals, cells)


def _value_row(config: MemoryConfig, x: torch.Tensor, emb: torch.Tensor, retrieved: tuple, t: int) -> tuple:
    value, has = retrieved                                        # [B, 1, 128], [B, 1]
    B = len(x)
    previous = emb[:, t - 1:t] if t else torch.zeros_like(emb[:, :1])
    values = torch.stack((emb[:, t:t + 1], previous, value), 2) * config.value_gain
    present = torch.stack((torch.ones(B, 1, dtype=emb.dtype, device=emb.device),
                           torch.full((B, 1), float(t > 0), dtype=emb.dtype, device=emb.device), has), 2)
    return values * present[..., None], present


def _join_props(items: list) -> Proposals:
    def join(name):
        parts = [getattr(p, name) for p in items]
        return None if parts[0] is None else torch.cat(parts, 1)
    logits = None if items[0].logits is None else {k: torch.cat([p.logits[k] for p in items], 1)
                                                    for k in items[0].logits}
    return Proposals(*(join(n) for n in ('write', 'erase', 'read', 'copy', 'write_key', 'read_key', 'write_value',
                                         'retain', 'protect')), logits)


def counterfactual(tower, record: Record, writes: torch.Tensor) -> torch.Tensor:
    """Estimates ``[K, B, T, 128]`` had the write gates been each of ``writes [K, B, T]`` (every other proposal and
    the orientation as they were): one replay with the variants as extra rows. Under the interleaved policies this
    is the direct effect through the explicit reads."""
    config = tower.relational.config.memory
    K, B, T = writes.shape
    rows = lambda t: None if t is None else t.repeat(K, *([1] * (t.dim() - 1)))      # noqa: E731
    base = record.props
    props = Proposals(writes.reshape(K * B, T).to(base.write.dtype), rows(base.erase), rows(base.read),
                      rows(base.copy), rows(base.write_key), rows(base.read_key), rows(base.write_value),
                      rows(base.retain), rows(base.protect))
    chosen = selected(props, rows(record.keys), rows(record.values), rows(record.present))
    if config.policy == 'partition':
        reads, _ = recurrence(chosen, exact=False)
    elif chosen['retain'] is None:
        reads = _merged_replay(config, tuple(rows(t) if t is not None else None for t in record.signals), chosen,
                               None if props.protect is None else props.protect.detach())
    else:
        query, key, value, retain, erase, write_b, _ = (rows(t) if t is not None else None for t in record.signals)
        state = tower.core.backbone.new_state(K * B).cells[0]                # protected columns take no part
        protect = state.new_zeros(K * B, HEADS)
        outs = []
        for t in range(T):
            kept = state[..., :PROTECTED]
            active = torch.cat((torch.zeros_like(kept), state[..., PROTECTED:]), -1)
            r, e, w = retain[:, t], erase[:, t], write_b[:, t]
            if config.policy == 'override':
                r = r + protect * (1 - r)
                w, e = w * (1 - protect), e * (1 - protect)
            after = delta_step(active, key[:, t], value[:, t], retain=r, erase=e, write=w)
            explicit = after[..., PROTECTED:]
            k = _expand(chosen['write_key'][:, t])
            v = chosen['value'][:, t].reshape(K * B, HEADS, VALUE)
            g = lambda name: chosen[name][:, t, None].expand(K * B, HEADS)      # noqa: E731
            r2 = torch.ones_like(g('write')) if chosen['retain'] is None else chosen['retain'][:, t]
            explicit = delta_step(explicit, k, v, retain=r2, erase=g('erase'), write=g('write'))
            state = torch.cat((kept, explicit), -1)
            outs.append(read_cells(explicit, _expand(chosen['read_key'][:, t])))
            if props.protect is not None:
                protect = props.protect[:, t].detach()
        reads = torch.stack(outs, 1)
    estimate = reads.flatten(-2) / config.value_gain
    if not config.read_access:
        estimate = torch.zeros_like(estimate)
    return estimate.reshape(K, B, T, -1)


def _merged_replay(config: MemoryConfig, signals: tuple, chosen: dict, protect: torch.Tensor | None) -> torch.Tensor:
    """The interleaved recurrence with every proposal known, as one chunked scan of ``2T`` steps (byte step, then
    the explicit operation on the full columns): reads ``[B, T, 4, 32]``, to rounding equal to the loop."""
    query, key, value, retain, erase, write, _ = signals
    B, T = chosen['write'].shape
    shield = torch.zeros(B, T, HEADS, device=chosen['write'].device)  # protect of position t-1 decides byte step t
    if config.policy == 'override' and protect is not None:
        shield[:, 1:] = protect[:, :-1]
    r = retain + shield * (1 - retain)
    w, e = write * (1 - shield), erase * (1 - shield)
    pad = lambda x: torch.cat((x.new_zeros(*x.shape[:-1], PROTECTED), x), -1)      # noqa: E731
    explicit_key = pad(_expand(chosen['write_key']))
    explicit_query = pad(_expand(chosen['read_key']))
    gates = lambda name: chosen[name][..., None].expand(B, T, HEADS)               # noqa: E731
    merge = lambda a, b: torch.stack((a, b), 2).flatten(1, 2)                      # noqa: E731
    queries = merge(torch.zeros_like(explicit_query), explicit_query)
    keys = merge(key, explicit_key)
    values = merge(value, chosen['value'].reshape(B, T, HEADS, VALUE))
    state = key.new_zeros(B, HEADS, VALUE, key.shape[-1])
    reads, _ = chunked_scan(state, queries, keys, values, merge(r, torch.ones_like(r)), merge(e, gates('erase')),
                            merge(w, gates('write')))
    return reads[:, 1::2]


def plan_logits(tower, trace) -> torch.Tensor:
    return evolution.plan_logits(tower, trace)
