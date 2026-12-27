"""The one action engine of native control. Training, evaluation, live sessions and packed batching all run these
transitions; they differ only in batching and in who chooses: the trained heads, or (while teaching) the labelled
program, which only ever selects a legal choice the heads could have made. Forward values are always the hard,
executed ones (straight-through where a gradient needs a relaxation), so a taught step and a served step compute
the same tensors for the same choice.

The labelled program is read at every state as an expert: the next unmet goal, retried after a mistake, or
'unresolved' when the operand it needs is no longer visible. It never reaches the served path.
"""
from __future__ import annotations

import dataclasses

import torch
from torch.nn import functional as F

from ..relational import faculties as ops
from ..si.identity import features
from . import harp, memory as bank, r17
from .interfaces import WINDOW
from .tasks import FINISH, GOALS, MISSING, QUERY, REFINE, REVISE, STORE, UNRESOLVED, page_status

ANSWER_SCALE = 8.0             # training only: the frozen decode scores an exact copy at CE 3.1 unscaled
APRA_CAP = 0.125                                   # an orientation revision moves at most this fraction of h0
RESOLVED, UNRESOLVED_OUT, EXHAUSTED = 0, 1, 2
KEY_CONSTS = (3, 4)                                 # key-source indices of const0 and const1
PONDER = 0.01                                       # price of an expected internal transformation (training)


@dataclasses.dataclass(frozen=True)
class Options:
    teacher: float = 0.0               # probability of executing the labelled choice (per row and decision)
    supervise: bool = False            # collect labelled losses
    max_reads: int = 16
    oracle: frozenset = frozenset()    # diagnostics: engage, memory, keys, ops, output, status
    no_memory: bool = False
    no_slots: bool = False
    no_feedback: bool = False
    no_apra: bool = False
    no_evidence: bool = False
    verify_ties: bool = True           # break exact ranking ties by key bytes (declared; False is the control)
    supplied_count: bool = False       # labelled control: read the labelled number of times, then finish
    apra: str | None = None            # override the configured APRA variant
    seed: int = 0
    carry: bool = True                 # R18: run a persisting SI's positions in session order, carrying its state
    refine_repeat: int = 1             # diagnostic: APRA refinements applied to each observation (1: as trained)
    probe_event: int = -1              # counterfactual credit: the decision examined
    force_op: int = -1                 # ... and the operation forced there (rows where it is legal)
    collect: dict | None = None        # owner -> labelled inputs gathered for its isolation stage
    trace: list | None = None          # diagnostics: one record per event (never read by execution)
    override: object = None            # diagnostics: (event, rows) -> the operation forced per row (-1: none)
    record: list | None = None         # decision distributions, in call order (preservation targets)
    ablate: frozenset = frozenset()    # R17 removals: adapter:composer_z|segment|reader|suff|present|anchor|expert,
    #                                    native: revision payload zero/shuffle, counter hidden, revise removed,
    #                                    evidence swapped between rows, composer z swapped (composer_z arms);
    #                                    R18: si, identity, sufficiency, si_* (see si.core)


def options(**kw) -> Options:
    if 'oracle' in kw:
        kw['oracle'] = frozenset(kw['oracle'])
    return Options(**kw)


class Losses:
    """Per-name lists of per-row losses with a category each, averaged per category and then over categories."""

    def __init__(self):
        self.items: dict = {}
        self.rows: dict = {}                     # the action row of every item (-1: a per-byte signal)

    def add(self, name: str, values: torch.Tensor, category: torch.Tensor | int = 0, rows=None) -> None:
        if values.numel():
            cat = category if torch.is_tensor(category) else torch.full((len(values),), category)
            self.items.setdefault(name, []).append((values, cat))
            self.rows.setdefault(name, []).append(torch.full((len(values),), -1) if rows is None else rows)

    def mean(self, name: str) -> torch.Tensor | None:
        if name not in self.items:
            return None
        values = torch.cat([v for v, _ in self.items[name]])
        cats = torch.cat([c for _, c in self.items[name]])
        return torch.stack([values[cats == c].mean() for c in cats.unique()]).mean()


def set_ce(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """``-log sum_{allowed} p`` per row (rows must allow something)."""
    logp = F.log_softmax(logits, -1)
    return -torch.logsumexp(logp.masked_fill(~allowed, float('-inf')), -1)


def windows(x: torch.Tensor) -> torch.Tensor:
    """``[B, T, WINDOW]``: bytes t-3..t (0 before the start)."""
    padded = F.pad(x, (WINDOW - 1, 0))
    return padded.unfold(1, WINDOW, 1)


# ------------------------------------------------------------------ per byte: memory control and engagement
def memory_supervision(logits: dict, gold: dict, care: torch.Tensor, losses: Losses) -> None:
    """The memory controller's labelled losses, shared by episodes and the isolation stage."""
    for name in ('write', 'erase', 'read'):
        target = gold[name][care].float()
        bce = F.binary_cross_entropy_with_logits(logits[name][care], target, reduction='none')
        losses.add('memory_gate', bce, target.long() + 2 * ('write', 'erase', 'read').index(name))
    for name, gate in (('key', 'write'), ('value', 'write'), ('read_key', 'read')):
        where = gold[gate] & care
        if where.any():
            losses.add('memory_operand', F.cross_entropy(logits[name][where], gold[name][where], reduction='none'))


def perceive(tower, ep, h: torch.Tensor, tables: harp.Tables, opt: Options, losses: Losses | None,
             gen: torch.Generator) -> dict:
    """Memory-bank operations at every byte (the recurrence is the frozen one), then the engage decision."""
    nat = tower.relational.native
    cfg = nat.config
    emb = tower.core.backbone.embed.weight
    x = ep.x
    B, T = x.shape
    N = B * T
    flat_h = h.reshape(N, -1)
    prev = F.pad(x[:, :-1], (1, 0))
    back2 = F.pad(x[:, :-2], (2, 0))
    x3 = torch.stack((x, prev, back2), -1)
    logits = nat.memory_ops(emb, flat_h, x3.reshape(N, 3))
    logits = {k: v.reshape(B, T, *v.shape[1:]) for k, v in logits.items()}
    gold = ep.ops
    if losses is not None:
        memory_supervision(logits, gold, ep.memory_care, losses)
    forced = (torch.rand(B, T, generator=gen) < opt.teacher) & ep.memory_care
    if 'memory' in opt.oracle:
        forced = torch.ones_like(forced)
    pick = lambda name, value: torch.where(forced, gold[name], value)                      # noqa: E731
    write = pick('write', logits['write'] > 0)
    erase = pick('erase', logits['erase'] > 0)
    read = pick('read', logits['read'] > 0)
    key_src = pick('key', logits['key'].argmax(-1))
    value_src = pick('value', logits['value'].argmax(-1))
    read_src = pick('read_key', logits['read_key'].argmax(-1))
    sources = torch.stack((x, prev, back2, torch.full_like(x, -1), torch.full_like(x, -1)), -1)
    write_id = sources.gather(-1, key_src[..., None])[..., 0]
    write_const = torch.where(key_src >= 3, key_src - 3, -1)
    read_id = sources.gather(-1, read_src[..., None])[..., 0]
    read_const = torch.where(read_src >= 3, read_src - 3, -1)
    value_byte = torch.where(value_src == 1, prev, x)
    retrieved = (value_src == 2) & write
    if retrieved.any():                       # the retrieved value: the record of the current byte's own key
        at = retrieved.nonzero()
        table = tables.index[at[:, 0], at[:, 1]]
        key = x[at[:, 0], at[:, 1]][:, None].expand(-1, 16)
        q = harp.query_keys(tower, tower.relational.config.namespace.encode(), key)
        page, _, _, found = harp.rank(tables, q, table, key if opt.verify_ties else None)
        rec = harp.records(tables, table, page, found)
        value_byte = value_byte.clone()
        value_byte[retrieved] = rec[:, 24]
        write = write.clone()
        write[retrieved] = found
    recall = torch.zeros(B, T, dtype=torch.long)
    present = torch.zeros(B, T, dtype=torch.bool)
    if not opt.no_memory and bool((write | erase | read).any()):
        state = bank.Bank(B, cfg.addressing)
        for t in range(T):
            out = state.step(write_id[:, t], write_const[:, t], write[:, t], erase[:, t], emb[value_byte[:, t]],
                             read_id[:, t], read_const[:, t])
            byte, has = bank.recalled_byte(out, emb)
            recall[:, t] = byte
            present[:, t] = has & read[:, t]
        recall = recall * present
    window = windows(x)
    engage, r = nat.request(emb, flat_h, window.reshape(N, WINDOW), recall.reshape(N), present.reshape(N))
    if losses is not None:
        target = ep.engage.reshape(N).float()
        bce = F.binary_cross_entropy_with_logits(engage, target, reduction='none')
        losses.add('engage', bce, target.long())
    return {'window': window, 'recall': recall, 'present': present, 'engage_logit': engage.reshape(B, T),
            'r': r.reshape(B, T, -1), 'writes': write, 'erases': erase, 'reads_mem': read}


# ------------------------------------------------------------------ the action
def candidates(window, recall, present, record, has, slots) -> tuple:
    """``(content [n, C, 8], mask [n, C])``: the visible 8-byte segments a key or an answer may be copied from."""
    n, W = window.shape
    S = slots.shape[1]
    zero = lambda k: torch.zeros(n, k, dtype=torch.long)                                    # noqa: E731
    value = record[:, 24:32] * has[:, None]
    parts = [window[:, :, None].expand(-1, -1, 8),
             torch.cat((window[:, -2:], zero(6)), 1)[:, None],
             torch.cat((window[:, -3:], zero(5)), 1)[:, None],
             (recall * present)[:, None, None].expand(-1, 1, 8),
             value[:, :, None].expand(-1, -1, 8),
             torch.cat((value[:, 1:], zero(1)), 1)[:, None],
             slots[:, :, :1].expand(-1, -1, 8),
             torch.cat((slots[:, :, 1:], torch.zeros(n, S, 1, dtype=torch.long)), 2)]
    content = torch.cat(parts, 1)
    return content, content.any(-1)


def segment_targets(content, mask, key: torch.Tensor) -> tuple:
    """Valid choices per key segment over ``C`` candidates and 256 literal bytes: ``([n, 2, C+256], available)``.
    The identity segment must be copied from something visible (an unseen identity cannot be invented); a literal
    is also accepted for a relation segment that differs from the identity."""
    n, C = mask.shape
    segments = key.reshape(n, 2, 8)
    match = (content[:, None] == segments[:, :, None]).all(-1) & mask[:, None]
    uniform = (segments == segments[..., :1]).all(-1)
    differs = (segments[:, 1] != segments[:, 0]).any(-1)
    allow = torch.stack((torch.zeros(n, dtype=torch.bool), differs), 1) & uniform
    literal = F.one_hot(segments[..., 0].clamp(0, 255), 256).bool() & allow[..., None]
    valid = torch.cat((match, literal), -1)
    return valid, valid.any(-1).all(-1)


def segment_content(content, choice: torch.Tensor) -> torch.Tensor:
    """``choice [n, 2]`` -> key bytes ``[n, 16]``."""
    C = content.shape[1]
    visible = content.gather(1, choice.clamp_max(C - 1)[..., None].expand(-1, -1, 8))
    literal = (choice - C).clamp_min(0)[..., None].expand(-1, -1, 8)
    return torch.where(choice[..., None] < C, visible, literal).reshape(len(choice), 16)


def act(tower, tables: harp.Tables, batch: dict, opt: Options, losses: Losses | None,
        gen: torch.Generator) -> dict:
    """Run every row's action to completion. ``batch`` holds the per-row inputs (h0, window, recall, present,
    table, r) and, for supervision and scoring only, the labelled program (goal_op, goal_key, y, compute,
    status, depth) when available."""
    nat = tower.relational.native
    cfg = nat.config
    rcfg = tower.relational.config
    emb = tower.core.backbone.embed.weight
    namespace = rcfg.namespace.encode()
    variant = opt.apra or cfg.apra
    rx = getattr(nat, 'r17', None)
    if rx is not None and opt.ablate:
        rx = r17.without(rx, opt.ablate)
    si = None if 'si' in opt.ablate else getattr(nat, 'si', None)
    identity = None if 'identity' in opt.ablate else getattr(nat, 'identity', None)
    sufficiency = None if 'sufficiency' in opt.ablate else getattr(nat, 'sufficiency', None)
    h0 = batch['h0']
    n = len(h0)
    S = cfg.slots
    labelled = batch.get('goal_op') is not None
    if n == 0:
        empty = torch.zeros(0, dtype=torch.long)
        return {'logits': h0.new_zeros(0, 256), 'status': empty, 'reads': empty, 'refines': empty, 'revised': empty}
    window, recall, present, table = batch['window'], batch['recall'], batch['present'], batch['table']
    r = batch['r']
    if opt.no_memory:
        recall, present = recall * 0, present & False
    neutral = ops.neutral(tower, h0)
    z = neutral
    d = torch.zeros_like(h0)
    attr = h0.new_zeros(n, cfg.width)
    status = h0.new_zeros(n, 7)
    has = torch.zeros(n, dtype=torch.bool)
    record = torch.zeros(n, 32, dtype=torch.long)
    evidence = torch.zeros_like(h0)
    reads = torch.zeros(n, dtype=torch.long)
    refines = torch.zeros(n, dtype=torch.long)
    revised = torch.zeros(n, dtype=torch.long)
    slots = torch.zeros(n, S, 8, dtype=torch.long)
    nslot = torch.zeros(n, dtype=torch.long)
    history = torch.full((n, opt.max_reads, 16), -1, dtype=torch.long)
    seen = torch.zeros(n, dtype=torch.bool)
    goal = torch.zeros(n, dtype=torch.long)
    running = torch.ones(n, dtype=torch.bool)
    outcome = torch.full((n,), EXHAUSTED)
    logits = h0.new_zeros(n, 256)
    E = cfg.max_events
    ops_log = torch.full((n, E), -1)
    keys_log = torch.full((n, opt.max_reads, 16), -1, dtype=torch.long)
    key_right = torch.zeros(n, opt.max_reads, dtype=torch.bool)
    source = torch.full((n,), -1)                        # the finish choice: a candidate, or C (computed)
    status_pred = torch.full((n, opt.max_reads), -1)
    status_gold = torch.full((n, opt.max_reads), -1)
    good_so_far = torch.ones(n, dtype=torch.bool)
    programmed = (batch['goal_op'] >= 0).any(-1) if labelled else torch.zeros(n, dtype=torch.bool)
    hot = lambda v, k: F.one_hot(v.clamp(0, k - 1), k).float()                              # noqa: E731
    probe = {'logits': None, 'legal': torch.zeros(n, 6, dtype=torch.bool), 'rows': torch.zeros(n, dtype=torch.bool)}
    z_before, rows_r17 = z, None
    refined = torch.zeros(n, dtype=torch.long)
    ids = batch.get('row_ids')
    ids = torch.arange(n) if ids is None else ids
    sx = None
    pairing = False
    if si is not None:
        sx = si.context(emb, n, batch.get('si_state'), opt.ablate, opt.trace)
        sx.publish_objective(torch.arange(n), r, h0)
        sx.publish_ersa(torch.arange(n), recall, present)
        pairing = si.cfg.pair and 'si_pair' not in opt.ablate and S >= 2
    pairs_made = torch.zeros(n, dtype=torch.long)
    if rx is not None and rx.uses_rows:
        rows_r17 = r17.Rows(nat, rx, emb, n)
        everyone = torch.arange(n)
        rows_r17.put(r17.REQUEST, everyone, r, torch.ones(n, dtype=torch.bool), -1)
        rows_r17.put(r17.RECALL, everyone, rows_r17.encode_recall(recall, present), present.bool(), -1)
    attr_prev, status_prev = attr, status
    if opt.record is not None:
        opt.record.append(('request', r, torch.ones(n, dtype=torch.bool), torch.arange(n)))

    def z_of(rows):
        """The hypothesis a consumer reads: each row's own, or (ablation 'z_shuffled') another row's with the same
        read count and status among the rows consuming at this event."""
        if 'z_shuffled' not in opt.ablate or len(rows) < 2:
            return z[rows]
        group, donor = reads[rows] * 4 + status[rows].argmax(-1), rows.clone()
        for value in group.unique():
            donor[group == value] = rows[group == value].roll(1)
        return z[donor]

    def apra_update(rows, z_prev, stimulus=(None, None)):
        base_h = h0[rows]
        if opt.no_apra:
            return neutral[rows], torch.zeros_like(base_h)
        fused, gates = nat.apra_inputs(attr[rows], z_prev, r[rows], *stimulus)
        if variant == 'recursive':
            h_in = z_prev
        elif variant == 'successor':
            h_in = base_h + gates[:, :1] * (z_prev - base_h)
        else:
            h_in = base_h
        e_in = ops.capped(evidence[rows] + fused, h_in, rcfg.evidence_cap)
        if variant == 'interpretation':
            return interpretation_update(tower, z_prev, record[rows]), torch.zeros_like(base_h)
        z_native, correction = ops.refine(tower, h_in, e_in)
        if variant == 'gated':
            rest = neutral[rows]
            return rest + ops.capped((z_prev - rest) + (z_native - rest), rest, 1.0), correction
        if variant == 'successor':
            return z_prev + gates[:, 1:] * (z_native - z_prev), correction
        return z_native, correction

    def publish_hypothesis(rows):
        if sx is not None:
            sx.publish_apra(rows, z[rows], d[rows], z_before[rows], (reads[rows] + refined[rows]) > 0)

    def apra_stimulus(rows, soft):
        """A fresh control evaluation once new evidence is published, to stimulate the refinement of it."""
        if sx is None:
            return (None, None)
        ctl_new = sx.control(rows, soft)
        if ctl_new['ponder'] is not None and losses is not None:
            losses.add('ponder', PONDER * ctl_new['ponder'], rows=ids[rows])
        return (ctl_new['apra_fused'], ctl_new['apra_gate'])

    def composer_identity(q_rows, c_content):
        if identity is None:
            return None
        held = slots[q_rows] * (0 if opt.no_slots else 1)
        return (identity, features(c_content, window[q_rows], recall[q_rows], present[q_rows], record[q_rows],
                                   has[q_rows], held, nslot[q_rows], history[q_rows], reads[q_rows]))

    def query(q_rows, c_content, c_mask, gold_op_q, gold_key_q, bias):
        """Compose, read, interpret and refine one Observe request per row."""
        nonlocal record, has, attr, status, evidence, z, d, z_before, attr_prev, status_prev, goal, good_so_far, \
            seen, reads
        query_inputs = (emb, r[q_rows], h0[q_rows], attr[q_rows], status[q_rows], hot(nslot[q_rows], S + 1),
                        hot(reads[q_rows], 17), c_content, c_mask)
        extra = {}
        if bias is not None:
            extra['bias'] = bias
        if identity is not None:
            extra['identity'] = composer_identity(q_rows, c_content)
        if rx is None:
            seg = nat.compose(*query_inputs, **extra)
        else:
            z_in, z_valid = z[q_rows], reads[q_rows] > 0
            if rx.composer_z == 'zshuf' or 'composer_z_swapped' in opt.ablate:     # control arm / intervention
                z_in, z_valid = r17.donors(z, reads, q_rows)
            seg = r17.compose(nat, rx, *query_inputs, z=z_in, z_valid=z_valid, present=present[q_rows].float(),
                              rows=rows_r17, at=q_rows, trace=opt.trace, **extra)
        picked = seg.argmax(-1)
        if labelled:
            valid, available = segment_targets(c_content, c_mask, gold_key_q)
            teach = (gold_op_q == QUERY) & available
            if losses is not None and teach.any():
                ce = set_ce(seg[teach].reshape(-1, seg.shape[-1]), valid[teach].reshape(-1, seg.shape[-1]))
                losses.add('operand', ce, torch.arange(2).repeat(int(teach.sum())),
                           rows=ids[q_rows[teach]].repeat_interleave(2))
            if opt.collect is not None and 'composer' in opt.collect and teach.any():
                held = slots[q_rows] * (0 if opt.no_slots else 1)
                opt.collect['composer'].append(tuple(v[teach].detach().clone() for v in (
                    r[q_rows], h0[q_rows], attr[q_rows], status[q_rows], hot(nslot[q_rows], S + 1),
                    hot(reads[q_rows], 17), c_content, c_mask, valid, window[q_rows], recall[q_rows],
                    present[q_rows], record[q_rows], has[q_rows], held, nslot[q_rows], history[q_rows],
                    reads[q_rows])))
            if opt.record is not None and teach.any():
                flat = seg.reshape(-1, seg.shape[-1])
                right = valid.reshape(-1, seg.shape[-1]).gather(1, flat.argmax(-1)[:, None])[:, 0]
                opt.record.append(('operand', flat, right & teach.repeat_interleave(2), q_rows))
            force = teach & ((torch.rand(len(q_rows), generator=gen) < opt.teacher) | ('keys' in opt.oracle))
            first = valid.float().argmax(-1)
            picked = torch.where(force[:, None], first, picked)
        key = segment_content(c_content, picked)
        if labelled and ('keys' in opt.oracle or {'key0', 'key1'} & opt.oracle):
            use = torch.tensor([True, True]) if 'keys' in opt.oracle else \
                torch.tensor(['key0' in opt.oracle, 'key1' in opt.oracle])
            gold_bytes = use.repeat_interleave(8)[None, :] & (gold_op_q == QUERY)[:, None]
            key = torch.where(gold_bytes, gold_key_q, key)
        q = harp.query_keys(tower, namespace, key)
        page, top, margin, found = harp.rank(tables, q, table[q_rows], key if opt.verify_ties else None)
        rec = harp.records(tables, table[q_rows], page, found)
        if opt.no_evidence:
            rec, found = rec * 0, found & False
        if 'evidence_swapped' in opt.ablate and len(q_rows) > 1:     # the native result of another row
            rec, top, margin, found = (v.roll(1, 0) for v in (rec, top, margin, found))
        status_logits, attr_new, e_new = nat.interpret(emb, rec, key, top, margin, found)
        if opt.record is not None:
            opt.record.append(('attr', attr_new, torch.ones(len(q_rows), dtype=torch.bool), q_rows))
        matched = found & (rec[:, 8:24] == key).all(-1)
        truth = torch.where(matched, page_status(rec[:, 24]), MISSING)
        if losses is not None:
            losses.add('status', F.cross_entropy(status_logits, truth, reduction='none'), truth, rows=ids[q_rows])
        if opt.record is not None:
            opt.record.append(('status', status_logits, status_logits.argmax(-1) == truth, q_rows))
        probs = F.softmax(status_logits, -1)
        if 'status' in opt.oracle:
            probs = F.one_hot(truth, 7).float()
        k = reads[q_rows]
        keys_log[q_rows, k] = key
        status_pred[q_rows, k] = status_logits.argmax(-1)
        status_gold[q_rows, k] = truth
        if labelled:
            right = (gold_op_q == QUERY) & (key == gold_key_q).all(-1)
            key_right[q_rows, k] = right & good_so_far[q_rows]
            good_so_far = good_so_far.index_put((q_rows,), good_so_far[q_rows] & right)
            goal = goal.index_put((q_rows,), goal[q_rows] + right.long())
        seen = seen.index_put((q_rows,), (history[q_rows] == key[:, None]).all(-1).any(-1))
        history[q_rows, k] = key
        reads = reads.index_put((q_rows,), k + 1)
        record = record.index_put((q_rows,), rec)
        has = has.index_put((q_rows,), found)
        attr = attr.index_copy(0, q_rows, attr_new)
        status = status.index_copy(0, q_rows, probs)
        evidence = evidence.index_copy(0, q_rows, e_new)
        if sx is not None:
            sx.publish_harp(q_rows, probs, attr_new, e_new, found, reads[q_rows])
        stimulus = apra_stimulus(q_rows, losses is not None)
        z_old = z[q_rows]
        z_new, d_new = apra_update(q_rows, z_old, stimulus)
        for _ in range(opt.refine_repeat - 1):               # deeper bounded refinement of one observation
            z_new, d_new = apra_update(q_rows, z_new, stimulus)
        if rx is not None and rx.anchor != 'none':           # refine the same observation once more
            z_first = z_new
            z_more, d_new = apra_update(q_rows, z_first, stimulus)
            lam = torch.sigmoid(nat.apra['anchor'][0])
            z_new = {'blend': (1 - lam) * z_more + lam * z_first, 'first': z_first, 'current': z_more}[rx.anchor]
        z_before = z_before.index_copy(0, q_rows, z_old)
        z = z.index_copy(0, q_rows, z_new)
        d = d.index_copy(0, q_rows, d_new)
        publish_hypothesis(q_rows)
        if rows_r17 is not None:
            older = reads[q_rows] > 1
            rows_r17.put(r17.PREVIOUS, q_rows, rows_r17.encode_record(attr_prev[q_rows], status_prev[q_rows]),
                         older, reads[q_rows] - 2)
            rows_r17.put(r17.CURRENT, q_rows, rows_r17.encode_record(attr_new, probs),
                         torch.ones(len(q_rows), dtype=torch.bool), reads[q_rows] - 1)
            rows_r17.put(r17.HYPOTHESIS, q_rows, rows_r17.vector('hypothesis', z_new),
                         torch.ones(len(q_rows), dtype=torch.bool), reads[q_rows] - 1)
            rows_r17.put(r17.CORRECTION, q_rows, rows_r17.vector('correction', d_new),
                         torch.ones(len(q_rows), dtype=torch.bool), reads[q_rows] - 1)
        attr_prev = attr_prev.index_copy(0, q_rows, attr_new)
        status_prev = status_prev.index_copy(0, q_rows, probs)

    def store(s_rows):
        nonlocal slots, nslot
        slots = slots.clone()
        slots[s_rows, nslot[s_rows].clamp_max(S - 1)] = record[s_rows, 24:32]
        nslot = nslot.index_put((s_rows,), (nslot[s_rows] + 1).clamp_max(S))
        if rows_r17 is not None:
            rows_r17.put(r17.BINDING, s_rows, rows_r17.encode_binding(slots[s_rows], nslot[s_rows]),
                         torch.ones(len(s_rows), dtype=torch.bool), reads[s_rows] - 1)
        if sx is not None:
            sx.publish_operands(s_rows, slots[s_rows], nslot[s_rows])

    def program_at(p_rows, offset=0):
        at = (goal[p_rows] + offset).clamp_max(GOALS - 1)
        op = batch['goal_op'][p_rows].gather(1, at[:, None])[:, 0]
        return torch.where(goal[p_rows] + offset >= GOALS, -1, op), batch['goal_key'][p_rows, at]

    for event in range(E):
        rows = running.nonzero()[:, 0]
        if not len(rows):
            break
        m = len(rows)
        content, cmask = candidates(window[rows], recall[rows], present[rows], record[rows], has[rows],
                                    slots[rows] * (0 if opt.no_slots else 1))
        legal = torch.stack((reads[rows] < opt.max_reads, has[rows] & (nslot[rows] < S),
                             has[rows] & (refines[rows] < 2), has[rows] & (revised[rows] < 2),
                             torch.ones(m, dtype=torch.bool), torch.ones(m, dtype=torch.bool)), 1)
        if 'revise_removed' in opt.ablate:
            legal[:, REVISE] = False
        shown = revised[rows] * 0 if 'counter_hidden' in opt.ablate else revised[rows]
        ctl = None
        if sx is not None:
            sx.publish_pending(rows, legal, reads[rows], revised[rows], seen[rows], has[rows], refined[rows])
            sx.publish_decode(rows, cmask, nslot[rows])
            ctl = sx.control(rows, losses is not None)
            if ctl['ponder'] is not None and losses is not None:
                losses.add('ponder', PONDER * ctl['ponder'], rows=ids[rows])
        inputs = (emb, window[rows], r[rows], h0[rows], attr[rows], z_of(rows), status[rows], has[rows].float(),
                  hot(reads[rows], 17), hot(nslot[rows], S + 1), seen[rows].float(), hot(shown, 3),
                  present[rows].float())
        if rx is None:
            decide = nat.next_operation(*inputs)
        else:
            decide = r17.decide(nat, rx, *inputs, z_before=z_before[rows], legal=legal, rows=rows_r17, at=rows,
                                trace=opt.trace)
        if sufficiency is not None:
            decide = decide + sufficiency(nat.h['decide'](h0[rows]), attr[rows], nat.decide['z'](z_of(rows)),
                                          nat.decide['z'](z_before[rows]), status[rows], hot(nslot[rows], S + 1),
                                          has[rows].float(), seen[rows].float(), hot(shown, 3),
                                          present[rows].float(), hot(reads[rows], 17))
        if ctl is not None and ctl['decide'] is not None:
            decide = decide + ctl['decide']
        gold_op = torch.full((m,), -1)
        gold_key = torch.zeros(m, 16, dtype=torch.long)
        if labelled:
            at = goal[rows].clamp_max(GOALS - 1)
            gold_op = batch['goal_op'][rows].gather(1, at[:, None])[:, 0]
            gold_key = batch['goal_key'][rows, at]
            is_query = gold_op == QUERY
            if is_query.any():
                _, available = segment_targets(content, cmask, gold_key)
                lost = is_query & (~available | ~legal[:, QUERY])
                gold_op = torch.where(lost, UNRESOLVED, gold_op)
            gold_op = torch.where(gold_op < 0, UNRESOLVED, gold_op)
            if losses is not None:
                ok = legal.gather(1, gold_op[:, None])[:, 0] & programmed[rows]
                if ok.any():
                    ce = set_ce(decide[ok].masked_fill(~legal[ok], -1e9),
                                F.one_hot(gold_op[ok], 6).bool())
                    losses.add('operation', ce, gold_op[ok], rows=ids[rows[ok]])
                if opt.record is not None:
                    opt.record.append(('operation', decide.masked_fill(~legal, -1e9),
                                       ok & (decide.masked_fill(~legal, -1e9).argmax(-1) == gold_op), rows))
        choice = decide.masked_fill(~legal, float('-inf')).argmax(-1)
        if rx is not None and rx.count_view != 'onehot':          # the policy still wants evidence at the cap
            spent = (reads[rows] >= opt.max_reads) & (decide.argmax(-1) == QUERY)
            choice = torch.where(spent, UNRESOLVED, choice)
        if event == opt.probe_event:
            probe['logits'] = h0.new_zeros(n, 6).index_copy(0, rows, decide)
            probe['legal'][rows], probe['rows'][rows] = legal, True
            if opt.force_op >= 0:
                choice = torch.where(legal[:, opt.force_op], opt.force_op, choice)
        if labelled:
            forced = (torch.rand(m, generator=gen) < opt.teacher) | ('ops' in opt.oracle)
            forced &= legal.gather(1, gold_op.clamp_min(0)[:, None])[:, 0] & (gold_op >= 0) & programmed[rows]
            choice = torch.where(forced, gold_op, choice)
            if opt.supplied_count:
                target = batch['depth'][rows]
                choice = torch.where((reads[rows] < target) & legal[:, QUERY], QUERY,
                                     torch.where(batch['status'][rows] == 0, FINISH, UNRESOLVED))
        pair = torch.zeros(m, dtype=torch.bool)
        if pairing:
            open_rows = (choice == QUERY) & (reads[rows] == 0) & (nslot[rows] == 0) & (opt.max_reads >= 2)
            if ctl is not None and ctl['dispatch'] is not None:
                pair = open_rows & (ctl['dispatch'][:, 0] > 0)
            if labelled:
                first_op, _ = program_at(rows)
                next_op, _ = program_at(rows, 1)
                third_op, third_key = program_at(rows, 2)
                _, available = segment_targets(content, cmask, third_key)
                independent = (first_op == QUERY) & (next_op == STORE) & (third_op == QUERY) & available
                judged = open_rows & (first_op == QUERY) & programmed[rows]
                if losses is not None and ctl is not None and ctl['dispatch'] is not None and judged.any():
                    bce = F.binary_cross_entropy_with_logits(ctl['dispatch'][judged, 0], independent[judged].float(),
                                                             reduction='none')
                    losses.add('pair', bce, independent[judged].long(), rows=ids[rows[judged]])
                forced = (torch.rand(m, generator=gen) < opt.teacher) | ('ops' in opt.oracle)
                pair = torch.where(forced & judged, independent, pair)
        if opt.override is not None:
            want = opt.override(event, rows)
            take = (want >= 0) & legal.gather(1, want.clamp_min(0)[:, None])[:, 0]
            choice = torch.where(take, want, choice)
        ops_log[rows, event] = choice
        if opt.trace is not None:
            opt.trace.append({'event': event, 'rows': rows.clone(), 'reads': reads[rows].clone(),
                              'choice': choice.clone(), 'gold': gold_op.clone(), 'legal': legal.clone(),
                              'logits': decide.detach().clone(), 'seen': seen[rows].clone(),
                              'revised': revised[rows].clone(), 'status_probs': status[rows].detach().clone(),
                              'content': content.clone(), 'mask': cmask.clone(), 'gold_key': gold_key.clone()})

        # ------------------------------------------------ query: compose, read, interpret, update
        at = (choice == QUERY).nonzero()[:, 0]
        if len(at):
            bias = None if ctl is None or ctl['composer'] is None else ctl['composer'][at]
            gold_key_at = gold_key[at]
            query(rows[at], content[at], cmask[at], gold_op[at], gold_key_at, bias)
            both = at[pair[at]]
            if len(both):                       # the two independent observations of one dispatch
                b_rows = rows[both]
                store(b_rows)
                if labelled:
                    op_now, _ = program_at(b_rows)
                    goal = goal.index_put((b_rows,), goal[b_rows] + (op_now == STORE).long())
                    op_q, key_q = program_at(b_rows)
                else:
                    op_q, key_q = torch.full((len(b_rows),), -1), torch.zeros(len(b_rows), 16, dtype=torch.long)
                branch = None
                if ctl is not None and ctl['branch'] is not None:
                    branch = ctl['branch'][both] + si.branch
                    if ctl['composer'] is not None:
                        branch = branch + ctl['composer'][both]
                query(b_rows, content[both], cmask[both], op_q, key_q, branch)
                store(b_rows)
                if labelled:
                    op_now, _ = program_at(b_rows)
                    goal = goal.index_put((b_rows,), goal[b_rows] + (op_now == STORE).long())
                pairs_made[b_rows] += 1

        # ------------------------------------------------ store, refine, revise
        at = (choice == STORE).nonzero()[:, 0]
        if len(at):
            s_rows = rows[at]
            store(s_rows)
            if labelled:
                goal = goal.index_put((s_rows,), goal[s_rows] + (gold_op[at] == STORE).long())
        at = (choice == REFINE).nonzero()[:, 0]
        if len(at):
            f_rows = rows[at]
            z_old = z[f_rows]
            stimulus = (None, None)
            if ctl is not None and ctl['apra_fused'] is not None:
                stimulus = (ctl['apra_fused'][at], ctl['apra_gate'][at])
            z_new, d_new = apra_update(f_rows, z_old, stimulus)
            z_before = z_before.index_copy(0, f_rows, z_old)
            z, d = z.index_copy(0, f_rows, z_new), d.index_copy(0, f_rows, d_new)
            refined[f_rows] += 1
            publish_hypothesis(f_rows)
            if rows_r17 is not None:
                for row, name, value in ((r17.HYPOTHESIS, 'hypothesis', z_new), (r17.CORRECTION, 'correction', d_new)):
                    rows_r17.put(row, f_rows, rows_r17.vector(name, value),
                                 torch.ones(len(f_rows), dtype=torch.bool), reads[f_rows] - 1)
            refines = refines.index_put((f_rows,), refines[f_rows] + 1)
            if labelled:
                goal = goal.index_put((f_rows,), goal[f_rows] + (gold_op[at] == REFINE).long())
        at = (choice == REVISE).nonzero()[:, 0]
        if len(at):
            v_rows = rows[at]
            delta = nat.revise(h0[v_rows], z_of(v_rows), d[v_rows], attr[v_rows], r[v_rows], status[v_rows])
            if ctl is not None and ctl['revision'] is not None:
                delta = delta + ctl['revision'][at]
            if 'payload_shuffled' in opt.ablate:          # same timing and counter, another row's correction
                donor = rows[(torch.arange(m) + 1) % m] if m > 1 else rows
                other = nat.revise(h0[donor], z[donor], d[donor], attr[donor], r[donor], status[donor])
                delta = other[at]
            if opt.no_feedback or 'payload_zero' in opt.ablate:
                delta = delta * 0
            revised_h = h0[v_rows] + ops.capped(delta, h0[v_rows], APRA_CAP)
            h0 = h0.index_copy(0, v_rows, revised_h)
            r_new = nat.request(emb, revised_h, window[v_rows], recall[v_rows], present[v_rows])[1]
            r = r.index_copy(0, v_rows, r_new)
            revised = revised.index_put((v_rows,), revised[v_rows] + 1)
            if sx is not None:
                sx.revised(v_rows)
                sx.publish_objective(v_rows, r_new, revised_h)
            if rows_r17 is not None:
                rows_r17.put(r17.REVISION, v_rows, rows_r17.vector('revision', delta),
                             torch.ones(len(v_rows), dtype=torch.bool), reads[v_rows] - 1)
                rows_r17.put(r17.REQUEST, v_rows, r_new, torch.ones(len(v_rows), dtype=torch.bool), reads[v_rows] - 1)
            if labelled:
                goal = goal.index_put((v_rows,), goal[v_rows] + (gold_op[at] == REVISE).long())

        # ------------------------------------------------ finish: copy a visible byte or decode the computed latent
        at = (choice == FINISH).nonzero()[:, 0]
        if len(at):
            d_rows = rows[at]
            c_content, c_mask = content[at], cmask[at]
            point_inputs = (emb, window[d_rows], r[d_rows], h0[d_rows], attr[d_rows], status[d_rows],
                            hot(nslot[d_rows], S + 1), hot(reads[d_rows], 17), z_of(d_rows), c_content, c_mask)
            act_bias = None if ctl is None or ctl['output'] is None else ctl['output'][at]
            if rx is None or not rx.recall_valid:
                point = nat.point(*point_inputs, bias=act_bias)
            else:
                point = r17.point(nat, rx, *point_inputs, present=present[d_rows].float(), bias=act_bias)
            held = slots[d_rows] * (0 if opt.no_slots else 1)
            if 'operands_swapped' in opt.ablate:           # the two remembered operands in the other order
                two = nslot[d_rows] == 2
                held = torch.where(two[:, None, None], torch.cat((held[:, [1, 0]], held[:, 2:]), 1), held)
            computed = nat.relation(emb, r[d_rows], held, nslot[d_rows], window[d_rows], attr[d_rows], z_of(d_rows))
            if ctl is not None and ctl['compute'] is not None:
                computed = computed + ctl['compute'][at]
            C = c_mask.shape[1]
            picked = point.argmax(-1)
            own = None                                     # rows whose answer only the computation can give
            if labelled:
                y = batch['y'][d_rows]
                must_compute = batch['compute'][d_rows]
                match = (c_content[..., 0] == y[:, None]) & c_mask & ~must_compute[:, None]
                valid = torch.cat((match, (must_compute | ~match.any(-1))[:, None]), 1)
                score = (batch['status'][d_rows] == 0) & (gold_op[at] == FINISH)
                if losses is not None and score.any():
                    losses.add('output', set_ce(point[score], valid[score]), (~match.any(-1))[score].long(),
                               rows=ids[d_rows[score]])
                if opt.record is not None and score.any():
                    right = valid.gather(1, point.argmax(-1)[:, None])[:, 0]
                    opt.record.append(('output', point, right & score, d_rows))
                own = score & ~match.any(-1)                # no visible byte holds it: only computation can
                if opt.collect is not None and 'output' in opt.collect and score.any():
                    opt.collect['output'].append(tuple(v[score].detach() for v in (
                        window[d_rows], r[d_rows], h0[d_rows], attr[d_rows], status[d_rows],
                        hot(nslot[d_rows], S + 1), hot(reads[d_rows], 17), z[d_rows], c_content, c_mask, valid,
                        ~match.any(-1))))
                force = score & ((torch.rand(len(at), generator=gen) < opt.teacher) | ('output' in opt.oracle))
                picked = torch.where(force, valid.float().argmax(-1), picked)
            source[d_rows] = picked
            unit = lambda v: v / v.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()     # noqa: E731
            latents = torch.cat((unit(emb[c_content[..., 0]]), unit(computed)[:, None]), 1)
            if own is not None and own.any():
                if opt.collect is not None and 'compute' in opt.collect:
                    used = slots[d_rows] * (0 if opt.no_slots else 1)
                    opt.collect['compute'].append(tuple(v[own].detach() for v in (
                        r[d_rows], used, nslot[d_rows], window[d_rows], attr[d_rows], z[d_rows], y)))
                if losses is not None:                     # the compute head's own signal, whatever the router picks
                    losses.add('compute', F.cross_entropy(tower.act(unit(computed[own])) * ANSWER_SCALE, y[own],
                                                          reduction='none'), rows=ids[d_rows[own]])
            latent = latents.gather(1, picked[:, None, None].expand(-1, 1, latents.shape[-1]))[:, 0]
            if losses is not None:
                soft = torch.einsum('nc,ncd->nd', F.softmax(point, -1), latents)
                latent = latent + (soft - soft.detach())       # forward value exactly the served one
            out = tower.act(latent)
            logits = logits.index_copy(0, d_rows, out)
            if losses is not None and labelled:
                score = (batch['status'][d_rows] == 0) & (batch['goal_op'][d_rows] >= 0).any(-1)
                if score.any():
                    losses.add('answer', F.cross_entropy(out[score] * ANSWER_SCALE, batch['y'][d_rows][score],
                                                         reduction='none'),
                               batch['compute'][d_rows][score].long(), rows=ids[d_rows[score]])
            running = running.index_put((d_rows,), torch.zeros(len(at), dtype=torch.bool))
            outcome = outcome.index_put((d_rows,), torch.full((len(at),), RESOLVED))

        at = (choice == UNRESOLVED).nonzero()[:, 0]
        if len(at):
            u_rows = rows[at]
            running = running.index_put((u_rows,), torch.zeros(len(at), dtype=torch.bool))
            outcome = outcome.index_put((u_rows,), torch.full((len(at),), UNRESOLVED_OUT))

    report = {'logits': logits, 'status': outcome, 'reads': reads, 'ops': ops_log, 'keys': keys_log,
              'key_right': key_right, 'status_pred': status_pred, 'status_gold': status_gold, 'revised': revised,
              'probe': probe, 'source': source, 'slots': slots, 'h0': h0, 'z': z, 'refines': refined,
              'pairs': pairs_made}
    if sx is not None:
        report['si_transforms'] = sx.transforms
        if si.cfg.persist:
            answered = outcome == RESOLVED
            answer = logits.argmax(-1)
            if labelled and opt.teacher > 0:
                gold = torch.rand(n, generator=gen) < opt.teacher
                answer = torch.where(gold, batch['y'], answer)
                answered = answered | (gold & (batch['status'] == 0))
            report['si_state'] = sx.persisted(answer, answered)
    return report


def interpretation_update(tower, z: torch.Tensor, record: torch.Tensor) -> torch.Tensor:
    """Variant D: the conserved Interpretation hop over the one selected record block (opt-in)."""
    module = tower.relational.native.interpretation
    out = []
    for i in range(len(z)):
        tokens = F.pad(record[i], (2, 0))[None]
        valid = F.pad(torch.ones(1, 32, dtype=torch.bool), (2, 0))
        from elpis_tower.interfaces.candidates import Candidates
        block = Candidates(torch.zeros(1, dtype=torch.long), tokens, valid)
        zi = z[i][None, None]
        out.append(module._hop(zi, module.head.coarse_query(zi), tower.core.backbone.embed, block, 32, False)[0][0, 0])
    return torch.stack(out)


# ------------------------------------------------------------------ an episode
def prepare_episode(tower, ep, opt: Options = Options(), losses: Losses | None = None) -> tuple:
    """Perceive every byte and gather the action batch of the scored positions that need control (the labelled
    ones while teaching, the engaged ones when serving). Unengaged positions belong to the direct path."""
    gen = torch.Generator().manual_seed(opt.seed)
    B, T = ep.x.shape
    N = B * T
    with torch.no_grad():
        h = ops.orient(tower, ep.x, ep.signal)[0]
    tables = harp.tables_of(tower, ep.pages, ep.pages2, ep.switch, T)
    seen = perceive(tower, ep, h, tables, opt, losses, gen)
    engaged = seen['engage_logit'] > 0
    if 'engage' in opt.oracle:
        engaged = ep.engage
    chosen = ep.mask & (ep.engage if losses is not None else engaged)
    rows = chosen.reshape(N).nonzero()[:, 0]
    flat = lambda t: t.reshape(N, *t.shape[2:])[rows]                                        # noqa: E731
    batch = {'h0': flat(h), 'window': flat(seen['window']), 'recall': flat(seen['recall']),
             'present': flat(seen['present']), 'table': flat(tables.index), 'r': flat(seen['r']),
             'goal_op': flat(ep.goal_op), 'goal_key': flat(ep.goal_key), 'y': flat(ep.y),
             'compute': flat(ep.compute), 'status': flat(ep.status).long(), 'depth': flat(ep.depth).clamp_max(16)}
    info = {'rows': rows, 'engaged': engaged, 'engage_logit': seen['engage_logit'], 'recall': seen['recall'],
            'present': seen['present'], 'writes': seen['writes'], 'erases': seen['erases'],
            'memory_reads': seen['reads_mem']}
    return tables, batch, info, gen


def persists(tower, opt: Options) -> bool:
    si = getattr(tower.relational.native, 'si', None)
    return si is not None and si.cfg.persist and 'si' not in opt.ablate


def run_episode(tower, ep, opt: Options = Options(), losses: Losses | None = None) -> dict:
    tables, batch, info, gen = prepare_episode(tower, ep, opt, losses)
    if opt.carry and persists(tower, opt) and len(batch['h0']):
        return {**info, 'action': act_sequential(tower, tables, batch, info['rows'], ep.x.shape, opt, losses, gen)}
    return {**info, 'action': act(tower, tables, batch, opt, losses, gen)}


def act_sequential(tower, tables, batch: dict, rows: torch.Tensor, shape: tuple, opt: Options,
                   losses: Losses | None, gen: torch.Generator) -> dict:
    """SI state persists across the engaged positions of one session, so a session's actions run in position
    order; sessions batch together (their k-th engaged positions form step k). Gradient flows through the carried
    state within the episode only."""
    B, T = shape
    n = len(rows)
    session = rows // T
    ordinal = torch.zeros(n, dtype=torch.long)
    for b in range(B):
        mine = (session == b).nonzero()[:, 0]
        ordinal[mine] = torch.arange(len(mine))                      # rows are in position order
    si = tower.relational.native.si
    H, w = si.cfg.history, si.cfg.width
    emb = tower.core.backbone.embed.weight
    state = {'s': si.state0.expand(B, w).to(emb.dtype), 'hist': emb.new_zeros(B, H, w),
             'hvalid': torch.zeros(B, H, dtype=torch.bool), 'answer': torch.zeros(B, dtype=torch.long),
             'answered': torch.zeros(B, dtype=torch.bool)}
    merged: dict = {}
    for k in range(int(ordinal.max()) + 1):
        sel = (ordinal == k).nonzero()[:, 0]
        who = session[sel]
        sub = {key: v[sel] for key, v in batch.items()}
        sub['row_ids'] = sel
        sub['si_state'] = {key: v[who] for key, v in state.items()}
        out = act(tower, tables, sub, opt, losses, gen)
        new = out.pop('si_state')
        state = {key: state[key].index_copy(0, who, new[key].to(state[key].dtype)) for key in state}
        for key, value in out.items():
            if key == 'probe' or not torch.is_tensor(value):
                continue
            if key not in merged:
                merged[key] = value.new_zeros((n, *value.shape[1:]))
            merged[key] = merged[key].index_copy(0, sel, value)
    merged['probe'] = {'logits': None, 'legal': torch.zeros(n, 6, dtype=torch.bool),
                       'rows': torch.zeros(n, dtype=torch.bool)}
    merged['si_state'] = state
    return merged
