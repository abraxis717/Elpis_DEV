"""R15 training: the canonical transitions, vectorized over an episode batch, with every frozen operator
differentiable and every frozen parameter untouched.

Teacher forcing uses the gold page (probability ``teacher``, annealed) and the gold start source; losses are
normalized by their own opportunities and each step trains one family, round robin. ``labels`` sets how the
stop/continue decision is taught: 'oracle' (the path length), 'costtogo' (backward recursion over the stop
losses of the shared prefix) or 'answer' (the exact expectation over stop depths, no operation labels at all).
"""
from __future__ import annotations

import copy
import dataclasses
import math

import torch
from torch.nn import functional as F

from ..relational import faculties as ops
from ..relational import memory_forward as mf
from ..relational.memory import orient as partition_orient
from ..relational.training import frozen_digest, ownership
from . import core, data
from .adapters import INTEGRATE, NEXT, SOURCES

FINISH, CONTINUE, REVISE, UNRESOLVED = (NEXT.index(n) for n in ('finish', 'next', 'revise', 'unresolved'))
S_DIRECT, S_LOCAL, S_RECALL, S_RECALLED = (SOURCES.index(n) for n in
                                           ('direct', 'local_query', 'recall', 'recalled_query'))
I_ALL, I_RECALL, I_LOCAL = (INTEGRATE.index(n) for n in ('integrated', 'recall_message', 'local_message'))
# round robin: one family per step; depth options follow the arm's depth schedule
MIX = ('lookup', 'local', 'chain', 'assoc', 'register', 'chase', 'lookup', 'register_lookup', 'overwrite', 'walk',
       'relation', 'delayed', 'held', 'temporal', 'chase', 'geometric', 'erase', 'join', 'retain', 'unresolved',
       'local', 'pair', 'chain', 'redirect')
MEMORY_FAMILIES = ('assoc', 'overwrite', 'erase', 'retain')
# single decisions first: operand choice, one-read evidence, next address, stop-or-continue, memory timing
STAGE_MIX = ('lookup', 'local', 'chase', 'register', 'lookup', 'overwrite', 'chain', 'assoc', 'local', 'erase',
             'lookup', 'retain')


@dataclasses.dataclass(frozen=True)
class Spec:
    seed: int
    steps: int = 4000
    lr: float = 3e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    rows: int = 8
    labels: str = 'oracle'               # oracle | costtogo | answer
    supervision_end: float = 1.0         # operation supervision annealed to zero from 0.75 * this to this
    teacher_end: float = 0.6             # gold pages replaced by the model's reads by this fraction
    max_depth: int = 16                  # chase depths and walk counts trained
    warmup: float = 0.35                 # fraction trained at depth <= 2, then <= 4 until 2 * warmup
    price: float = 0.0                   # per expected resident read
    price_start: float = 0.0             # scheduled price: applied after this fraction of steps
    mix: tuple = MIX
    balance: bool = False                # answer, source and next: a mean per decision category, then averaged
    clip: str = 'global'                 # 'global' (memory / rest) | 'tensor' (each trainable tensor alone)
    stage_end: float = 0.0               # fraction of steps trained on stage_mix before the full mix
    stage_mix: tuple = STAGE_MIX

    def __post_init__(self):
        object.__setattr__(self, 'mix', tuple(self.mix))
        object.__setattr__(self, 'stage_mix', tuple(self.stage_mix))
        if self.clip not in ('global', 'tensor') or not 0 <= self.stage_end < 1:
            raise ValueError('invalid training specification')
        if self.labels not in ('oracle', 'costtogo', 'answer') or not 1 <= self.max_depth <= 16 \
                or not 0 < self.supervision_end <= 1 or not 0 <= self.teacher_end <= 1 or self.steps < 1:
            raise ValueError('invalid training specification')

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def depth_at(spec: Spec, step: int) -> int:
    f = step / spec.steps
    return min(spec.max_depth, 2 if f < spec.warmup else 4 if f < 2 * spec.warmup else 16)


def training_episode(spec: Spec, step: int) -> data.Episode:
    mix = spec.stage_mix if step < spec.stage_end * spec.steps else spec.mix
    family = mix[step % len(mix)]
    deep = depth_at(spec, step)
    options: dict = {}
    if family == 'chase':
        options = {'depths': tuple(range(1, deep + 1))}
    elif family == 'walk':
        options = {'counts': tuple(range(1, deep + 1))}
    elif family in MEMORY_FAMILIES and family != 'retain':
        options = {'load': 1 + step % 4}
    return data.make(family, data.episode_seed(spec.seed, 'train', step), spec.rows, **options)


def field_codes(codes: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """The ordered value field of pages: the byte code of byte 24, plus the rotated code of byte 25 when it
    differs (two-byte values); single values read exactly as R12-R14."""
    first, second = pages[..., 24].long(), pages[..., 25].long()
    extra = torch.roll(codes[second], 64, -1) * (second != first)[..., None]
    return codes[first] + extra


@dataclasses.dataclass
class Tables:
    keys: torch.Tensor                   # [tables, P, 32]
    mask: torch.Tensor                   # [tables, P] bool
    fields: torch.Tensor                 # [tables, P, 128]
    value_bytes: torch.Tensor            # [tables, P]
    index: torch.Tensor                  # [B, T] table of each position
    pages: torch.Tensor                  # [tables, P, 32] bytes

    def scores(self, tower, u: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        q = tower.harp.project_query(u)
        s = torch.einsum('nd,npd->np', q, self.keys[table])
        return s.masked_fill(~self.mask[table], float('-inf'))


def tables_of(tower, ep: data.Episode) -> Tables:
    B, T = ep.x.shape
    pages = ep.pages
    index = torch.arange(B)[:, None].expand(B, T).clone()
    if ep.switch is not None and bool((ep.switch >= 0).any()):
        pages = torch.cat((ep.pages, ep.pages2))
        later = (torch.arange(T)[None, :] >= ep.switch[:, None]) & (ep.switch[:, None] >= 0)
        index = index + B * later.long()
    with torch.no_grad():
        codes = ops.byte_codes(tower)
        keys = ops.page_keys(tower, pages)
        mask = ops.cue_mask(pages, tower.relational.config.namespace.encode())
        fields = field_codes(codes, pages)
    return Tables(keys, mask, fields, pages[..., tower.relational.config.cursor].long(), index, pages)


def score_stats(s: torch.Tensor) -> tuple:
    """``(top, margin, has)`` of candidate scores ``[N, P]`` (rows without candidates: zeros)."""
    top2 = s.topk(2, -1).values
    has = torch.isfinite(top2[..., 0])
    top = torch.where(has, top2[..., 0], torch.zeros_like(top2[..., 0]))
    second = torch.where(torch.isfinite(top2[..., 1]), top2[..., 1], torch.zeros_like(top))
    return top, top - second, has


def read_code(tower, tables: Tables, s: torch.Tensor, table: torch.Tensor, pick: torch.Tensor) -> torch.Tensor:
    """The field of the picked page, with the straight-through gradient of the softmax over candidates."""
    fields = tables.fields[table]                                                  # [N, P, 128]
    hard = fields.gather(1, pick.clamp_min(0)[:, None, None].expand(-1, 1, fields.shape[-1]))[:, 0]
    safe = s.masked_fill(~torch.isfinite(s), float('-inf'))
    safe = torch.where(torch.isfinite(s).any(-1, keepdim=True), safe, torch.zeros_like(safe))
    soft = torch.einsum('np,npd->nd', torch.softmax(safe * tower.relational.config.temperature, -1), fields)
    return hard + (soft - soft.detach())


def set_ce(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """``-log sum_{allowed} p`` per row; ``allowed [N, C]`` bool."""
    logp = F.log_softmax(logits, -1)
    return -torch.logsumexp(logp.masked_fill(~allowed, float('-inf')), -1)


def category_mean(values: torch.Tensor, groups: list) -> torch.Tensor:
    """The mean of the per-category means over the categories present in this batch."""
    return torch.stack([values[g].mean() for g in groups if g.any()]).mean()


class Trainer:
    def __init__(self, tower, spec: Spec):
        if getattr(tower.relational, 'control', None) is None:
            raise ValueError('attach the control adapters first')
        self.tower, self.spec = tower, spec
        tower.set_mode(False)
        self.groups = ownership(tower)
        trainable = set(self.groups['trainable'])
        for name, p in tower.named_parameters():
            p.requires_grad_(name in trainable)
        self.named = [(n, p) for n, p in tower.named_parameters() if n in trainable]
        self.parameters = [p for _, p in self.named]
        self.memory_parameters = [p for n, p in self.named if '.memory.' in n]
        self.other_parameters = [p for n, p in self.named if '.memory.' not in n]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=spec.lr, weight_decay=spec.weight_decay)
        self.frozen_names = self.groups['frozen']
        self.digest_before = frozen_digest(tower, self.frozen_names)
        self.step_count = 0

    # ------------------------------------------------------------- schedules
    def weight(self, step: int) -> float:
        end = self.spec.supervision_end * self.spec.steps
        if self.spec.supervision_end >= 1:
            return 1.0
        start = 0.75 * end
        return 1.0 if step < start else max(0.0, (end - step) / max(1.0, end - start))

    def teacher(self, step: int) -> float:
        end = self.spec.teacher_end * self.spec.steps
        return max(0.0, 1.0 - step / end) if end > 0 else 0.0

    def price(self, step: int) -> float:
        return self.spec.price if step >= self.spec.price_start * self.spec.steps else 0.0

    # ------------------------------------------------------------- forward
    def forward(self, ep: data.Episode, step: int) -> tuple:
        tower, spec = self.tower, self.spec
        sub = tower.relational
        cfg, config, ctl = sub.config, sub.config.memory, sub.control
        gen = torch.Generator().manual_seed(spec.seed * 1_000_003 + step)
        B, T = ep.x.shape
        N = B * T
        x = ep.x
        tables = tables_of(tower, ep)
        table = tables.index.reshape(N)
        h, geometry, _ = partition_orient(tower, x, ep.signal)
        flat_h = h.reshape(N, -1)
        embed = tower.core.backbone.embed.weight
        emb = tower.core.backbone.embed(x)
        previous = mf.shift(emb, 1)
        depth = ep.depth.reshape(N)
        status = ep.status.reshape(N)
        source = ep.source.reshape(N)
        mask = ep.mask.reshape(N)
        y = ep.y.reshape(N)
        path = ep.path.reshape(N, -1)
        answer_only = spec.labels == 'answer'
        supervise = 0.0 if answer_only else self.weight(step)
        p_teacher = 0.0 if answer_only else self.teacher(step)
        losses: dict = {}

        # ---------------------------------------- the ingestion read address (retrieved memory values)
        a_local = core.local_address(tower, flat_h)
        s_local = tables.scores(tower, core.query(tower, a_local), table)
        gold0 = path[:, 0]
        forced = (torch.rand(N, generator=gen) < p_teacher) & (gold0 >= 0)
        pick0 = torch.where(forced, gold0, s_local.argmax(-1))
        has0 = torch.isfinite(s_local).any(-1)
        values_table = embed[tables.value_bytes[table]]                                 # [N, P, 128]
        hard = values_table.gather(1, pick0.clamp_min(0)[:, None, None].expand(-1, 1, values_table.shape[-1]))[:, 0]
        safe = torch.where(has0[:, None], s_local.masked_fill(~torch.isfinite(s_local), float('-inf')),
                           torch.zeros_like(s_local))
        soft = torch.einsum('np,npd->nd', torch.softmax(safe * cfg.temperature, -1), values_table)
        retrieved = ((hard + (soft - soft.detach())) * has0[:, None]).reshape(B, T, -1)

        # ---------------------------------------- explicit memory (the R14 operator and controller)
        orient_faculty = sub.faculties['orient']
        out = sub.memory(orient_faculty, h, emb, previous)
        props = mf.proposals(config, sub.memory, out, 'st', gen, 0.0, 1.0, (B, T), ep.ops, None)
        keys = mf.key_table(config, sub.memory, x, emb, h)
        values, present = mf.value_table(tower, config, x, emb, (retrieved, has0.to(emb.dtype).reshape(B, T)))
        chosen = mf.selected(props, keys, values, present)
        reads, _ = mf.recurrence(chosen, exact=False)
        estimate = reads.flatten(-2) / config.value_gain
        message, copy_gate, direction = mf.readout(sub.memory, estimate, props.read, props.copy)

        # ---------------------------------------- the publication register (R13)
        published = sub.emit_many(('orient.publish', 'orient.publish.gate'), h=h)
        code_local = (read_code(tower, tables, s_local, table, pick0) * has0[:, None]).reshape(B, T, -1)
        evidence_pub = sub.emit_many(('observe.publish', 'observe.publish.gate'), code=code_local, h=h)
        go, ge = published['orient.publish.gate'][..., 0], evidence_pub['observe.publish.gate'][..., 0]
        reading = (ep.depth > 0).to(h.dtype)
        teach_w = (torch.rand(B, T, generator=gen) < p_teacher)
        g_o = torch.where(teach_w, ep.write_o.to(h.dtype), (go > 0).to(h.dtype) + torch.sigmoid(go)
                          - torch.sigmoid(go).detach())
        g_e = reading * torch.where(teach_w, ep.write_e.to(h.dtype), (ge > 0).to(h.dtype) + torch.sigmoid(ge)
                                    - torch.sigmoid(ge).detach())
        register = h.new_zeros(B, cfg.register_width)
        recalled = []
        for t in range(T):
            recalled.append(register)
            register = register + g_o[:, t, None] * (published['orient.publish'][:, t] - register)
            register = register + g_e[:, t, None] * (evidence_pub['observe.publish'][:, t] - register)
        recalled = torch.stack(recalled, 1)

        # ---------------------------------------- messages
        signal = torch.zeros(B, dtype=h.dtype)
        present_t = torch.zeros(B, dtype=h.dtype)
        if ep.published and ep.signal is not None:
            signal, present_t = ep.signal.to(h.dtype), torch.ones_like(signal)
        publication = torch.stack((signal, present_t), -1)[:, None, :].expand(B, T, 2)
        messages = {'guide': sub.emit('orient.guide', h=h).reshape(N, -1),
                    'geometry': sub.emit('geometry.condition', a=geometry[:, None].expand(B, T, -1)).reshape(N, -1),
                    'temporal': sub.emit('temporal.condition', s=publication).reshape(N, -1),
                    'recall': (sub.emit('state.recall', r=recalled) + message).reshape(N, -1)}
        messages['correct'] = messages['guide'].new_zeros(N, cfg.width)
        mem_msg = message.reshape(N, -1)
        mem_gate = copy_gate.reshape(N, 1)
        mem_dir = direction.reshape(N, -1)

        # ---------------------------------------- orient decisions
        read_flag = props.read.reshape(N).detach()
        obs0 = core.facts(N, flat_h, read_present=read_flag, found=(estimate.reshape(N, -1).abs().sum(-1) > 0))
        oriented = core.orient_decide(tower, flat_h, mem_msg, obs0)
        oriented['mem_msg'] = mem_msg
        allowed = torch.stack([(source & bit) > 0 for bit in (1, 2, 4, 8, 16)], -1)
        query_row = (depth > 0) & ((source & (data.LOCAL | data.RECALLED)) > 0)
        start_local = (source & data.LOCAL) > 0
        if supervise:
            ce_source = set_ce(oriented['source'], allowed)
            losses['source'] = supervise * (category_mean(ce_source, [query_row, ~query_row]) if spec.balance
                                            else ce_source.mean())
            # memory operations: balanced positives and negatives; optional early caches are not supervised
            ops_ = ep.ops
            early = (x[:, :1] >= data.NODES[0]) & (x[:, :1] <= data.NODES[-1]) & ~ops_['write'].any(1)[:, None]
            care = torch.ones(B, T, dtype=torch.bool)
            care[:, :2] &= ~early.expand(B, min(2, T))
            mem_losses = []
            for name, key in (('write_gate', 'write'), ('erase_gate', 'erase'), ('read_gate', 'read')):
                logit, target = out[name][..., 0], ops_[key]
                pos, neg = care & target, care & ~target
                bce = F.binary_cross_entropy_with_logits(logit, target.to(logit.dtype), reduction='none')
                mem_losses.append((bce[pos].mean() if pos.any() else 0.0) + (bce[neg].mean() if neg.any() else 0.0))
            for name, key, gate_name in (('write_key', 'key', 'write'), ('write_value', 'value', 'write'),
                                         ('read_key', 'read_key', 'read')):
                where = ops_[gate_name] & care
                if where.any():
                    mem_losses.append(F.cross_entropy(out[name][where], ops_[key][where]))
            copy_target = (ops_['read'] & ((ep.source & data.RECALL) > 0)).to(h.dtype)
            where = ops_['read']
            if where.any():
                mem_losses.append(F.binary_cross_entropy_with_logits(out['copy'][..., 0][where], copy_target[where]))
            losses['memory'] = supervise * sum(mem_losses)
            # publication gates (R13 oracle publications)
            losses['publish'] = supervise * (
                F.binary_cross_entropy_with_logits(go, ep.write_o.to(go.dtype))
                + (F.binary_cross_entropy_with_logits(ge, ep.write_e.to(ge.dtype), reduction='none')
                   * reading).sum() / reading.sum().clamp_min(1))
            # the address of the local operand wherever a read of it is demanded (queries, retrieved writes)
            want = (gold0 >= 0) & start_local
            if want.any():
                losses['address0'] = supervise * F.cross_entropy(s_local[want] * cfg.temperature, gold0[want])

        # ---------------------------------------- actions without a resident query
        neutral = ops.neutral(tower, flat_h)
        direct = mask & (depth == 0) & (status == 0)
        choice = torch.where((source & data.RECALL) > 0, I_RECALL, I_LOCAL)
        answer_terms = []
        if answer_only and (mask & (status == 0)).any():      # an all-unresolved batch has no answer to score
            answer_terms = [self._answer_only(ep, tables, table, flat_h, a_local, oriented, messages, mem_gate,
                                              mem_dir, neutral, gen, step, losses)]
        elif not answer_only and direct.any():
            idx = direct.nonzero()[:, 0]
            acted = core.act(tower, neutral[idx], {k: v[idx] for k, v in messages.items()}, mem_gate[idx],
                             mem_dir[idx], core.facts(len(idx), flat_h), choice[idx])
            answer_terms.append(F.cross_entropy(acted['logits'], y[idx], reduction='none'))
            if supervise:
                integ_allowed = F.one_hot(choice[idx], len(INTEGRATE)).bool()
                losses['integrate_direct'] = supervise * set_ce(acted['integrate'], integ_allowed).mean()

        # ---------------------------------------- the transition loop on query rows
        rows = query_row.nonzero()[:, 0] if not answer_only else query_row.new_zeros(0, dtype=torch.long)
        expected_reads = [F.softmax(oriented['source'][~query_row], -1)[:, [S_LOCAL, S_RECALLED]].sum(-1)]
        metrics: dict = {'query_rows': int(len(rows))}
        if len(rows):
            answer_terms += self._loop(ep, rows, tables, table, flat_h, a_local, oriented, messages, mem_gate,
                                       mem_dir, start_local, allowed, supervise, p_teacher, gen, step, losses,
                                       expected_reads, metrics)
        if answer_terms and not spec.balance:
            losses['answer'] = torch.cat(answer_terms).mean()
        elif answer_terms:                   # local, memory-recall and retrieval answers weigh the same
            recall = choice == I_RECALL
            if answer_only:
                at = (mask & (status == 0)).nonzero()[:, 0]
                far = depth[at] > 0
                losses['answer'] = category_mean(answer_terms[0], [far, ~far & ~recall[at], ~far & recall[at]])
            else:
                parts, rest = [], answer_terms
                if direct.any():
                    near, rest = recall[direct], answer_terms[1:]
                    parts += [answer_terms[0][g].mean() for g in (~near, near) if g.any()]
                if rest:
                    parts.append(torch.cat(rest).mean())
                losses['answer'] = torch.stack(parts).mean()
        price = self.price(step)
        if price:
            losses['price'] = price * torch.cat([v.reshape(-1) for v in expected_reads]).mean()
        total = sum((v for v in losses.values() if torch.is_tensor(v)), flat_h.new_zeros(()))
        metrics.update({k: float(v.detach()) for k, v in losses.items() if torch.is_tensor(v)})
        metrics['family'] = ep.family
        return total, metrics

    def _answer_only(self, ep, tables, table, flat_h, a_local, oriented, messages, mem_gate, mem_dir, neutral, gen,
                     step, losses) -> torch.Tensor:
        """No operation labels: the expected answer loss of acting directly against querying (with the exact
        expectation over the learned stop depth up to the curriculum's horizon), at every scored position."""
        tower = self.tower
        N = flat_h.shape[0]
        rows = (ep.mask.reshape(N) & (ep.status.reshape(N) == 0)).nonzero()[:, 0]
        p = F.softmax(oriented['source'], -1)
        start_local = p[:, S_LOCAL] >= p[:, S_RECALLED]
        acted = core.act(tower, neutral[rows], {k: v[rows] for k, v in messages.items()}, mem_gate[rows],
                         mem_dir[rows], core.facts(len(rows), flat_h), torch.full((len(rows),), I_ALL))
        direct = F.cross_entropy(acted['logits'], ep.y.reshape(N)[rows], reduction='none')
        queried = self._loop(ep, rows, tables, table, flat_h, a_local, oriented, messages, mem_gate, mem_dir,
                             start_local, None, 0.0, 0.0, gen, step, losses, [], {},
                             horizon=depth_at(self.spec, step))[0]
        p_query = p[rows][:, [S_LOCAL, S_RECALLED]].sum(-1)
        price = self.price(step)
        if price:
            losses['price'] = price * p_query.mean()
        return (1 - p_query) * direct + p_query * queried

    def _loop(self, ep, rows, tables, table, flat_h, a_local, oriented, messages, mem_gate, mem_dir, start_local,
              allowed, supervise, p_teacher, gen, step, losses, expected_reads, metrics, *, horizon=None) -> list:
        tower, spec = self.tower, self.spec
        cfg = tower.relational.config
        base = tower.relational.control.config.base
        N = flat_h.shape[0]
        embed = tower.core.backbone.embed.weight
        path = ep.path.reshape(N, -1)[rows]
        depth = ep.depth.reshape(N)[rows].clamp(max=16)
        status = ep.status.reshape(N)[rows]
        y = ep.y.reshape(N)[rows]
        mask = ep.mask.reshape(N)[rows]
        if horizon is not None:                                   # no labels: a fixed horizon for every row
            depth, status = torch.full_like(depth, horizon), torch.zeros_like(status)
            mask = torch.ones_like(mask)
        h0 = flat_h[rows]
        tab = table[rows]
        revision = ep.revision.reshape(N)[rows]
        if horizon is not None:
            revision = torch.zeros_like(revision)
        msgs = {k: v[rows] for k, v in messages.items()}
        mem = oriented['mem_msg'][rows]
        gate_r, dir_r = mem_gate[rows], mem_dir[rows]
        a = torch.where(start_local[rows, None], a_local[rows], oriented['a_mem'][rows])
        neutral = ops.neutral(tower, h0)
        z_prev = core.initial_state(tower, base, h0, neutral)
        alive = torch.ones(len(rows), dtype=torch.bool)
        n = len(rows)
        steps_taken = int(depth.max())
        addr_terms, next_terms, answers, integ_terms = [], [], [], []
        next_labels = []
        stop_losses = torch.full((n, 17), float('nan'))
        next_logits: list = []
        first_hit = torch.zeros(n, dtype=torch.bool)
        for k in range(1, steps_taken + 1):
            active = (depth >= k).nonzero()[:, 0]
            if not len(active):
                break
            s = tables.scores(tower, core.query(tower, a[active]), tab[active])
            gold = path[active, k - 1]
            top, margin, has = score_stats(s)
            if supervise and (k > 1 or not bool(start_local[rows[active]].all())):
                want = (gold >= 0) & alive[active] & (k > 1 or ~start_local[rows[active]])
                if want.any():
                    addr_terms.append(F.cross_entropy(s[want] * cfg.temperature, gold[want], reduction='none'))
            forced = (torch.rand(len(active), generator=gen) < p_teacher) & (gold >= 0)
            pick = torch.where(forced, gold, s.argmax(-1))
            right = (gold < 0) | (pick == gold)
            if k == 1:
                first_hit[active] = right
            code = read_code(tower, tables, s, tab[active], pick) * has[:, None]
            e = core.evidence(tower, code, h0[active])
            z, d = core.refine(tower, base, h0[active], z_prev[active], e)
            delta = ((z - z_prev[active]).pow(2).mean(-1) / h0[active].pow(2).mean(-1).clamp_min(1e-12)).sqrt()
            obs = core.facts(len(active), h0, read_present=1.0, found=has, tie=(margin < 1e-6), top_score=top,
                             margin=margin, delta_rms=delta.detach(), reads_done=float(k))
            value = embed[tables.value_bytes[tab[active]].gather(1, pick.clamp_min(0)[:, None])[:, 0]]
            dec = core.decide(tower, h0[active], z, d, a[active], obs, value)
            last = depth[active] == k
            revising = (revision[active] == k) & ~last
            label = torch.where(last, torch.where(status[active] == 0, FINISH, UNRESOLVED),
                                torch.where(revising, REVISE, CONTINUE))
            expected_reads.append(F.softmax(dec['next'], -1)[:, [CONTINUE, REVISE]].sum(-1))
            if spec.labels == 'oracle':
                valid = alive[active]
                if supervise and valid.any():
                    next_terms.append(F.cross_entropy(dec['next'][valid], label[valid], reduction='none'))
                    next_labels.append(label[valid])
            next_logits.append((active, dec['next'], label))
            need_stop = spec.labels != 'oracle'
            finish = (last & (status[active] == 0)) if not need_stop else torch.ones_like(last)
            if finish.any():
                sel = active[finish]
                local = {key: v[sel] for key, v in msgs.items()}
                local['correct'] = dec['correct'][finish]
                acted = core.act(tower, z[finish], local, gate_r[sel], dir_r[sel], obs[finish],
                                 torch.full((len(sel),), I_ALL))
                ce = F.cross_entropy(acted['logits'], y[sel], reduction='none')
                stop_losses[sel, k] = ce.detach()
                use = (depth[sel] == k) & (status[sel] == 0) & mask[sel] & alive[sel]
                if spec.labels == 'oracle' and use.any():
                    answers.append(ce[use])
                elif spec.labels != 'oracle':
                    self._keep(metrics, sel, k, ce)
                if supervise and use.any():
                    integ_terms.append(set_ce(acted['integrate'][use],
                                              F.one_hot(torch.full((int(use.sum()),), I_ALL), 4).bool()))
            a = a.index_copy(0, active, dec['a_next'])
            z_prev = z_prev.index_copy(0, active, z)
            if revising.any():                        # a taught orientation revision, then a fresh local query
                sel = active[revising]
                h1 = core.revise(tower, h0[sel], a[sel])
                again = core.orient_decide(tower, h1, mem[sel], core.facts(len(sel), h1, revised=1.0,
                                                                           reads_done=float(k)))
                if supervise:
                    want = torch.zeros(len(sel), 5, dtype=torch.bool)
                    want[:, S_LOCAL] = True
                    losses['reorient'] = losses.get('reorient', 0.0) + supervise * set_ce(again['source'], want).mean()
                h0 = h0.index_copy(0, sel, h1)
                a = a.index_copy(0, sel, again['a_local'])
                z_prev = z_prev.index_copy(0, sel, core.initial_state(tower, base, h1, ops.neutral(tower, h1)))
            alive = alive & torch.ones(n, dtype=torch.bool).index_copy(0, active, right)
        metrics['first_read_hit'] = float(first_hit.float().mean())
        metrics['chain_hit'] = float(alive.float().mean())
        if supervise and addr_terms:
            losses['address'] = supervise * torch.cat(addr_terms).mean()
        if supervise and next_terms:
            ce_next = torch.cat(next_terms)
            losses['next'] = supervise * (category_mean(ce_next, [torch.cat(next_labels) == c for c in range(5)])
                                          if spec.balance else ce_next.mean())
        if supervise and integ_terms:
            losses['integrate'] = supervise * torch.cat(integ_terms).mean()
        if spec.labels == 'costtogo':
            answers += self._cost_to_go(losses, next_logits, stop_losses, depth, status, mask, alive, step, metrics)
        elif spec.labels == 'answer':
            answers += self._expected_stop(next_logits, depth, status, mask, metrics)
        metrics.pop('_ce', None)
        return answers

    def _keep(self, metrics, sel, k, ce) -> None:
        metrics.setdefault('_ce', {})[k] = (sel, ce)

    def _cost_to_go(self, losses, next_logits, stop_losses, depth, status, mask, alive, step, metrics) -> list:
        """Backward recursion over one row's prefix: stop now against continuing through future steps."""
        price = self.price(step)
        n = len(depth)
        value = torch.full((n,), float('inf'))
        targets: dict = {}
        for k in range(len(next_logits), 0, -1):
            active, _, _ = next_logits[k - 1]
            stop = stop_losses[active, k]
            cont = price + value[active]
            last = depth[active] == k
            go = (~last) & (cont < stop)
            targets[k] = torch.where(go, CONTINUE, torch.where(status[active] == 0, FINISH, UNRESOLVED))
            value[active] = torch.where(go, cont, stop)
        terms = [F.cross_entropy(logits, targets[k + 1], reduction='none')
                 for k, (active, logits, _) in enumerate(next_logits)]
        if terms:
            losses['next'] = torch.cat(terms).mean()
        kept = metrics.get('_ce', {})
        answers = []
        for k, (sel, ce) in kept.items():
            use = (depth[sel] == k) & (status[sel] == 0) & mask[sel] & alive[sel]
            if use.any():
                answers.append(ce[use])
        return answers

    def _expected_stop(self, next_logits, depth, status, mask, metrics) -> list:
        """The exact expected answer loss over stop depths on the shared prefix (no operation labels)."""
        n = len(depth)
        reach = torch.ones(n)
        expected = torch.zeros(n)
        mass = torch.zeros(n)
        kept = metrics.get('_ce', {})
        for k, (active, logits, _) in enumerate(next_logits, start=1):
            p = F.softmax(logits[:, [FINISH, CONTINUE]], -1)
            sel, ce = kept[k]
            stop_here = torch.where(depth[active] == k, torch.ones_like(p[:, 0]), p[:, 0])
            weight = reach[active] * stop_here
            expected = expected.index_add(0, active, weight * ce)
            mass = mass.index_add(0, active, weight)
            reach = reach.index_copy(0, active, reach[active] * p[:, 1])
        use = (status == 0) & mask
        return [expected[use] / mass[use].clamp_min(1e-6)] if use.any() else []

    # ------------------------------------------------------------- optimization
    def step(self) -> dict:
        ep = training_episode(self.spec, self.step_count)
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.forward(ep, self.step_count)
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite loss')
        if loss.requires_grad:           # false only without labels on a batch with nothing to answer
            loss.backward()
        norms = []
        for group in (self.memory_parameters, self.other_parameters):
            if self.spec.clip == 'global':
                norm = float(torch.nn.utils.clip_grad_norm_(group, self.spec.grad_clip))
            else:                        # one large tensor cannot scale down the update of every other one
                norm = math.sqrt(sum(float(torch.nn.utils.clip_grad_norm_([p], self.spec.grad_clip)) ** 2
                                     for p in group if p.grad is not None))
            if not math.isfinite(norm):
                raise RuntimeError('non-finite gradient')
            norms.append(norm)
        if loss.requires_grad:
            self.optimizer.step()
        self.step_count += 1
        metrics.update(step=self.step_count, loss=float(loss.detach()), memory_norm=norms[0], norm=norms[1])
        return metrics

    def frozen_conservation(self) -> dict:
        after = frozen_digest(self.tower, self.frozen_names)
        return {'before': self.digest_before, 'after': after, 'unchanged': after == self.digest_before,
                'frozen_parameters': sum(p.numel() for n, p in self.tower.named_parameters()
                                         if n in set(self.frozen_names)),
                'trainable_parameters': sum(p.numel() for p in self.parameters)}

    def state_dict(self) -> dict:
        return {'spec': self.spec.to_dict(), 'control': self.tower.relational.control.config.to_dict(),
                'step': self.step_count, 'frozen_digest': self.digest_before,
                'trainable': {n: p.detach().clone() for n, p in self.named},
                'optimizer': copy.deepcopy(self.optimizer.state_dict())}

    def load_state_dict(self, payload: dict) -> None:
        if payload['frozen_digest'] != self.digest_before:
            raise ValueError('frozen faculties differ from the checkpoint')
        with torch.no_grad():
            for name, p in self.named:
                p.copy_(payload['trainable'][name])
        self.optimizer.load_state_dict(payload['optimizer'])
        self.step_count = payload['step']

    def close(self) -> None:
        for p in self.parameters:
            p.requires_grad_(False)
