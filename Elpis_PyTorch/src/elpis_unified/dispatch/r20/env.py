"""R20 over the frozen components: R19's transaction loop with relational publications, exact identity relations,
conditioned key construction, a Decide-owned transformation through APRA, a persistent objective and bounded
recovery. SI still chooses every operation; this module receives no label.

Exact identities are carried as integer bytes and only ever gathered or compared; learned projections score them.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ooda_dev.apra import neutral_state, refine_state

from ...native.engine import ANSWER_SCALE, segment_content, segment_targets, set_ce
from ...relational import faculties
from ..banks import DIRECT, OBSERVE
from ..native_env import COMMIT_SOURCE, OPERANDS, RESOLVED, Env, rms
from .banks import (C20, COUNTS_MAX, DESTINATION20, EXTRA_PHI, OBJECTIVE_SOURCE, OPS20, PHI20, RESULT, SLOT20,
                    SLOTS20, COMBINE)

N_OPS19 = len(OPS20) - 1
MAX_COMBINES = 4
# candidate index ranges by provenance
V_RANGE, PV_RANGE, SLOT_RANGE, SLOTT_RANGE, OBJ_RANGE = range(8, 17), range(17, 19), range(19, 23), range(23, 27), \
    range(29, C20)


class R20Env(Env):
    """``objective``: a session's carried objective per row (``{vec, key, rec, prog, has}``), or None."""

    ops = OPS20

    def __init__(self, tower, x, pages, *, objective: dict | None = None, **options):
        super().__init__(tower, x, pages, **options)
        cfg, N, w = self.cfg, self.n, self.cfg.width

        def zeros(*shape, dtype=torch.long):
            return torch.zeros(N, *shape, dtype=dtype)
        self.first_key, self.last_key = zeros(16), zeros(16)
        self.has_first, self.first_matched, self.last_matched = (zeros(dtype=torch.bool) for _ in range(3))
        self.missed, self.misses = zeros(cfg.max_missing, 16), zeros()
        self.result, self.combines = zeros(), zeros()
        self.first_vec = torch.zeros(N, w, dtype=self.dtype)
        self.obj_vec = torch.zeros(N, w, dtype=self.dtype)
        self.obj_key, self.obj_rec, self.obj_prog = zeros(8), zeros(8), zeros()
        self.obj_has = zeros(dtype=torch.bool)
        self.stored_vec = torch.zeros(N, w, dtype=self.dtype)
        self.stored_key, self.stored_rec, self.stored_prog = zeros(8), zeros(8), zeros()
        self.stored, self.cleared = zeros(dtype=torch.bool), zeros(dtype=torch.bool)
        self.persisted = zeros(dtype=torch.bool)
        self.objective0 = objective
        self.objective_after = None
        switch = options.get('switch')
        self.switch_at = torch.full((self.B,), -1) if switch is None else switch.clone()

    def _banks(self, tower):
        return tower.relational.r20

    # ------------------------------------------------------------------ protocol
    def destination(self, op: str):
        name = DESTINATION20[op]
        if name is not None and 'destination' in self.ablate:
            order = ('observe', 'orient', 'decide', 'act')
            name = order[(order.index(name) + 1) % len(order)]
        return name

    def legal(self, rows: torch.Tensor) -> torch.Tensor:
        legal = torch.zeros(len(rows), len(OPS20), dtype=torch.bool)
        legal[:, :N_OPS19] = super().legal(rows)
        if self.cfg.recovery:                          # ablated: a miss ends reading
            cap = 1 if 'recovery' in self.ablate else self.cfg.max_missing
            legal[:, OBSERVE] &= self.misses[rows] < cap
        if self.cfg.compute == 'decide':
            legal[:, COMBINE] = (self.combines[rows] < MAX_COMBINES) & \
                (self.has[rows] | (self.nslot[rows] > 0) | (self.combines[rows] > 0))
        return legal

    def execute(self, op: str, rows: torch.Tensor, u, targets, forced: torch.Tensor, losses) -> None:
        self.ops_log[rows, self.events[rows]] = OPS20.index(op)
        self.events[rows] += 1
        self.arg_right[rows] = True
        getattr(self, '_' + op)(rows, u, targets, forced, losses)

    def first_state(self, rows: torch.Tensor, state: torch.Tensor) -> None:
        self.first_vec = self.first_vec.index_copy(0, rows, state.to(self.first_vec.dtype))

    # ------------------------------------------------------------------ publications
    def _resources(self, rows) -> torch.Tensor:
        cfg, si = self.cfg, self.banks['si']
        code = si.count_code(self.reads[rows].clamp_max(cfg.max_reads))
        similarity = torch.einsum('mb,mkb->mk', code, si.byte(self.emb, self.window[rows]))
        reads, nslot = self.reads[rows], self.nslot[rows]
        return torch.cat((similarity, torch.stack((reads / 16, self.refines[rows] / 16, self.revisions[rows] / 2), 1),
                          F.one_hot(nslot.clamp_max(4), 5).float(),
                          torch.stack((self.recalls[rows] / 2, self.written[rows].float(), self.seen[rows].float(),
                                       self.has[rows].float()), 1),
                          self.legal(rows)[:, :N_OPS19].float(), (self.events[rows] / self.max_events)[:, None],
                          F.one_hot(reads.clamp_max(5), 6).float()), 1)

    def count_probabilities(self, rows) -> torch.Tensor:
        """``[m, 4, 17]``: what count each window byte states (0: none), learned."""
        si = self.banks['si']
        return F.softmax(si.count_value(si.byte(self.emb, self.window[rows])), -1)

    def _count_features(self, rows) -> torch.Tensor:
        """Progress against the stated count: P(count == reads), P(count > reads), P(count < reads), P(a count)."""
        p = self.count_probabilities(rows)
        reads = self.reads[rows]
        n = torch.arange(COUNTS_MAX + 1)
        eq = ((n[None] == reads[:, None]) & (n[None] > 0)).to(p.dtype)
        gt = (n[None] > reads[:, None]).to(p.dtype)
        lt = ((n[None] < reads[:, None]) & (n[None] > 0)).to(p.dtype)
        parts = [torch.einsum('mjn,mn->mj', p, v) for v in (eq, gt, lt)] + [1.0 - p[..., 0]]
        return torch.cat(parts, 1)

    def _history_ids(self, rows) -> tuple:
        h = self.history[rows, :, :8]
        valid = torch.arange(h.shape[1])[None] < self.reads[rows, None]
        return h, valid

    def _in_history(self, rows, segment: torch.Tensor) -> torch.Tensor:
        h, valid = self._history_ids(rows)
        return ((h == segment[:, None]).all(-1) & valid).any(-1) & segment.any(-1)

    def _relations2(self, rows) -> torch.Tensor:
        """Exact relations the first-byte flags cannot state (identity-free)."""
        w = self.window[rows]
        record = self.record[rows, 24:32] * self.has[rows, None]
        payload = torch.cat((record[:, 1:], record.new_zeros(len(rows), 1)), 1)
        p0 = record[:, 1:2].expand(-1, 8)
        slots = self.slots[rows]
        misses = self.misses[rows]
        result = self.result[rows]
        features = [self._in_history(rows, payload), self._in_history(rows, p0),
                    self._in_history(rows, w[:, 3:4].expand(-1, 8)), self._in_history(rows, w[:, 2:3].expand(-1, 8)),
                    (p0 == self.first_key[rows, :8]).all(-1) & self.has[rows],
                    misses > 0, misses / max(1, self.cfg.max_missing), self.has[rows] & ~self.last_matched[rows],
                    result > 0, (result == w[:, 3]) & (result > 0), (result == w[:, 2]) & (result > 0),
                    (result == w[:, 1]) & (result > 0),
                    (slots[:, 0, 1:] == slots[:, 1, 1:]).all(-1) & (self.nslot[rows] > 1),
                    self.obj_has[rows], self.combines[rows] / MAX_COMBINES, self.has_first[rows]]
        out = torch.stack([f.float() for f in features], 1)
        if 'identity' in self.ablate or self.cfg.identity == 'r19':
            out = torch.zeros_like(out)
        return out

    def _key_inputs(self, rows, key, matched, valid) -> torch.Tensor:
        """A queried key as a publication: its two segment bytes and exact relations (not its identity)."""
        bank, emb = self.banks['observe'], self.emb
        identity, relation = key[:, 0], key[:, 8]
        w = self.window[rows]
        recall = self.recall[rows] * self.present[rows]
        commit = self.commit[rows] * self.commit_read[rows]

        def eq(b):
            return (identity == b) & (identity > 0)
        flags = torch.stack((matched, eq(w[:, 3]), eq(w[:, 2]), eq(w[:, 1]), eq(w[:, 0]), eq(recall), eq(commit),
                             relation == identity), 1).to(self.dtype)
        return torch.cat((bank.byte(emb, identity), bank.byte(emb, relation), flags), 1) * valid[:, None]

    def _previous_reads(self, rows) -> torch.Tensor:
        bank, emb = self.banks['observe'], self.emb
        first = self._key_inputs(rows, self.first_key[rows], self.first_matched[rows], self.has_first[rows])
        last = self._key_inputs(rows, self.last_key[rows], self.last_matched[rows], self.reads[rows] > 0)
        record = self.record[rows, 24:32] * self.has[rows, None]
        p0 = record[:, 1:2].expand(-1, 8)
        flags = torch.stack((self.has[rows], self.last_matched[rows], self.prev_has[rows], self.misses[rows] > 0,
                             self._in_history(rows, p0), (p0 == self.first_key[rows, :8]).all(-1) & self.has[rows],
                             record[:, 1] == self.window[rows, 3], record[:, 0] > 0), 1).to(self.dtype)
        third = torch.cat((bank.byte(emb, record[:, 0]), bank.byte(emb, record[:, 1]), flags), 1) \
            * (self.reads[rows] > 0)[:, None]
        return torch.cat((first, last, third), 1)

    def tokens(self, rows: torch.Tensor) -> tuple:
        cfg, banks, emb = self.cfg, self.banks, self.emb
        base, valid = super().tokens(rows)
        m = len(rows)
        out = torch.cat((base, base.new_zeros(m, len(SLOTS20) - base.shape[1], cfg.width)), 1)
        valid = torch.cat((valid, valid.new_zeros(m, len(SLOTS20) - valid.shape[1])), 1)
        at = valid[:, SLOT20['relations']].clone()          # a view would change under later validity writes
        if at.any():
            out[at, SLOT20['relations']] += banks['si'].relations2(self._relations2(rows[at])).to(out.dtype)
        at = valid[:, SLOT20['resources']].clone()          # a view would change under later validity writes
        if at.any() and cfg.count_match and 'count' not in self.ablate:
            out[at, SLOT20['resources']] += banks['si'].count_features(self._count_features(rows[at])).to(out.dtype)

        def put(name, mask, make):
            if name in self.ablate or (not cfg.workspace and name != 'objective'):
                return
            where = mask.nonzero()[:, 0]
            if len(where):
                out[where, SLOT20[name]] = make(where, rows[where]).to(out.dtype)
                valid[where, SLOT20[name]] = True
        observe = banks['observe']
        put('first_key', self.has_first[rows] & (self.reads[rows] > 0), lambda _, r: observe.key_token(
            self._key_inputs(r, self.first_key[r], self.first_matched[r], self.has_first[r])))
        put('last_key', self.reads[rows] > 1, lambda _, r: observe.key_token(
            self._key_inputs(r, self.last_key[r], self.last_matched[r], self.reads[r] > 0)))
        put('unresolved', (self.reads[rows] > 0) & ~self.last_matched[rows] if cfg.recovery else
            torch.zeros(m, dtype=torch.bool), lambda _, r: observe.key_token(
                self._key_inputs(r, self.last_key[r], self.last_matched[r], self.reads[r] > 0)))
        decide = banks['decide']
        put('result', self.result[rows] > 0, lambda _, r: decide.result(torch.cat((
            decide.byte(emb, self.result[r]), torch.ones(len(r), 1),
            (self.window[r] == self.result[r, None]).float()), 1)))
        si = banks['si']
        put('objective', self.obj_has[rows], lambda _, r: si.objective(torch.cat((
            self.obj_vec[r], si.byte(emb, self.obj_key[r, 0]), si.byte(emb, self.obj_rec[r, 1]),
            F.one_hot(self.obj_prog[r].clamp_max(5), 6).float()), 1)))
        return out, valid

    # ------------------------------------------------------------------ operands
    def candidates(self, rows: torch.Tensor) -> tuple:
        content, _ = super().candidates(rows)
        m = len(rows)
        result = self.result[rows][:, None, None].expand(-1, 1, 8)
        has = self.obj_has[rows][:, None]
        okey = (self.obj_key[rows] * has)[:, None]
        payload = (self.obj_rec[rows, 1:4] * has)[:, :, None].expand(-1, -1, 8)
        content = torch.cat((content, result, okey, payload), 1)
        assert content.shape == (m, C20, 8)
        return content, content.any(-1)

    def kinds(self, rows) -> torch.Tensor:
        """The record type byte behind each candidate (0: not from a record)."""
        out = torch.zeros(len(rows), C20, dtype=torch.long)
        out[:, list(V_RANGE)] = (self.record[rows, 24] * self.has[rows])[:, None]
        out[:, list(PV_RANGE)] = (self.previous[rows, 24] * self.prev_has[rows])[:, None]
        slot = self.slots[rows, :, 0]
        out[:, list(SLOT_RANGE)] = slot
        out[:, list(SLOTT_RANGE)] = slot
        out[:, list(OBJ_RANGE)] = (self.obj_rec[rows, 0] * self.obj_has[rows])[:, None]
        return out

    def features(self, rows, content, mask) -> torch.Tensor:
        base = super().features(rows, content, mask)
        m, n = len(rows), content.shape[1]
        if self.cfg.identity == 'r19' or 'identity' in self.ablate or 'exact' in self.ablate:
            return torch.cat((base, base.new_zeros(m, n, EXTRA_PHI)), -1)
        w = self.window[rows]
        record = self.record[rows, 24:32] * self.has[rows, None]
        previous = self.previous[rows, 24:32] * self.prev_has[rows, None]
        zero = record.new_zeros(m, 8)
        pad = lambda a: torch.cat((a, zero[:, :8 - a.shape[1]]), 1)                              # noqa: E731
        repeat = lambda b: b[:, None].expand(-1, 8)                                               # noqa: E731
        refs = torch.stack([repeat(w[:, i]) for i in range(4)] + [
            pad(w[:, 2:]), pad(w[:, 1:]), repeat(self.recall[rows] * self.present[rows]),
            repeat(self.commit[rows] * self.commit_read[rows]), pad(record[:, 1:]), repeat(record[:, 1]),
            repeat(previous[:, 1]), self.first_key[rows, :8] * self.has_first[rows, None],
            self.last_key[rows, :8] * (self.reads[rows] > 0)[:, None], repeat(self.result[rows]),
            self.obj_key[rows] * self.obj_has[rows, None]], 1)
        full = (content[:, :, None] == refs[:, None]).all(-1) & (refs.any(-1)[:, None]) & mask[:, :, None]
        history, hvalid = self._history_ids(rows)
        in_history = ((content[:, :, None] == history[:, None]).all(-1) & hvalid[:, None]).any(-1) & mask
        slots = self.slots[rows]
        occupied = torch.arange(OPERANDS)[None] < self.nslot[rows, None]
        payloads = torch.cat((torch.cat((slots[:, :, 1:], slots.new_zeros(m, OPERANDS, 1)), 2),
                              slots[:, :, 1:2].expand(-1, -1, 8)), 1)
        in_slots = ((content[:, :, None] == payloads[:, None]).all(-1) &
                    torch.cat((occupied, occupied), 1)[:, None]).any(-1) & mask
        missed = self.missed[rows, :, :8]
        mvalid = torch.arange(missed.shape[1])[None] < self.misses[rows, None]
        in_missed = ((content[:, :, None] == missed[:, None]).all(-1) & mvalid[:, None]).any(-1) & mask
        if not self.cfg.recovery or 'recovery' in self.ablate:
            in_missed = torch.zeros_like(in_missed)
        head = content[:, :, :3]
        bytewise = ((head[:, :, :, None] == w[:, None, None]) & (head[:, :, :, None] > 0)).flatten(2)
        uniform = (content == content[:, :, :1]).all(-1) & mask
        two = (content[:, :, 1] > 0) & (content[:, :, 2] == 0) & ~uniform
        three = (content[:, :, 1] > 0) & (content[:, :, 2] > 0) & (content[:, :, 3] == 0) & ~uniform
        extra = torch.cat((full, in_history[..., None], in_slots[..., None], in_missed[..., None], bytewise,
                           uniform[..., None], two[..., None], three[..., None]), -1).to(base.dtype)
        assert extra.shape[-1] == EXTRA_PHI and base.shape[-1] + EXTRA_PHI == PHI20
        return torch.cat((base, extra), -1)

    # ------------------------------------------------------------------ operations
    def _compose(self, rows, u, targets, forced, losses) -> torch.Tensor:
        cfg, bank, m = self.cfg, self.banks['observe'], len(rows)
        if cfg.reads == 'conditioned' and 'previous_reads' not in self.ablate:
            u = u + bank.previous(self._previous_reads(rows).to(u.dtype))
        content, mask = self.observe_candidates(rows)
        feats = self.features(rows, content, mask)
        keys = bank.keys[None] + bank.phi(feats)
        n = content.shape[1]
        query = bank.query(u).view(m, 2, -1)
        literal = bank.literal(u).view(m, 2, 256)

        def scores(q, lit):
            p = torch.einsum('mk,mck->mc', q, keys).masked_fill(~mask, -1e9)
            return torch.cat((p, lit.to(p.dtype)), -1)
        s1 = scores(query[:, 0], literal[:, 0])
        valid = available = chosen = match = label = None
        if targets is not None:
            match, label = targets
            valid, available = segment_targets(content, mask, label['key'])
            chosen = match & available
        first = self._pick(rows, s1)
        used = first if valid is None else torch.where(forced & chosen, valid[:, 0].float().argmax(-1), first)
        q2, lit2 = query[:, 1], literal[:, 1]
        if cfg.construction == 'conditioned' and 'conditioning' not in self.ablate:
            pointer = used < n
            at = used.clamp_max(n - 1)
            byte = torch.where(pointer, content[torch.arange(m), at, 0], used - n)
            cond = torch.cat((bank.byte(self.emb, byte), feats[torch.arange(m), at] * pointer[:, None]), 1)
            q2 = q2 + bank.condition(cond)
            lit2 = lit2 + bank.condition_literal(cond)
        s2 = scores(q2, lit2)
        if cfg.pairs == 'joint':
            a = torch.cat((bank.pair_a(keys), bank.pair_literal_a.weight.expand(m, -1, -1)), 1)
            b = torch.cat((bank.pair_b(keys), bank.pair_literal_b.weight.expand(m, -1, -1)), 1)
            joint = s1[:, :, None] + s2[:, None, :] + torch.einsum('mip,mjp->mij', a, b)
            if losses is not None and chosen is not None and chosen.any():
                pair_valid = valid[chosen, 0][:, :, None] & valid[chosen, 1][:, None, :]
                losses.add('operand', set_ce(joint[chosen].flatten(1), pair_valid.flatten(1)),
                           torch.full((int(chosen.sum()),), 2), rows=rows[chosen])
            best = joint.flatten(1).argmax(-1)
            size = s1.shape[1]
            picked = torch.stack((best // size, best % size), 1)
        else:
            segments = torch.stack((s1, s2), 1)
            if losses is not None and chosen is not None and chosen.any():
                flat = segments[chosen].reshape(-1, segments.shape[-1])
                losses.add('operand', set_ce(flat, valid[chosen].reshape(-1, segments.shape[-1])),
                           torch.arange(2).repeat(int(chosen.sum())), rows=rows[chosen].repeat_interleave(2))
            picked = torch.stack((first, self._pick(rows, s2)), 1)
        if targets is not None:
            picked = self._supply('observe', rows, picked, valid.float().argmax(-1), (forced & chosen)[:, None],
                                  match=match, available=available, content=content)
        key = segment_content(content, picked)
        if 'identity_perm' in self.ablate and m > 1:
            key = key.roll(1, 0)
        if 'relation_perm' in self.ablate and m > 1:                 # relation segments exchanged between rows
            key = torch.cat((key[:, :8], key[:, 8:].roll(1, 0)), 1)
        key = self._native_key(rows, key, targets)
        if targets is not None:
            self.arg_right[rows] = torch.where(match, (key == label['key']).all(-1), True)
        return key

    def _query(self, rows, key, targets, losses) -> None:
        super()._query(rows, key, targets, losses)
        matched = self.stats[rows, 1] > 0
        first = ~self.has_first[rows]
        self.first_key[rows[first]] = key[first]
        self.first_matched[rows[first]] = matched[first]
        self.has_first[rows] = True
        self.last_key[rows] = key
        self.last_matched[rows] = matched
        miss = (~matched & (self.misses[rows] < self.cfg.max_missing)).nonzero()[:, 0]
        self.missed[rows[miss], self.misses[rows[miss]]] = key[miss]
        self.misses[rows] += (~matched).long()

    def _combine(self, rows, u, targets, forced, losses):
        """Decide's transformation: two exact operands, APRA's native update from the adapter's evidence, and a
        result byte read back through the frozen Decode."""
        bank, emb, m = self.banks['decide'], self.emb, len(rows)
        content, mask = self.candidates(rows)
        mask = mask.clone()
        mask[:, DIRECT] = False
        feats = self.features(rows, content, mask)
        keys = bank.keys[None] + bank.phi(feats)
        kinds = self.kinds(rows)
        scores = [torch.einsum('mk,mck->mc', q(u), keys).masked_fill(~mask, -1e9)
                  for q in (bank.x_query, bank.y_query)]
        x, y = self._pick(rows, scores[0]), self._pick(rows, scores[1])
        ok = None
        if targets is not None:
            match, label = targets
            sets = [mask & (content[:, :, 0] == label[v][:, None]) & ((label[k][:, None] == 0) | (kinds == label[k][:, None]))
                    for v, k in (('x', 'kx'), ('y', 'ky'))]
            ok = match & sets[0].any(-1) & sets[1].any(-1)
            if losses is not None and ok.any():
                for i in range(2):
                    losses.add('transform_operand', set_ce(scores[i][ok], sets[i][ok]),
                               torch.full((int(ok.sum()),), i), rows=rows[ok])
            x = self._supply('combine_x', rows, x, sets[0].float().argmax(-1), forced & ok, match=ok)
            y = self._supply('combine_y', rows, y, sets[1].float().argmax(-1), forced & ok, match=ok)
        at = torch.arange(m)
        vx, vy, kx, ky = content[at, x, 0], content[at, y, 0], kinds[at, x], kinds[at, y]
        flags = torch.stack(((content[at, x] == content[at, y]).all(-1), vx == vy, kx == ky, kx > 0), 1)
        if 'identity' in self.ablate:
            flags = torch.zeros_like(flags)
        inputs = torch.cat((bank.byte(emb, vx), bank.byte(emb, vy), bank.byte(emb, kx), bank.byte(emb, ky),
                            flags.to(u.dtype), u), 1)
        evidence = bank.evidence2(bank.transform(inputs))
        anchor = bank.anchor.expand(m, -1).to(evidence.dtype)
        if 'apra' in self.ablate:
            delta = torch.zeros_like(anchor)
        else:
            native = refine_state(self.tower.core, anchor, faculties.capped(evidence, anchor, self.evidence_cap))
            delta = native - neutral_state(self.tower.core, anchor)
            self.calls['apra'] += m
        logits = self.tower.act(rms(bank.interpret(rms(delta)))) * ANSWER_SCALE
        result = logits.argmax(-1)
        if targets is not None:
            gold = label['r']
            if losses is not None and ok.any():
                losses.add('transform', F.cross_entropy(logits[ok], gold[ok], reduction='none'), gold[ok],
                           rows=rows[ok])
            picked_right = sets[0].gather(1, x[:, None])[:, 0] & sets[1].gather(1, y[:, None])[:, 0]
            result = self._supply('combine_result', rows, result, gold, forced & match, match=match)
            self.arg_right[rows] = torch.where(match, ok & picked_right & (result == gold), True)
        if 'result' in self.ablate:
            result = torch.zeros_like(result)
        self.result[rows] = result
        self.combines[rows] += 1

    def _act(self, rows, u, targets, forced, losses):
        cfg, bank, emb, m = self.cfg, self.banks['act'], self.emb, len(rows)
        usable = None
        content, mask = self.candidates(rows)
        feats = self.features(rows, content, mask)
        point = torch.einsum('mk,mck->mc', bank.query(u), bank.keys[None] + bank.phi(feats))
        point = point.masked_fill(~mask, -1e9)
        compute = cfg.compute == 'act'
        computed = None
        if compute:
            point = torch.cat((point, bank.computed(u).to(point.dtype)), 1)
            computed = self._compute(rows, u)
        picked = point.argmax(-1)
        keep, hold = bank.retain(u)[:, 0], bank.persist(u)[:, 0]
        if cfg.lookahead:
            hold = hold + bank.ahead((self._remaining(rows) > 0).float()[:, None].to(hold.dtype))[:, 0]
        retain, persist = keep > 0, hold > 0
        scored = follow = torch.zeros(m, dtype=torch.bool)
        if targets is not None:
            match, label = targets
            y, must = label['y'], label['compute']
            scored = match & label['scored']
            copies = (content[:, :, 0] == y[:, None]) & mask
            if compute:
                copies &= ~must[:, None]
            else:                                             # a computed answer comes from the transformation
                result_only = torch.zeros(C20, dtype=torch.bool)
                result_only[RESULT] = True
                copies &= ~must[:, None] | result_only[None]
            copies[:, DIRECT] &= ~label['question']
            follow = ~label['question'] & mask[:, DIRECT]
            copies[follow] = F.one_hot(torch.full((int(follow.sum()),), DIRECT), C20).bool()
            valid = torch.cat((copies, (must | ~copies.any(-1))[:, None]), 1) if compute else copies
            usable = scored & valid.any(-1)
            if losses is not None:
                if usable.any():
                    losses.add('output', set_ce(point[usable], valid[usable]),
                               must[usable].long() + 2 * label['question'][usable].long(), rows=rows[usable])
                if compute:
                    own = scored & ~copies.any(-1)
                    if own.any():
                        losses.add('compute', F.cross_entropy(self.tower.act(rms(computed[own])) * ANSWER_SCALE,
                                                              y[own], reduction='none'),
                                   label['question'][own].long(), rows=rows[own])
                if match.any():
                    losses.add('retain', F.binary_cross_entropy_with_logits(
                        keep[match], label['retain'][match].float(), reduction='none'),
                        label['retain'][match].long(), rows=rows[match])
                care = match & label.get('persist_care', torch.zeros_like(match))      # unsupervised if unlabelled
                if care.any():
                    losses.add('persist', F.binary_cross_entropy_with_logits(
                        hold[care], label['persist'][care].float(), reduction='none'),
                        label['persist'][care].long(), rows=rows[care])
            if 'free_output' not in self.ablate:
                picked = self._supply('output', rows, picked, valid.float().argmax(-1), forced & usable, match=usable)
            retain = self._supply('retain', rows, retain, label['retain'], forced & match, match=match)
            if 'persist' in label:
                persist = self._supply('persist', rows, persist, label['persist'],
                                       forced & match & label['persist_care'], match=match & label['persist_care'])
            self.arg_right[rows] = torch.where(usable, valid.gather(1, picked[:, None])[:, 0], True)
        gathered = content.roll(1, 0) if 'identity_perm' in self.ablate and m > 1 else content
        latents = rms(emb[gathered[:, :, 0]])
        if compute:
            latents = torch.cat((latents, rms(computed)[:, None]), 1)
        latent = latents.gather(1, picked[:, None, None].expand(-1, 1, latents.shape[-1]))[:, 0]
        if losses is not None:
            soft = torch.einsum('mc,mcd->md', F.softmax(point.to(latents.dtype), -1), latents)
            latent = latent + (soft - soft.detach())
        out = self.tower.act(latent)
        if losses is not None and scored.any():
            label = targets[1]
            judged = scored & ~follow if compute else usable & ~follow
            if judged.any():
                losses.add('answer', F.cross_entropy(out[judged] * ANSWER_SCALE, label['y'][judged], reduction='none'),
                           label['compute'][judged].long() + 2 * label['question'][judged].long(), rows=rows[judged])
        self.logits[rows] = out.detach().float()
        self.answer[rows] = out.argmax(-1)
        self.source[rows] = picked
        self.retain[rows] = retain
        self.done[rows] = True
        self.outcome[rows] = RESOLVED
        self.calls['decode'] += m
        if cfg.objective:
            self._keep_objective(rows, persist)

    def _remaining(self, rows) -> torch.Tensor:
        """The payload byte that would still be unanswered after this answer (0: none): byte ``progress + 2`` of the
        resumed objective's record, or of the record read in this transaction."""
        resumed = self.obj_has[rows]
        record = torch.where(resumed[:, None], self.obj_rec[rows], self.record[rows, 24:32] * self.has[rows, None])
        after = torch.where(resumed, self.obj_prog[rows], 0) + 2
        byte = record.gather(1, after.clamp_max(7)[:, None])[:, 0]
        return torch.where(after < 8, byte, 0)

    def _keep_objective(self, rows, persist) -> None:
        """Lifecycle at commitment: INITIALIZE/UPDATE when kept, COMPLETE when a resumed objective is not kept,
        RETAIN (nothing changes) otherwise. Mechanically, only a transaction that has an objective can keep one: it
        resumed it, or it read something (a direct byte can never overwrite a waiting objective)."""
        resumed = self.obj_has[rows]
        persist = persist & (resumed | self.has_first[rows])
        self.persisted[rows] = persist
        keep = rows[persist]
        if len(keep):
            r = resumed[persist]
            vec = torch.where(r[:, None], self.obj_vec[keep], self.first_vec[keep])
            self.stored_vec = self.stored_vec.index_copy(0, keep, vec)
            self.stored_key[keep] = torch.where(r[:, None], self.obj_key[keep], self.first_key[keep, :8])
            record = self.record[keep, 24:32] * self.has[keep, None]
            self.stored_rec[keep] = torch.where(r[:, None], self.obj_rec[keep], record)
            self.stored_prog[keep] = torch.where(r, self.obj_prog[keep] + 1, torch.ones_like(self.obj_prog[keep]))
            self.stored[keep] = True
        self.cleared[rows] = resumed & ~persist

    def _miss(self, rows, u, targets, forced, losses):
        super()._miss(rows, u, targets, forced, losses)
        self.cleared[rows] = self.obj_has[rows]

    # ------------------------------------------------------------------ session memory
    def resolve(self) -> bool:
        if not self.blocked.any():
            return False
        rows = self.blocked.nonzero()[:, 0]
        source = self.read_src[rows]
        served = False
        bank_rows = rows[source < COMMIT_SOURCE]
        if len(bank_rows):
            self._build()
            self._read(bank_rows, self.read_src[bank_rows])
            served = True
        for i in rows[source >= COMMIT_SOURCE].tolist():
            row, t = divmod(i, self.T)
            if not bool(self.done[row * self.T:i].all()):
                continue
            if int(self.read_src[i]) == COMMIT_SOURCE:
                at = torch.tensor([i])
                self.commit[i] = self._recall_result(at, torch.tensor([self._register(row, t)]),
                                                     torch.ones(1, dtype=torch.bool))[0]
                self.commit_read[i] = True
            else:
                self._load_objective(i, row, t)
            self.blocked[i] = False
            served = True
        return served

    def _latest_objective(self, row: int, end: int):
        """The last flat index in ``[row * T, end)`` that stored or cleared the objective, or None."""
        start = row * self.T
        at = (self.stored[start:end] | self.cleared[start:end]).nonzero()[:, 0]
        return start + int(at[-1]) if len(at) else None

    def _load_objective(self, i: int, row: int, t: int) -> None:
        if not self.cfg.objective or 'objective' in self.ablate:
            return
        j = self._latest_objective(row, i)
        edit = int(self.switch_at[row])
        at = torch.tensor([i])
        if j is not None:
            if not bool(self.stored[j]) or (edit >= 0 and j % self.T < edit <= t):      # COMPLETE or INVALIDATE
                return
            entry = (self.stored_vec[j:j + 1], self.stored_key[j], self.stored_rec[j], self.stored_prog[j])
        else:
            o = self.objective0
            if o is None or not bool(o['has'][row]) or (edit >= 0 and edit <= t):
                return
            entry = (o['vec'][row:row + 1], o['key'][row], o['rec'][row], o['prog'][row])
        self.obj_vec = self.obj_vec.index_copy(0, at, entry[0].to(self.obj_vec.dtype))
        self.obj_key[i], self.obj_rec[i], self.obj_prog[i] = entry[1], entry[2], entry[3]
        self.obj_has[i] = True
        self.recall[i], self.present[i] = int(entry[1][0]), True

    def close(self) -> None:
        super().close()
        vec = torch.zeros(self.B, self.cfg.width, dtype=self.dtype)
        key, rec, prog = torch.zeros(self.B, 8, dtype=torch.long), torch.zeros(self.B, 8, dtype=torch.long), \
            torch.zeros(self.B, dtype=torch.long)
        has = torch.zeros(self.B, dtype=torch.bool)
        for row in range(self.B):
            j = self._latest_objective(row, (row + 1) * self.T)
            if j is None:
                o = self.objective0
                if o is not None:
                    vec[row], key[row], rec[row], prog[row], has[row] = (o['vec'][row], o['key'][row], o['rec'][row],
                                                                         o['prog'][row], o['has'][row])
            elif bool(self.stored[j]):
                vec[row], key[row], rec[row], prog[row] = (self.stored_vec[j].detach(), self.stored_key[j],
                                                           self.stored_rec[j], self.stored_prog[j])
                has[row] = True
        self.objective_after = {'vec': vec, 'key': key, 'rec': rec, 'prog': prog, 'has': has}
