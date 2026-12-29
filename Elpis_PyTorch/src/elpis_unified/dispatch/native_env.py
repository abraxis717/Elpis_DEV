"""R19 over the real frozen components: one transaction per byte, every operation chosen by the controller.

Frozen and unchanged: the ERSA byte recurrence (orientation), the ERSA bank (delta kernel), HARP's page-key encoder
and ranking, APRA refinement, the Decode head and the selected R13 direct path, whose byte is one more source the
Act bank may gather (never an operation choice). Exact operands are gathered by index from visible bytes; the banks
only score them. This module receives no label: supervision lives in ``program.py`` and reaches it only as the
``targets`` the executor passes, never in autonomous execution.

A transaction starts from the frozen orientation of its position and ends with ACT (commit) or MISS. Session memory
is the ERSA bank and the commitment register; nothing else is carried between bytes.
"""
from __future__ import annotations

import collections

import torch
from torch.nn import functional as F

from ooda_dev.apra import neutral_state, refine_state

from ..native import harp, memory as ersa
from ..native.engine import ANSWER_SCALE, segment_content, segment_targets, set_ce, windows
from ..native.tasks import MISSING, page_status
from ..relational import faculties
from .banks import (ACT, BIND, C, DESTINATION, DESTINATIONS, DIRECT, ERASE, KEY_SOURCES, MISS, OBSERVE, OPS, READ_SOURCES, RECALL, REFINE,
                    RELATIONS, RESOURCES, REVISE, SLOT, SLOTS, WRITE)

RESOLVED, UNRESOLVED, EXHAUSTED = 0, 1, 2
COMMIT_SOURCE = len(KEY_SOURCES)                      # read source index of the commitment register
OPERANDS = 4


def rms(v: torch.Tensor) -> torch.Tensor:
    return v / v.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


class Env:
    """Transactions of ``x [B, T]`` (flat index ``row * T + position``) against resident ``pages``.

    ``include`` leaves transactions out (training subsample); ``memory``/``commit`` continue a session;
    ``ablate`` is for causal interventions: publication slot names (removed from the workspace), ``harp``, ``ersa``,
    ``apra``, ``revise``, ``commit``, ``slots``, ``direct`` (native results removed), ``identity`` (exact identity
    features removed), ``free_output`` (supplied arguments leave the answer itself to the bank),
    ``*_perm`` (results exchanged between the rows of one event) and ``destination`` (each component reads another
    component's query)."""

    ops = OPS

    def __init__(self, tower, x: torch.Tensor, pages: torch.Tensor, *, pages2: torch.Tensor | None = None,
                 switch: torch.Tensor | None = None, signal: torch.Tensor | None = None,
                 include: torch.Tensor | None = None, memory=None, commit: torch.Tensor | None = None,
                 ablate: frozenset = frozenset(), h: torch.Tensor | None = None, tables: harp.Tables | None = None,
                 window: torch.Tensor | None = None, direct: torch.Tensor | None = None):
        banks = self._banks(tower)
        cfg = self.cfg = banks.cfg
        self.tower, self.banks, self.ablate = tower, banks, frozenset(ablate)
        self.evidence_cap = tower.relational.config.evidence_cap
        self.namespace = tower.relational.config.namespace.encode()
        self.emb = tower.core.backbone.embed.weight.detach()
        B, T = x.shape
        N = B * T
        if h is None:                                        # a session supplies its incremental orientation
            with torch.no_grad():
                h = faculties.orient(tower, x, signal)[0]
        self.tables = harp.tables_of(tower, pages, pages2, switch, T) if tables is None else tables
        self.table = self.tables.index.reshape(N)
        self.B, self.T, self.n, self.max_events = B, T, N, cfg.max_events
        self.rounds = 4 * cfg.max_events + 4 * T + 8             # commitment reads resolve one position a round
        self.h0 = h.reshape(N, -1).clone()
        self.dtype = self.h0.dtype
        self.window = windows(x).reshape(N, 4) if window is None else window.reshape(N, 4)
        self.direct = torch.zeros(N, dtype=torch.long) if direct is None or 'direct' in self.ablate \
            else direct.reshape(N).long()
        self.include = torch.ones(N, dtype=torch.bool) if include is None else include.reshape(N).clone()

        def zeros(*shape, dtype=torch.long):
            return torch.zeros(N, *shape, dtype=dtype)
        self.done = ~self.include
        self.blocked = zeros(dtype=torch.bool)
        self.events, self.reads, self.refines, self.revisions, self.recalls, self.nslot = (zeros() for _ in range(6))
        self.written, self.has, self.prev_has, self.present, self.commit_read, self.seen, self.zset = \
            (zeros(dtype=torch.bool) for _ in range(7))
        self.recall, self.commit = zeros(), zeros()
        self.record, self.previous = zeros(32), zeros(32)
        self.stats, self.prev_stats = zeros(4, dtype=torch.float), zeros(4, dtype=torch.float)
        self.slots = zeros(OPERANDS, 8)
        self.history = torch.full((N, cfg.max_reads, 16), -1)
        self.z, self.zb, self.d = self.h0, self.h0, torch.zeros_like(self.h0)
        # session memory
        self.write, self.erase = zeros(dtype=torch.bool), zeros(dtype=torch.bool)
        self.write_id, self.write_const = torch.full((N,), -1), torch.full((N,), -1)
        self.value_byte = zeros()
        self.read_src = torch.full((N,), -1)
        self.memory = ersa.Bank(B) if memory is None else memory
        self.session = memory is not None
        self.built = False
        self.commit0 = torch.zeros(B, dtype=torch.long) if commit is None else commit.clone()
        self.commit_after = self.commit0.clone()
        # outcomes and records
        self.answer = torch.full((N,), -1)
        self.logits = torch.zeros(N, 256)
        self.outcome = torch.full((N,), EXHAUSTED)
        self.retain = zeros(dtype=torch.bool)
        self.arg_right = torch.ones(N, dtype=torch.bool)
        self.ops_log = torch.full((N, cfg.max_events), -1)
        self.keys_log = torch.full((N, cfg.max_reads, 16), -1)
        self.status_pred = torch.full((N, cfg.max_reads), -1)
        self.status_gold = torch.full((N, cfg.max_reads), -1)
        self.source = torch.full((N,), -1)
        self.calls = collections.Counter()

    def _banks(self, tower):
        return tower.relational.r19

    # ------------------------------------------------------------------ the executor's protocol
    def ready(self) -> torch.Tensor:
        self.done |= self.events >= self.max_events              # exhaustion: outcome stays EXHAUSTED
        return (~self.done & ~self.blocked).nonzero()[:, 0]

    def destination(self, op: str):
        name = DESTINATION[op]
        if name is not None and 'destination' in self.ablate:
            name = DESTINATIONS[(DESTINATIONS.index(name) + 1) % len(DESTINATIONS)]
        return name

    def legal(self, rows: torch.Tensor) -> torch.Tensor:
        """Mechanical constraints only: resources, address validity and dependency readiness."""
        cfg = self.cfg
        legal = torch.zeros(len(rows), len(OPS), dtype=torch.bool)
        legal[:, ACT] = legal[:, MISS] = True
        legal[:, OBSERVE] = self.reads[rows] < cfg.max_reads
        legal[:, RECALL] = self.recalls[rows] < cfg.max_recalls
        memory = ~self.written[rows] & (self.recalls[rows] == 0)     # writes precede reads within a position
        legal[:, WRITE] = legal[:, ERASE] = memory
        legal[:, BIND] = self.has[rows] & (self.nslot[rows] < OPERANDS)
        legal[:, REFINE] = self.has[rows] & (self.refines[rows] < cfg.max_refines)
        legal[:, REVISE] = self.has[rows] & (self.revisions[rows] < cfg.max_revisions)
        return legal

    def execute(self, op: str, rows: torch.Tensor, u, targets, forced: torch.Tensor, losses) -> None:
        self.ops_log[rows, self.events[rows]] = OPS.index(op)
        self.events[rows] += 1
        self.arg_right[rows] = True
        getattr(self, '_' + op)(rows, u, targets, forced, losses)

    # ------------------------------------------------------------------ hooks (no-ops here; diagnostics subclass)
    def _supply(self, name, rows, learned, supplied, where, **info):
        """The labelled argument ``supplied`` where ``where``, else the learned one."""
        return torch.where(where, supplied, learned)

    def _native_key(self, rows, key, targets):
        return key

    def _pick(self, rows, scores: torch.Tensor) -> torch.Tensor:
        """A learned discrete argument choice (a key segment, a memory operand) from its scores; a runtime that needs
        credit for the choice may sample it."""
        return scores.argmax(-1)

    def _native_result(self, rows, key, record, found, targets):
        return record, found

    def _recall_result(self, rows, byte, present):
        return byte, present

    def _publication(self, rows, value, targets):
        return value

    # ------------------------------------------------------------------ publications
    def tokens(self, rows: torch.Tensor) -> tuple:
        """The typed workspace ``[m, SLOTS, width]`` and its validity. Absent publications are masked and their
        owner's encoder is not called (no participation, no gradient)."""
        banks, m, emb = self.banks, len(rows), self.emb
        si, observe, orient, decide, act = (banks[k] for k in ('si', 'observe', 'orient', 'decide', 'act'))
        out = torch.zeros(m, len(SLOTS), self.cfg.width, dtype=self.dtype)
        valid = torch.zeros(m, len(SLOTS), dtype=torch.bool)

        def put(name, mask, make):
            if name in self.ablate:
                return
            at = mask.nonzero()[:, 0]
            if len(at):
                out[at, SLOT[name]] = make(at, rows[at]).to(out.dtype)
                valid[at, SLOT[name]] = True
        every = torch.ones(m, dtype=torch.bool)
        window = self.window[rows]
        for i in range(4):
            put(f'window{i}', window[:, i] > 0, lambda at, r, i=i: si.window(torch.cat(
                (si.byte(emb, window[at, i]), torch.ones(len(at), 1)), 1)))
        put('orientation', every, lambda at, r: si.orientation(rms(self.h0[r])))
        put('commit', self.commit_read[rows], lambda at, r: act.commit(torch.cat(
            (act.byte(emb, self.commit[r]), (self.commit[r] > 0).float()[:, None]), 1)))
        put('recall', self.recalls[rows] > 0, lambda at, r: orient.recall(torch.cat(
            (orient.byte(emb, self.recall[r] * self.present[r]), self.present[r].float()[:, None]), 1)))
        put('record', self.reads[rows] > 0, lambda at, r: self._record_token(r, self.record, self.stats))
        put('previous', self.reads[rows] > 1, lambda at, r: self._record_token(r, self.previous, self.prev_stats))
        put('hypothesis', self.zset[rows], lambda at, r: decide.hypothesis(torch.cat(
            (rms(self.z[r]), rms(self.d[r]), rms(self.z[r] - self.zb[r])), 1)))
        for k in range(OPERANDS):
            put(f'operand{k}', self.nslot[rows] > k, lambda at, r, k=k: decide.operand(torch.cat(
                (decide.byte(emb, self.slots[r, k, 0]), decide.byte(emb, self.slots[r, k, 1]),
                 torch.ones(len(r), 1)), 1)))
        put('resources', every, lambda at, r: si.resources(self._resources(r)))
        put('relations', every, lambda at, r: si.relations(self._relations(r)))
        return out, valid

    def _record_token(self, rows, record, stats) -> torch.Tensor:
        bank = self.banks['observe']
        return bank.record(torch.cat((bank.byte(self.emb, record[rows, 24:32]).flatten(1), stats[rows]), 1))

    def _resources(self, rows) -> torch.Tensor:
        cfg, si = self.cfg, self.banks['si']
        code = si.count_code(self.reads[rows].clamp_max(cfg.max_reads))
        similarity = torch.einsum('mb,mkb->mk', code, si.byte(self.emb, self.window[rows]))
        reads, nslot = self.reads[rows], self.nslot[rows]
        out = torch.cat((similarity, torch.stack((reads / 16, self.refines[rows] / 16, self.revisions[rows] / 2), 1),
                         F.one_hot(nslot.clamp_max(4), 5).float(),
                         torch.stack((self.recalls[rows] / 2, self.written[rows].float(), self.seen[rows].float(),
                                      self.has[rows].float()), 1),
                         self.legal(rows).float(), (self.events[rows] / self.max_events)[:, None],
                         F.one_hot(reads.clamp_max(5), 6).float()), 1)
        assert out.shape[1] == RESOURCES
        return out

    def _relations(self, rows) -> torch.Tensor:
        """Exact byte identities between publications (computed by code, identity-free)."""
        w = self.window[rows]
        v = self.record[rows, 24:32] * self.has[rows, None]
        p = self.previous[rows, 24:32] * self.prev_has[rows, None]
        s = self.slots[rows]
        r = self.recall[rows] * self.present[rows]
        c = self.commit[rows] * self.commit_read[rows]

        def eq(a, b):
            return (a == b) & (a > 0)
        features = [eq(w[:, i], v[:, 1]) for i in range(4)] + [
            eq(w[:, 3], v[:, 0]), eq(w[:, 2], v[:, 0]), eq(v[:, 1], p[:, 1]), eq(v[:, 0], p[:, 0]),
            eq(s[:, 0, 1], v[:, 1]), eq(s[:, 0, 1], s[:, 1, 1]), eq(s[:, 1, 1], s[:, 2, 1]),
            eq(r, w[:, 3]), eq(r, v[:, 1]), eq(c, v[:, 1]), eq(w[:, 3], w[:, 2]), eq(w[:, 2], w[:, 1]),
            eq(v[:, 1], v[:, 2]), eq(v[:, 0], s[:, 0, 0])]
        out = torch.stack(features, 1).float()
        if 'identity' in self.ablate:
            out = torch.zeros_like(out)
        assert out.shape[1] == RELATIONS
        return out

    # ------------------------------------------------------------------ operands
    def candidates(self, rows: torch.Tensor) -> tuple:
        """``(content [m, C, 8], mask)``: the visible 8-byte segments a key or an answer may be gathered from."""
        m = len(rows)
        window = self.window[rows]

        def zero(k):
            return torch.zeros(m, k, dtype=torch.long)
        record = self.record[rows, 24:32] * self.has[rows, None]
        previous = self.previous[rows, 24:32] * self.prev_has[rows, None]
        slots = self.slots[rows]
        recall = (self.recall[rows] * self.present[rows])[:, None, None].expand(-1, 1, 8)
        commit = (self.commit[rows] * self.commit_read[rows])[:, None, None].expand(-1, 1, 8)
        parts = [window[:, :, None].expand(-1, -1, 8),
                 torch.cat((window[:, 2:], zero(6)), 1)[:, None],
                 torch.cat((window[:, 1:], zero(5)), 1)[:, None],
                 recall, commit,
                 record[:, :, None].expand(-1, -1, 8),
                 torch.cat((record[:, 1:], zero(1)), 1)[:, None],
                 previous[:, :2, None].expand(-1, -1, 8),
                 slots[:, :, :1].expand(-1, -1, 8),
                 torch.cat((slots[:, :, 1:], torch.zeros(m, OPERANDS, 1, dtype=torch.long)), 2),
                 self.direct[rows][:, None, None].expand(-1, 1, 8)]
        content = torch.cat(parts, 1)
        assert content.shape[1] == C
        return content, content.any(-1)

    def observe_candidates(self, rows: torch.Tensor) -> tuple:
        """Candidates a HARP key may be composed from: every visible segment except the direct path's proposal."""
        content, mask = self.candidates(rows)
        mask = mask.clone()
        mask[:, DIRECT] = False
        return content, mask

    def features(self, rows, content, mask) -> torch.Tensor:
        """Exact identity features of every candidate (no byte content), for the pointer keys."""
        first = content[:, :, 0]
        w = self.window[rows]

        def eq(b):
            return (first == b[:, None]) & (first > 0)

        def anywhere(b):
            return (first[:, :, None] == b[:, None, :]).any(-1) & (first > 0)
        occupied = torch.arange(OPERANDS)[None] < self.nslot[rows, None]
        out = torch.stack((mask, eq(w[:, 3]), eq(w[:, 2]), eq(self.recall[rows] * self.present[rows]),
                           eq(self.commit[rows] * self.commit_read[rows]), anywhere(self.history[rows, :, 0]),
                           eq(self.record[rows, 24] * self.has[rows]), anywhere(self.slots[rows, :, 1] * occupied)),
                          -1).float()
        if 'identity' in self.ablate:
            out = torch.cat((out[..., :1], torch.zeros_like(out[..., 1:])), -1)
        return out

    def _keys(self, bank, rows, content, mask) -> torch.Tensor:
        return bank.keys[None] + bank.phi(self.features(rows, content, mask))

    # ------------------------------------------------------------------ operations
    def _observe(self, rows, u, targets, forced, losses):
        self._query(rows, self._compose(rows, u, targets, forced, losses), targets, losses)

    def _compose(self, rows, u, targets, forced, losses) -> torch.Tensor:
        bank, m = self.banks['observe'], len(rows)
        content, mask = self.observe_candidates(rows)
        query = bank.query(u).view(m, 2, -1)
        pointer = torch.einsum('mik,mck->mic', query, self._keys(bank, rows, content, mask))
        pointer = pointer.masked_fill(~mask[:, None], -1e9)
        segments = torch.cat((pointer, bank.literal(u).view(m, 2, 256).to(pointer.dtype)), -1)
        picked = segments.argmax(-1)
        if targets is not None:
            match, label = targets
            valid, available = segment_targets(content, mask, label['key'])
            chosen = match & available
            if losses is not None and chosen.any():
                flat = segments[chosen].reshape(-1, segments.shape[-1])
                losses.add('operand', set_ce(flat, valid[chosen].reshape(-1, segments.shape[-1])),
                           torch.arange(2).repeat(int(chosen.sum())), rows=rows[chosen].repeat_interleave(2))
            picked = self._supply('observe', rows, picked, valid.float().argmax(-1), (forced & chosen)[:, None],
                                  match=match, available=available, content=content)
        key = segment_content(content, picked)
        if 'identity_perm' in self.ablate and m > 1:
            key = key.roll(1, 0)
        key = self._native_key(rows, key, targets)
        if targets is not None:
            self.arg_right[rows] = torch.where(match, (key == label['key']).all(-1), True)
        return key

    def _query(self, rows, key, targets, losses) -> None:
        bank, m = self.banks['observe'], len(rows)
        query_keys = harp.query_keys(self.tower, self.namespace, key)
        page, top, margin, found = harp.rank(self.tables, query_keys, self.table[rows], key)
        record = harp.records(self.tables, self.table[rows], page, found)
        if 'harp' in self.ablate:
            record, found = record * 0, found & False
        if 'harp_perm' in self.ablate and m > 1:
            record, found, margin, top = (v.roll(1, 0) for v in (record, found, margin, top))
        record, found = self._native_result(rows, key, record, found, targets)
        matched = found & (record[:, 8:24] == key).all(-1)
        self.previous[rows], self.prev_stats[rows] = self.record[rows], self.stats[rows]
        self.prev_has[rows] = self.has[rows]
        self.record[rows], self.has[rows] = record, found
        self.stats[rows] = torch.stack((found.float(), matched.float(), margin.float(), top.float()), 1)
        k = self.reads[rows]
        self.seen[rows] = (self.history[rows] == key[:, None]).all(-1).any(-1)
        self.history[rows, k] = key
        self.keys_log[rows, k] = key
        self.reads[rows] = k + 1
        status = bank.status(self._record_token(rows, self.record, self.stats))
        truth = torch.where(matched, page_status(record[:, 24]), torch.full((m,), MISSING))
        self.status_pred[rows, k] = status.argmax(-1)
        self.status_gold[rows, k] = truth
        if losses is not None:
            losses.add('status', F.cross_entropy(status, truth, reduction='none'), truth, rows=rows)
        self.calls['harp'] += m

    def _sources(self, rows, source) -> tuple:
        """ERSA identity and constant column of key source ``source`` (the bank's own contract)."""
        w = self.window[rows]
        none = torch.full((len(rows),), -1)
        ids = torch.stack((w[:, 3], w[:, 2], w[:, 1], none, none), 1).gather(1, source.clamp_max(4)[:, None])[:, 0]
        return ids, torch.where((source >= 3) & (source < COMMIT_SOURCE), source - 3, -1)

    def _write(self, rows, u, targets, forced, losses):
        bank = self.banks['orient']
        key_logits, value_logits = bank.key(u), bank.value(u)
        key, value = self._pick(rows, key_logits), self._pick(rows, value_logits)
        if targets is not None:
            match, label = targets
            if losses is not None and match.any():
                losses.add('orient_key', F.cross_entropy(key_logits[match], label['key_src'][match], reduction='none'),
                           rows=rows[match])
                losses.add('orient_value', F.cross_entropy(value_logits[match], label['value_src'][match],
                                                           reduction='none'), rows=rows[match])
            force = forced & match
            key = self._supply('write_key', rows, key, label['key_src'], force, match=match)
            value = self._supply('write_value', rows, value, label['value_src'], force, match=match)
            self.arg_right[rows] = torch.where(match, (key == label['key_src']) & (value == label['value_src']), True)
        ids, const = self._sources(rows, key)
        w = self.window[rows]
        byte = torch.where(value == 1, w[:, 2], w[:, 3])
        retrieved = value == 2                               # the record observed in this transaction
        byte = torch.where(retrieved, self.record[rows, 24] * self.has[rows], byte)
        self.written[rows] = True
        self.write[rows] = ~(retrieved & ~self.has[rows])    # nothing retrieved: nothing written
        self.write_id[rows], self.write_const[rows], self.value_byte[rows] = ids, const, byte

    def _erase(self, rows, u, targets, forced, losses):
        logits = self.banks['orient'].key(u)
        key = self._pick(rows, logits)
        if targets is not None:
            match, label = targets
            if losses is not None and match.any():
                losses.add('orient_key', F.cross_entropy(logits[match], label['key_src'][match], reduction='none'),
                           rows=rows[match])
            key = self._supply('erase_key', rows, key, label['key_src'], forced & match, match=match)
            self.arg_right[rows] = torch.where(match, key == label['key_src'], True)
        self.written[rows] = True
        self.erase[rows] = True
        self.write_id[rows], self.write_const[rows] = self._sources(rows, key)

    def _recall(self, rows, u, targets, forced, losses):
        logits = self.banks['orient'].read(u)
        source = self._pick(rows, logits)
        if targets is not None:
            match, label = targets
            if losses is not None and match.any():
                losses.add('orient_read', F.cross_entropy(logits[match], label['read_src'][match], reduction='none'),
                           rows=rows[match])
            source = self._supply('recall', rows, source, label['read_src'], forced & match, match=match)
            self.arg_right[rows] = torch.where(match, source == label['read_src'], True)
        self.read_src[rows] = source
        self.blocked[rows] = True
        self.recalls[rows] += 1

    def _bind(self, rows, u, targets, forced, losses):
        value = self._publication(rows, self.record[rows, 24:32], targets)
        self.slots[rows, self.nslot[rows]] = 0 if 'slots' in self.ablate else value
        self.nslot[rows] += 1

    def _apra(self, rows, u, recursive: bool):
        bank, h0 = self.banks['decide'], self.h0[rows]
        held = self.zset[rows]
        z = self.z[rows]
        if (~held).any():
            start = torch.zeros_like(h0)
            start[~held] = neutral_state(self.tower.core, h0[~held])
            z = torch.where(held[:, None], z, start)
        record = bank.record(torch.cat((bank.byte(self.emb, self.record[rows, 24:32]).flatten(1),
                                        self.stats[rows, :2]), 1))
        joint = torch.cat((record, u), 1)
        evidence = bank.evidence(joint)
        gates = torch.sigmoid(bank.gates(torch.cat((joint, bank.z(rms(z))), 1)) + torch.tensor([0.0, 2.0]))
        h_in = z if recursive else h0 + gates[:, :1] * (z - h0)
        if 'apra' in self.ablate:
            new = z
        else:
            native = refine_state(self.tower.core, h_in, faculties.capped(evidence, h_in, self.evidence_cap))
            new = z + gates[:, 1:] * (native - z)
            self.calls['apra'] += len(rows)
            if 'apra_perm' in self.ablate and len(rows) > 1:
                new = new.roll(1, 0)
        self.zb = self.zb.index_copy(0, rows, z)
        self.z = self.z.index_copy(0, rows, new)
        self.d = self.d.index_copy(0, rows, new - z)
        self.zset[rows] = True

    def _refine(self, rows, u, targets, forced, losses):
        self._apra(rows, u, recursive=False)
        self.refines[rows] += 1

    def _revise(self, rows, u, targets, forced, losses):
        if 'revise' not in self.ablate:
            self._apra(rows, u, recursive=True)
        self.revisions[rows] += 1

    def _compute(self, rows, u) -> torch.Tensor:
        bank, emb, m = self.banks['act'], self.emb, len(rows)
        slots = self.slots[rows]
        occupied = (torch.arange(OPERANDS)[None] < self.nslot[rows, None]).float()
        first = bank.byte(emb, slots[:, :, 0]) * occupied[..., None]
        second = bank.byte(emb, slots[:, :, 1]) * occupied[..., None]
        pairs = []
        for i in range(OPERANDS):
            for j in range(i + 1, OPERANDS):
                both = occupied[:, i] * occupied[:, j]
                pairs += [(slots[:, i, 0] == slots[:, j, 0]).float() * both,
                          (slots[:, i, 1] == slots[:, j, 1]).float() * both]
        window = self.window[rows]
        matches = ((window[:, :, None] == slots[:, None, :, 1]) & (window[:, :, None] > 0)).float()
        z = bank.z(rms(self.z[rows])) * self.zset[rows, None]
        inputs = torch.cat((first.flatten(1), second.flatten(1), occupied, torch.stack(pairs, 1),
                            bank.byte(emb, window).flatten(1), (matches * occupied[:, None]).flatten(1), z,
                            bank.h(rms(self.h0[rows])), u, self._relations(rows)), 1)
        return bank.compute(inputs)

    def _act(self, rows, u, targets, forced, losses):
        bank, emb, m = self.banks['act'], self.emb, len(rows)
        content, mask = self.candidates(rows)
        point = torch.einsum('mk,mck->mc', bank.query(u), self._keys(bank, rows, content, mask))
        point = torch.cat((point.masked_fill(~mask, -1e9), bank.computed(u).to(point.dtype)), 1)
        computed = self._compute(rows, u)
        picked = point.argmax(-1)
        keep = bank.retain(u)[:, 0]
        retain = keep > 0
        scored = follow = torch.zeros(m, dtype=torch.bool)
        if targets is not None:
            match, label = targets
            y, must = label['y'], label['compute']
            scored = match & label['scored']
            copies = (content[:, :, 0] == y[:, None]) & mask & ~must[:, None]
            copies[:, DIRECT] &= ~label['question']              # a question is never taught to copy the direct path
            follow = ~label['question'] & mask[:, DIRECT]        # a direct position: the selected path's byte
            copies[follow] = F.one_hot(torch.full((int(follow.sum()),), DIRECT), C).bool()
            valid = torch.cat((copies, (must | ~copies.any(-1))[:, None]), 1)
            if losses is not None:
                if scored.any():
                    losses.add('output', set_ce(point[scored], valid[scored]),
                               (~copies.any(-1))[scored].long() + 2 * label['question'][scored].long(), rows=rows[scored])
                    own = scored & ~copies.any(-1)
                    if own.any():                      # the compute head learns whatever the router picks
                        losses.add('compute', F.cross_entropy(self.tower.act(rms(computed[own])) * ANSWER_SCALE,
                                                              y[own], reduction='none'),
                                   label['question'][own].long(), rows=rows[own])
                if match.any():
                    losses.add('retain', F.binary_cross_entropy_with_logits(
                        keep[match], label['retain'][match].float(), reduction='none'),
                        label['retain'][match].long(), rows=rows[match])
            if 'free_output' not in self.ablate:
                picked = self._supply('output', rows, picked, valid.float().argmax(-1), forced & scored, match=scored)
            retain = self._supply('retain', rows, retain, label['retain'], forced & match, match=match)
            self.arg_right[rows] = torch.where(scored, valid.gather(1, picked[:, None])[:, 0], True)
        gathered = content.roll(1, 0) if 'identity_perm' in self.ablate and m > 1 else content
        latents = torch.cat((rms(emb[gathered[:, :, 0]]), rms(computed)[:, None]), 1)
        latent = latents.gather(1, picked[:, None, None].expand(-1, 1, latents.shape[-1]))[:, 0]
        if losses is not None:
            soft = torch.einsum('mc,mcd->md', F.softmax(point.to(latents.dtype), -1), latents)
            latent = latent + (soft - soft.detach())          # the forward value is exactly the served one
        out = self.tower.act(latent)
        if losses is not None and scored.any():
            label = targets[1]
            judged = scored & ~follow                            # direct positions imitate the path, not the label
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

    def _miss(self, rows, u, targets, forced, losses):
        self.done[rows] = True
        self.outcome[rows] = UNRESOLVED

    # ------------------------------------------------------------------ session memory
    def resolve(self) -> bool:
        """Serve suspended recalls. ERSA reads need every write (known once nothing is ready); a commitment read
        needs every earlier transaction of its row. Each row's earliest unfinished transaction is servable."""
        if not self.blocked.any():
            return False
        self._build()
        rows = self.blocked.nonzero()[:, 0]
        source = self.read_src[rows]
        plain = rows[source != COMMIT_SOURCE]
        served = False
        if len(plain):
            self._read(plain, self.read_src[plain])
            served = True
        for i in rows[source == COMMIT_SOURCE].tolist():
            row, t = divmod(i, self.T)
            if bool(self.done[row * self.T:i].all()):
                at = torch.tensor([i])
                self.commit[i] = self._recall_result(at, torch.tensor([self._register(row, t)]),
                                                     torch.ones(1, dtype=torch.bool))[0]
                self.commit_read[i] = True
                self.blocked[i] = False
                served = True
        return served

    def _register(self, row: int, t: int) -> int:
        """The last retained commitment before position ``t`` of ``row``."""
        at = (self.retain[row * self.T:row * self.T + t] & (self.answer[row * self.T:row * self.T + t] >= 0))
        if 'commit' in self.ablate:
            return 0
        kept = at.nonzero()[:, 0]
        return int(self.answer[row * self.T + int(kept[-1])]) if len(kept) else int(self.commit0[row])

    def _build(self) -> None:
        """Apply every write in position order, keeping the bank state after each position."""
        if self.built:
            return
        B, T = self.B, self.T
        shape = lambda v: v.view(B, T)                                                        # noqa: E731
        write, erase = shape(self.write), shape(self.erase)
        ids, const, value = shape(self.write_id), shape(self.write_const), shape(self.value_byte)
        none = torch.full((B,), -1)
        states, tags = [], []
        for t in range(T):
            self.memory.step(ids[:, t], const[:, t], write[:, t], erase[:, t], self.emb[value[:, t]].float(), none,
                             none)
            states.append(self.memory.state.clone())
            tags.append(self.memory.tags.clone())
        self.snap_state, self.snap_tags = torch.stack(states, 1), torch.stack(tags, 1)
        self.built = True
        self.calls['ersa_write'] += int(write.sum() + erase.sum())

    def _read(self, rows, source) -> None:
        ids, const = self._sources(rows, source)
        row, t = rows // self.T, rows % self.T
        match = self.snap_tags[row, t] == ids[:, None]
        found = match.any(-1) & (ids >= 0)
        column = torch.where(const >= 0, const, torch.where(found, ersa.CONSTANTS + match.float().argmax(-1), -1))
        query = ersa.one_hot(column)[:, None, :].expand(-1, ersa.HEADS, -1)
        read = ersa.read_cells(self.snap_state[row, t], query).reshape(len(rows), -1) / ersa.GAIN
        byte, present = ersa.recalled_byte(read, self.emb.float())
        if 'ersa' in self.ablate:
            byte, present = byte * 0, present & False
        if 'ersa_perm' in self.ablate and len(rows) > 1:
            byte, present = byte.roll(1, 0), present.roll(1, 0)
        byte, present = self._recall_result(rows, byte, present)
        self.recall[rows], self.present[rows] = byte, present
        self.blocked[rows] = False
        self.calls['ersa_read'] += len(rows)

    def close(self) -> None:
        if not self.built and (self.session or self.write.any() or self.erase.any()):
            self._build()                                     # a session's bank advances every position
        for row in range(self.B):
            self.commit_after[row] = self._register(row, self.T)
