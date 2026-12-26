"""The R15 executor vectorized over every position of an episode batch, with hard decisions.

Same transitions (``core``) and the same legality, budgets and order as the live executor (``executor``);
``Options`` adds frozen-weight interventions and clearly labelled oracle/supplied diagnostics, none of which
exist in serving. Every position is an action, as when serving.
"""
from __future__ import annotations

import dataclasses

import torch

from ..relational import faculties as ops
from ..relational import memory_forward as mf
from ..relational.memory import orient as partition_orient
from ..relational.memory_control import KEY_SOURCES, VALUE_SOURCES
from . import core, data
from .adapters import NEXT, SOURCES
from .train import score_stats, tables_of

FINISH, CONTINUE, REFINE, REVISE, UNRESOLVED = range(5)
DIRECT, LOCAL, RECALL, RECALLED, IDLE = range(5)
assert NEXT == ('finish', 'next', 'refine_local', 'revise', 'unresolved')
assert SOURCES == ('direct', 'local_query', 'recall', 'recalled_query', 'idle')
RUNNING, RESOLVED, UNRESOLVED_OP, EXHAUSTED, INVALID = -1, 0, 1, 2, 3
MAX_PATH = data.MAX_PATH


@dataclasses.dataclass(frozen=True)
class Options:
    max_reads: int = 16
    max_local: int = 2
    max_revisions: int = 2
    max_events: int = 64
    bridge: str = 'learned'              # learned | identity | permuted
    address: str = 'bridge'              # bridge | hypothesis (the next query is z itself)
    final_recall: bool = False           # the memory read reaches only Act (as in R14)
    no_memory: bool = False
    no_feedback: bool = False            # a revision applies a zero delta
    early_stop: bool = True              # False: finish is illegal before the cap
    local_only: bool = False             # no resident queries
    no_apra: bool = False                # z stays neutral; reads still happen
    no_resident: bool = False            # reads return nothing
    fixed_depth: int | None = None       # continue to exactly this many reads, then finish
    supplied_count: bool = False         # labelled control: continue to the gold depth, then finish
    supplied_start: bool = False         # labelled control: the first read picks the gold page
    oracle: frozenset = frozenset()      # diagnostics: source, start, pages, stop, memory
    random_ops: tuple | None = None      # rate-matched random next operations (five probabilities)
    direct_copy: bool = False            # later reads pick the page keyed by the last value byte
    seed: int = 0


def options(**kw) -> Options:
    if 'oracle' in kw:
        kw['oracle'] = frozenset(kw['oracle'])
    return Options(**kw)


def _gold_props(ep, like: torch.Tensor) -> mf.Proposals:
    a = ep.ops
    one = lambda i, n: torch.nn.functional.one_hot(i, n).to(like.dtype)          # noqa: E731
    read = a['read'].to(like.dtype)
    # A recalled value is copied out only where the position may be answered from it; a value recalled to form a
    # query is not the answer. The same rule supervises the copy gate in training.
    copy = (a['read'] & ((ep.source & data.RECALL) > 0)).to(like.dtype)
    return mf.Proposals(a['write'].to(like.dtype), a['erase'].to(like.dtype), read, copy,
                        one(a['key'], len(KEY_SOURCES)), one(a['read_key'], len(KEY_SOURCES)),
                        one(a['value'], len(VALUE_SOURCES)), None, None, {})


@torch.no_grad()
def run(tower, ep, opt: Options = Options()) -> dict:
    sub = tower.relational
    cfg, config, ctl = sub.config, sub.config.memory, sub.control
    base_mode = ctl.config.base
    B, T = ep.x.shape
    N = B * T
    tables = tables_of(tower, ep)
    table = tables.index.reshape(N)
    gold = ep.path.reshape(N, -1)
    depth = ep.depth.reshape(N)
    gold_status = ep.status.reshape(N)
    revision_at = ep.revision.reshape(N)
    gen = torch.Generator().manual_seed(opt.seed)
    permutation = torch.randperm(ctl.config.address, generator=torch.Generator().manual_seed(opt.seed + 17))
    h, geometry, _ = partition_orient(tower, ep.x, ep.signal)
    flat_h = h.reshape(N, -1)
    emb = tower.core.backbone.embed(ep.x)
    embed = tower.core.backbone.embed.weight

    # ---------------------------------------------------------------- ingestion: memory control
    a_local = core.local_address(tower, flat_h)
    s0 = tables.scores(tower, core.query(tower, a_local), table)
    if opt.no_resident:
        s0 = torch.full_like(s0, float('-inf'))
    has0 = torch.isfinite(s0).any(-1) & (a_local.abs().sum(-1) > 0)
    pick0 = torch.where(has0, s0.argmax(-1), 0)
    value0 = embed[tables.value_bytes[table].gather(1, pick0[:, None])[:, 0]] * has0[:, None]
    out = sub.memory(sub.faculties['orient'], h, emb, mf.shift(emb, 1))
    props = (_gold_props(ep, emb) if 'memory' in opt.oracle
             else mf.proposals(config, sub.memory, out, 'hard', None, 0.0, 1.0, (B, T), None, None))
    keys = mf.key_table(config, sub.memory, ep.x, emb, h)
    values, present = mf.value_table(tower, config, ep.x, emb,
                                     (value0.reshape(B, T, -1), has0.to(emb.dtype).reshape(B, T)))
    chosen = mf.selected(props, keys, values, present)
    reads_cells, _ = mf.recurrence(chosen, exact=True)
    estimate = reads_cells.flatten(-2) / config.value_gain
    message, copy_gate, direction = mf.readout(sub.memory, estimate, props.read, props.copy)
    read_gate = props.read
    if opt.no_memory:
        message, copy_gate, read_gate = torch.zeros_like(message), torch.zeros_like(copy_gate), \
            torch.zeros_like(read_gate)
    mem_msg = message.reshape(N, -1)
    storage_read = (props.write * props.write_value[..., VALUE_SOURCES.index('retrieved')]).reshape(N) > 0

    # ---------------------------------------------------------------- orient
    orient_mem = torch.zeros_like(mem_msg) if opt.final_recall else mem_msg
    hidden = opt.final_recall or opt.no_memory
    found_mem = (estimate.reshape(N, -1).abs().sum(-1) > 0) & (not opt.no_memory)
    obs0 = core.facts(N, flat_h, read_present=0.0 if hidden else read_gate.reshape(N),
                      found=0.0 if hidden else found_mem)
    oriented = core.orient_decide(tower, flat_h, orient_mem, obs0)

    def legal_sources(a_mem, rows_local):
        legal = torch.ones(len(a_mem), 5, dtype=torch.bool)
        legal[:, IDLE] = False
        legal[:, RECALLED] = a_mem.abs().sum(-1) > 0
        legal[:, LOCAL] = rows_local.abs().sum(-1) > 0
        if opt.local_only:
            legal[:, [LOCAL, RECALLED]] = False
        return legal

    def choose(logits, legal):
        masked = logits.masked_fill(~legal, float('-inf'))
        return torch.where(legal.any(-1), masked.argmax(-1), DIRECT)

    legal = legal_sources(oriented['a_mem'], oriented['a_local'])
    if 'source' in opt.oracle:
        allowed = torch.stack([(ep.source.reshape(N) & bit) > 0 for bit in (1, 2, 4, 8, 16)], -1)
        both = legal & allowed
        legal = torch.where(both.any(-1, keepdim=True), both, legal)
    source = choose(oriented['source'], legal)

    query_rows = ((source == LOCAL) | (source == RECALLED)).nonzero()[:, 0]
    n = len(query_rows)
    status = torch.full((N,), RESOLVED)
    reads = torch.zeros(N, dtype=torch.long)
    path = torch.full((N, MAX_PATH), -1)
    events = torch.zeros(N, dtype=torch.long)
    ops_log = torch.full((N, opt.max_events), -1)
    first_code = torch.zeros(N, flat_h.shape[-1])
    neutral_all = ops.neutral(tower, flat_h)
    z_final = neutral_all.clone()
    obs_final = torch.zeros(N, len(core.facts(1, flat_h[:1])[0]))
    correct_final = torch.zeros(N, cfg.width)

    if n:
        rows = query_rows
        h0 = flat_h[rows].clone()
        z = core.initial_state(tower, base_mode, h0, neutral_all[rows]).clone()
        u = core.query(tower, torch.where((source[rows] == LOCAL)[:, None], oriented['a_local'][rows],
                                          oriented['a_mem'][rows])).clone()
        a = torch.where((source[rows] == LOCAL)[:, None], oriented['a_local'][rows], oriented['a_mem'][rows]).clone()
        running = torch.ones(n, dtype=torch.bool)
        need_read = torch.ones(n, dtype=torch.bool)
        transitions = torch.zeros(n, dtype=torch.long)
        local_used = torch.zeros(n, dtype=torch.long)
        revisions = torch.zeros(n, dtype=torch.long)
        e_cur = torch.zeros_like(h0)
        stats = torch.zeros(n, 4)                      # found, tie, top, margin of the last read
        value_byte = torch.zeros(n, dtype=torch.long)
        delta = torch.zeros(n)
        d_cur = torch.zeros_like(h0)
        z_new = z.clone()

        def finish(sel, code, zz, obs, correct):
            g = rows[sel]
            status[g] = code
            z_final[g], obs_final[g], correct_final[g] = zz, obs, correct

        while bool(running.any()):
            # ------------------------------------------------------ resident reads
            todo = (running & need_read).nonzero()[:, 0]
            if len(todo):
                g = rows[todo]
                exhausted = reads[g] >= opt.max_reads
                invalid = ~exhausted & (u[todo].abs().sum(-1) == 0)
                for mask_, code in ((exhausted, EXHAUSTED), (invalid, INVALID)):
                    if mask_.any():
                        sel = todo[mask_]
                        finish(sel, code, z_new[sel] if code == EXHAUSTED else z[sel], obs_final[rows[sel]],
                               correct_final[rows[sel]])
                        running[sel] = False
                todo = todo[~(exhausted | invalid)]
            if len(todo):
                g = rows[todo]
                s = tables.scores(tower, u[todo], table[g])
                if opt.no_resident:
                    s = torch.full_like(s, float('-inf'))
                top, margin, has = score_stats(s)
                pick = torch.where(has, s.argmax(-1), -1)
                k = reads[g]
                wanted = gold[g].gather(1, k.clamp(max=MAX_PATH - 1)[:, None])[:, 0]
                use = torch.zeros(len(todo), dtype=torch.bool)
                if 'pages' in opt.oracle:
                    use |= wanted >= 0
                if 'start' in opt.oracle or opt.supplied_start:
                    use |= (wanted >= 0) & (k == 0)
                pick = torch.where(use, wanted, pick)
                if opt.direct_copy:
                    later = k > 0
                    if later.any():
                        keyed = (tables.pages[table[g], :, 8] == value_byte[todo][:, None]) & tables.mask[table[g]]
                        exact = torch.where(keyed.any(-1), keyed.float().argmax(-1), -1)
                        pick = torch.where(later, exact, pick)
                has = pick >= 0
                reads[g] += 1
                path[g, k.clamp(max=MAX_PATH - 1)] = pick
                code = tables.fields[table[g]].gather(
                    1, pick.clamp_min(0)[:, None, None].expand(-1, 1, 128))[:, 0] * has[:, None]
                value_byte[todo] = tables.value_bytes[table[g]].gather(1, pick.clamp_min(0)[:, None])[:, 0] * has
                first = k == 0
                first_code[g[first]] = code[first]
                e = core.evidence(tower, code, h0[todo])
                e_cur[todo] = e
                if opt.no_apra:
                    zz, d = ops.neutral(tower, h0[todo]), torch.zeros_like(e)
                else:
                    zz, d = core.refine(tower, base_mode, h0[todo], z[todo], e)
                delta[todo] = ((zz - z[todo]).pow(2).mean(-1)
                               / h0[todo].pow(2).mean(-1).clamp_min(1e-12)).sqrt()
                z_new[todo], d_cur[todo] = zz, d
                stats[todo] = torch.stack((has.float(), (margin < 1e-6).float(), top, margin), -1)
                need_read[todo] = False
            # ------------------------------------------------------ decisions
            sel = (running & ~need_read).nonzero()[:, 0]
            if not len(sel):
                continue
            g = rows[sel]
            obs = core.facts(len(sel), h0, read_present=1.0, found=stats[sel, 0], tie=stats[sel, 1],
                             top_score=stats[sel, 2], margin=stats[sel, 3], delta_rms=delta[sel],
                             reads_done=reads[g].float())
            value = embed[value_byte[sel]]
            dec = core.decide(tower, h0[sel], z_new[sel], d_cur[sel], a[sel], obs, value)
            legal = torch.ones(len(sel), 5, dtype=torch.bool)
            legal[:, CONTINUE] = (reads[g] < opt.max_reads) & (transitions[sel] < opt.max_reads - 1)
            legal[:, REFINE] = (local_used[sel] < opt.max_local) & (not opt.no_apra)
            legal[:, REVISE] = revisions[sel] < opt.max_revisions
            if not opt.early_stop:
                legal[:, FINISH] = reads[g] >= opt.max_reads
                legal[:, UNRESOLVED] = reads[g] >= opt.max_reads
            logits = dec['next']
            if opt.random_ops is not None:
                p = torch.tensor(opt.random_ops).expand(len(sel), 5) * legal
                p = torch.where(p.sum(-1, keepdim=True) > 0, p, legal.float())
                op = torch.multinomial(p, 1, generator=gen)[:, 0]
            else:
                op = torch.where(legal.any(-1), logits.masked_fill(~legal, float('-inf')).argmax(-1), UNRESOLVED)
            target = None
            if opt.fixed_depth is not None:
                target = torch.full_like(g, opt.fixed_depth)
            if opt.supplied_count or 'stop' in opt.oracle:
                target = depth[g]
            if target is not None:
                stop_op = torch.where((gold_status[g] == 1) & bool('stop' in opt.oracle), UNRESOLVED, FINISH)
                go_op = torch.where(('stop' in opt.oracle) & (revision_at[g] == reads[g]) & (revision_at[g] > 0),
                                    REVISE, CONTINUE)
                op = torch.where((reads[g] < target) & legal[:, CONTINUE], go_op, stop_op)
            events[g] += 1
            over = (events[g] >= opt.max_events) & (op != FINISH) & (op != UNRESOLVED)
            ops_log[g, (events[g] - 1).clamp(max=opt.max_events - 1)] = op
            if over.any():
                s_ = sel[over]
                finish(s_, EXHAUSTED, z_new[s_], obs[over], dec['correct'][over])
                running[s_] = False
            for code, outcome in ((FINISH, RESOLVED), (UNRESOLVED, UNRESOLVED_OP)):
                take = (op == code) & ~over
                if take.any():
                    s_ = sel[take]
                    finish(s_, outcome, z_new[s_], obs[take], dec['correct'][take])
                    running[s_] = False
            # keep the latest observation for bounded fallbacks
            keep = (op != FINISH) & (op != UNRESOLVED) & ~over
            obs_final[g[keep]], correct_final[g[keep]] = obs[keep], dec['correct'][keep]
            take = (op == CONTINUE) & ~over
            if take.any():
                s_ = sel[take]
                nxt = dec['a_next'][take]
                if opt.bridge == 'identity':
                    nxt = core.unit(dec['source'][take])
                elif opt.bridge == 'permuted':
                    nxt = nxt[:, permutation]
                a[s_] = nxt
                u[s_] = core.query(tower, nxt)
                if opt.address == 'hypothesis':
                    u[s_] = z_new[s_]
                transitions[s_] += 1
                z[s_] = z_new[s_]
                need_read[s_] = True
            take = (op == REFINE) & ~over
            if take.any():
                s_ = sel[take]
                zz, d = ops.refine(tower, z_new[s_], e_cur[s_])
                delta[s_] = ((zz - z_new[s_]).pow(2).mean(-1) / h0[s_].pow(2).mean(-1).clamp_min(1e-12)).sqrt()
                z[s_] = z_new[s_]
                z_new[s_], d_cur[s_] = zz, d
                local_used[s_] += 1
            take = (op == REVISE) & ~over
            if take.any():
                s_ = sel[take]
                gg = rows[s_]
                revisions[s_] += 1
                h1 = h0[s_] if opt.no_feedback else core.revise(tower, h0[s_], a[s_])
                again = core.orient_decide(tower, h1, orient_mem[gg], core.facts(len(s_), h1, revised=1.0,
                                                                                 reads_done=reads[gg].float()))
                legal2 = legal_sources(again['a_mem'], again['a_local'])
                if 'source' in opt.oracle:
                    legal2[:, [DIRECT, RECALL, RECALLED]] = False
                src = choose(again['source'], legal2)
                h0[s_] = h1
                nz = ops.neutral(tower, h1)
                z[s_] = core.initial_state(tower, base_mode, h1, nz)
                z_new[s_] = z[s_]
                direct = (src == DIRECT) | (src == RECALL)
                if direct.any():
                    d_ = s_[direct]
                    finish(d_, RESOLVED, nz[direct], torch.zeros(len(d_), obs_final.shape[1]),
                           torch.zeros(len(d_), cfg.width))
                    running[d_] = False
                go = ~direct
                if go.any():
                    g_ = s_[go]
                    a[g_] = torch.where((src[go] == LOCAL)[:, None], again['a_local'][go], again['a_mem'][go])
                    u[g_] = core.query(tower, a[g_])
                    need_read[g_] = True

    # ---------------------------------------------------------------- publications (R13 register)
    published = sub.emit_many(('orient.publish', 'orient.publish.gate'), h=h)
    evidence_pub = sub.emit_many(('observe.publish', 'observe.publish.gate'), code=first_code.reshape(B, T, -1), h=h)
    g_o = (published['orient.publish.gate'][..., 0] > 0).to(h.dtype)
    g_e = (evidence_pub['observe.publish.gate'][..., 0] > 0).to(h.dtype) * (reads > 0).reshape(B, T)
    register = h.new_zeros(B, cfg.register_width)
    recalled = []
    for t in range(T):
        recalled.append(register)
        register = register + g_o[:, t, None] * (published['orient.publish'][:, t] - register)
        register = register + g_e[:, t, None] * (evidence_pub['observe.publish'][:, t] - register)
    recalled = torch.stack(recalled, 1)

    # ---------------------------------------------------------------- act
    signal = torch.zeros(B, dtype=h.dtype)
    present_t = torch.zeros(B, dtype=h.dtype)
    if ep.published and ep.signal is not None:
        signal, present_t = ep.signal.to(h.dtype), torch.ones_like(signal)
    publication = torch.stack((signal, present_t), -1)[:, None, :].expand(B, T, 2)
    messages = {'guide': sub.emit('orient.guide', h=h).reshape(N, -1),
                'geometry': sub.emit('geometry.condition', a=geometry[:, None].expand(B, T, -1)).reshape(N, -1),
                'temporal': sub.emit('temporal.condition', s=publication).reshape(N, -1),
                'recall': (sub.emit('state.recall', r=recalled) + message).reshape(N, -1),
                'correct': correct_final}
    acted = core.act(tower, z_final, messages, copy_gate.reshape(N, 1), direction.reshape(N, -1), obs_final)
    logits = acted['logits']
    shape = lambda t: t.reshape(B, T, *t.shape[1:])                               # noqa: E731
    return {'logits': shape(logits), 'byte': shape(logits.argmax(-1)), 'status': shape(status),
            'source': shape(source), 'reads': shape(reads), 'path': shape(path), 'events': shape(events),
            'ops': shape(ops_log), 'integrate': shape(acted['choice']),
            'storage_reads': shape(storage_read.long()), 'writes': props.write, 'erases': props.erase,
            'memory_reads': read_gate, 'hops_first': shape(pick0)}
