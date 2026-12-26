"""Parameters and multiply-accumulates of what a serving drone executes per position.

MACs count matrix products only (the dominant cost); element-wise work and
normalizations are left out. The accounting follows ``session.py``: orientation
heads and integration run at every position; retrieval, the observe and decide
substrates and the anchored refinement only when the selected plan retrieves.
"""
from __future__ import annotations

from .extension import RELATIONSHIPS as EXTENSION_RELATIONSHIPS
from .substrate import ExpertBlock, faculty_layout, relation_of

DIM, APRA_IN, APRA_HIDDEN = 128, 384, 256
# extension relationship -> (faculty, inputs), at every position or only when the plan retrieves
PER_POSITION = {'orient.stimulate': ('orient', ('h',)), 'orient.lookup': ('orient', ('h', 'window')),
                'orient.retain': ('orient', ('h', 'window')), 'state.copy': ('orient', ('h',)),
                'state.operand': ('state', ('r', 'operand'))}
PER_HOP = {'decide.lookup': ('decide', ('d', 'z', 'h')), 'observe.retain': ('observe', ('code', 'h'))}


def block_macs(faculty) -> int:
    block, w = faculty.block, faculty.norm.weight.numel()
    if isinstance(block, ExpertBlock):
        return block.router.weight.numel() + block.top_k * (block.up[0].numel() + block.down[0].numel())
    return sum(p.numel() for p in block.parameters()) if w else 0


def _interface_macs(interface) -> int:
    matrix = getattr(interface, 'calibration_matrix', None)
    return interface[1].weight.numel() + (0 if matrix is None else matrix.numel())


def emit_macs(tower, heads: tuple) -> int:
    """One call of ``emit_many`` for ``heads`` of one faculty, per row."""
    faculty = tower.relational.faculties[heads[0].split('.')[0]]
    total = sum(_interface_macs(seq) for seq in faculty.inputs.values())           # input projections
    total += len({relation_of(h) for h in heads}) * block_macs(faculty)
    total += sum(faculty.heads[h.replace('.', '_')].weight.numel() for h in heads)
    return total


def frozen_macs(tower, pages: int) -> dict:
    m = tower.core.backbone
    apra = sum(p.numel() for p in m.apra.parameters() if p.dim() == 2)
    query = sum(p.numel() for p in m.query.parameters() if p.dim() == 2)
    substrate = sum(p.numel() for p in m.substrate.parameters() if p.dim() == 2)
    return {'retrieval': tower.harp.query_proj.weight.numel() + pages * 32,
            'refinement': query + 2 * apra, 'neutral': apra, 'decode': substrate + m.embed.weight.numel()}


def extension_macs(tower, relationship: str, faculty: str, inputs: tuple) -> int:
    """One call of one extension relationship, per row."""
    sub = tower.relational
    f, ext = sub.faculties[faculty], sub.extension
    total = sum(_interface_macs(f.inputs[n]) for n in inputs if n in f.inputs)
    total += sum(ext.inputs[n][1].weight.numel() for n in inputs if n in ext.inputs)
    total += block_macs(f)
    return total + sum(ext.heads[h.replace('.', '_')].weight.numel() for h in EXTENSION_RELATIONSHIPS[relationship][1])


def transition_macs(tower) -> int:
    """One internal transition of the frozen recurrence: its projections and state update."""
    ersa = tower.core.backbone.blocks[0].ersa
    heads, value, key = ersa.heads, ersa.value_dim, ersa.key_dim
    weights = sum(m.weight.numel() for m in (ersa.q, ersa.k, ersa.v, ersa.gates, ersa.out))
    weights += 0 if ersa.og is None else ersa.og.weight.numel()
    weights += 0 if ersa.conv is None else ersa.conv.weight.numel()
    return weights + 3 * heads * value * key                 # S k, the two outer updates and the read S q


def executed_macs(tower, pages: int = 16) -> dict:
    """MACs of one position under each plan (act, one hop, two hops)."""
    cfg = tower.relational.config
    orient = emit_macs(tower, ('orient.route', 'orient.query', 'orient.guide', 'orient.publish',
                               'orient.publish.gate'))
    always = (orient + emit_macs(tower, ('act.integrate',)) + emit_macs(tower, ('geometry.condition',))
              + emit_macs(tower, ('temporal.condition',)) + emit_macs(tower, ('state.recall',)))
    frozen = frozen_macs(tower, pages)
    base = always + frozen['neutral'] + frozen['decode']
    hop = (frozen['retrieval'] + frozen['refinement'] + emit_macs(tower, ('observe.evidence', 'observe.publish',
                                                                          'observe.publish.gate'))
           + emit_macs(tower, ('decide.continue', 'decide.correct', 'decide.query')))
    out = {}
    ext = cfg.extension
    if ext is not None:
        position = sum(extension_macs(tower, r, *PER_POSITION[r]) for r in ext.relationships if r in PER_POSITION)
        per_hop = sum(extension_macs(tower, r, *PER_HOP[r]) for r in ext.relationships if r in PER_HOP)
        base, always, hop = base + position, always + position, hop + per_hop
        out['extension_per_position'], out['extension_per_hop'] = position, per_hop
        if ext.enabled('orient.evolve'):
            out['internal_transition'] = transition_macs(tower)
    return {'plan0': base, 'plan1': base + hop, 'plan2': base + (2 if cfg.max_hops >= 2 else 1) * hop,
            'frozen': {k: v for k, v in frozen.items()}, 'relational_always': always, **out}


def active_parameters(tower) -> dict:
    """Parameters computed with at one position under each plan. A dense block shared by several
    relationships counts once; a sparse bank counts its router and top-k experts per relationship call."""
    sub = tower.relational

    def of(faculty, heads):
        f = sub.faculties[faculty]
        relations = len({relation_of(h) for h in heads})
        if isinstance(f.block, ExpertBlock):
            block = relations * (f.block.router.weight.numel() + f.block.top_k * (f.block.up[0].numel()
                                                                                  + f.block.down[0].numel()))
        else:
            block = sum(p.numel() for p in f.block.parameters())
        heads_ = sum(p.numel() for h in heads for p in f.heads[h.replace('.', '_')].parameters())
        return (sum(p.numel() for p in f.inputs.parameters()) + f.norm.weight.numel()
                + relations * f.relation.shape[1] + block + heads_)

    always = (of('orient', ('orient.route', 'orient.query', 'orient.guide', 'orient.publish',
                            'orient.publish.gate'))
              + of('act', ('act.integrate',)) + of('geometry', ('geometry.condition',))
              + of('temporal', ('temporal.condition',)) + of('state', ('state.recall',)))
    hop = (of('observe', ('observe.evidence', 'observe.publish', 'observe.publish.gate'))
           + of('decide', ('decide.continue', 'decide.correct', 'decide.query')))
    return {'plan0': always, 'plan1': always + hop, 'plan2': always + hop}


def layout_summary(config) -> dict:
    return {name: {'inputs': inputs, 'heads': heads} for name, (inputs, heads) in faculty_layout(config).items()}
