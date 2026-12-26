"""The control transitions as batched kernels: the arithmetic of one session and of a swarm (exact mode makes
a batch of drones compute each row as that drone alone would)."""
from __future__ import annotations

import torch

from ..relational import faculties as ops
from ..relational.kernels import RelationalKernels, _split
from . import core


def _cat(items: list, at: int) -> torch.Tensor:
    return torch.cat([item[at] for item in items])


class ControlKernels(RelationalKernels):
    def _rows(self, kind: str, function, items: list, width: int) -> list:
        tensors = tuple(_cat(items, i) for i in range(width))
        return _split(self._run(kind, function, tensors), len(items))

    def _singles(self, kind: str, function, items: list) -> list:
        return _split(self._run(kind, function, (torch.cat(items),)), len(items))

    def control_orient(self, items: list) -> list:
        return self._rows('control_orient', lambda h, m, f: _orient(self.tower, h, m, f), items, 3)

    def control_query(self, items: list) -> list:
        return self._singles('control_query', lambda a: {'u': core.query(self.tower, a)}, items)

    def control_initial(self, items: list) -> list:
        tower = self.tower
        base = tower.relational.control.config.base
        return self._singles('control_initial', lambda h: {'z': core.initial_state(
            tower, base, h, ops.neutral(tower, h)).clone()}, items)

    def control_neutral(self, items: list) -> list:
        return self._singles('control_neutral', lambda h: {'z': ops.neutral(self.tower, h)}, items)

    def control_evidence(self, items: list) -> list:
        tower = self.tower
        base = tower.relational.control.config.base

        def run(code, h, z):
            e = core.evidence(tower, code, h)
            z_new, d = core.refine(tower, base, h, z, e)
            delta = ((z_new - z).pow(2).mean(-1) / h.pow(2).mean(-1).clamp_min(1e-12)).sqrt()
            return {'e': e, 'z': z_new, 'd': d, 'delta': delta}
        return self._rows('control_evidence', run, items, 3)

    def control_refine(self, items: list) -> list:
        tower = self.tower

        def run(z, e, h):
            z_new, d = ops.refine(tower, z, e)
            delta = ((z_new - z).pow(2).mean(-1) / h.pow(2).mean(-1).clamp_min(1e-12)).sqrt()
            return {'z': z_new, 'd': d, 'delta': delta}
        return self._rows('control_refine', run, items, 3)

    def control_decide(self, items: list) -> list:
        tower = self.tower

        def run(h, z, d, a, value, facts):
            out = core.decide(tower, h, z, d, a, facts, value)
            return {'next': out['next'], 'correct': out['correct'], 'a_next': out['a_next']}
        return self._rows('control_decide', run, items, 6)

    def control_revision(self, items: list) -> list:
        return self._rows('control_revision', lambda h, a: {'delta': core.revision_delta(self.tower, h, a)}, items, 2)

    def control_act(self, items: list) -> list:
        tower, sub = self.tower, self.tower.relational

        def run(z, h, recalled, message, gate, direction, publication, geometry, correct, obs):
            messages = {'guide': sub.emit('orient.guide', h=h), 'geometry': sub.emit('geometry.condition', a=geometry),
                        'temporal': sub.emit('temporal.condition', s=publication),
                        'recall': sub.emit('state.recall', r=recalled) + message, 'correct': correct}
            out = core.act(tower, z, messages, gate, direction, obs)
            return {'logits': out['logits'], 'integrate': out['integrate']}
        return self._rows('control_act', run, items, 10)

    def control_publish(self, items: list) -> list:
        sub = self.tower.relational

        def run(h, code):
            orient = sub.emit_many(('orient.publish', 'orient.publish.gate'), h=h)
            observe = sub.emit_many(('observe.publish', 'observe.publish.gate'), code=code, h=h)
            return {'orient_value': orient['orient.publish'], 'orient_gate': orient['orient.publish.gate'],
                    'observe_value': observe['observe.publish'], 'observe_gate': observe['observe.publish.gate']}
        return self._rows('control_publish', run, items, 2)


def _orient(tower, h, message, facts) -> dict:
    out = core.orient_decide(tower, h, message, facts)
    return {'source': out['source'], 'a_local': out['a_local'], 'a_mem': out['a_mem']}
