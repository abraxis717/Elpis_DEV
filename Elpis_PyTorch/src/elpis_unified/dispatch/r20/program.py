"""Supervision only: R19's labelled program with R20's transformation steps and objective reads inserted. With
``compute='decide'`` computed families no longer refine after each observation; Decide transforms the operands."""
from __future__ import annotations

import torch

from ..banks import ACT, BIND, MISS, OBSERVE, RECALL
from ..program import LENGTH, REFINE_FAMILIES, Teacher
from .banks import COMBINE, OBJECTIVE_SOURCE


class R20Teacher(Teacher):
    def __init__(self, env, ep, annotation):
        decide = env.cfg.compute == 'decide'
        super().__init__(env, ep, refine=('counted', 'walk') if decide else REFINE_FAMILIES)
        n = len(self.op)
        self.combine = torch.zeros(n, LENGTH, 5, dtype=torch.long)
        self.persist, self.persist_care = annotation.persist, annotation.persist_care
        for i in range(n):
            if not bool(env.include[i]):
                continue
            plan = annotation.combine.get(i) if decide else None
            objective = bool(annotation.objective[i]) and env.cfg.objective
            if plan or objective:
                self._insert(i, plan or [], objective)

    def _insert(self, i: int, plan: list, objective: bool) -> None:
        steps = [(int(self.op[i, k]), self.key[i, k].clone(), int(self.source[i, k]), int(self.value[i, k]), None)
                 for k in range(LENGTH) if int(self.op[i, k]) >= 0]
        blank = torch.zeros(16, dtype=torch.long)
        if objective:
            at = next((k for k, s in enumerate(steps) if s[0] in (ACT, MISS)), len(steps))
            steps.insert(at, (RECALL, blank, OBJECTIVE_SOURCE, 0, None))
        out, seen = [], {'bind': 0, 'observe': 0}
        for step in steps:
            out.append(step)
            name = {BIND: 'bind', OBSERVE: 'observe'}.get(step[0])
            if name:
                seen[name] += 1
                out += [(COMBINE, blank, 0, 0, p[2:]) for p in plan if p[0] == name and p[1] == seen[name]]
        self.op[i] = -1
        for k, (op, key, source, value, combine) in enumerate(out[:LENGTH]):
            self.op[i, k], self.source[i, k], self.value[i, k] = op, source, value
            self.key[i, k] = key
            if combine is not None:
                self.combine[i, k] = torch.tensor(combine)

    def arguments(self, op: str, rows: torch.Tensor, match: torch.Tensor, env):
        ptr = self.ptr[rows].clamp_max(LENGTH - 1)
        if op == 'combine':
            c = self.combine[rows, ptr]
            return match, {'x': c[:, 0], 'kx': c[:, 1], 'y': c[:, 2], 'ky': c[:, 3], 'r': c[:, 4]}
        out = super().arguments(op, rows, match, env)
        if op == 'act':
            out[1]['persist'] = self.persist[rows]
            out[1]['persist_care'] = self.persist_care[rows]
        return out
