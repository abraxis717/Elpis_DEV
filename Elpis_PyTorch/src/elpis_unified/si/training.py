"""R18 training on the R16 trainer: event-conditioned selective learning, decision preservation and the
continuation schedule that all arms share. The frozen core and the R13 direct path are never updated.

``selective``  each loss item updates only the owners its signal permits (``si.credit``), with delayed credit to
               the hypothesis, revision and observation owners whose publications an answered row used.
``preserve``   after each stage the decisions the model then makes correctly are stored per family; every fourth
               later step replays one family and adds KL(stored || current) on those decisions.

One optimizer for the whole run: an owner excluded at a step has ``grad is None``, so AdamW neither decays it, nor
moves its moments, nor advances its step count.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from ..native import engine, train
from . import credit, ownership, tasks as tasks18

MIX = train.ALL + tasks18.NEW18
LOSSES = train.ALL_LOSSES + ('compute', 'pair', 'ponder')
OWNERS = train.ALL_OWNERS + (ownership.SHARED,)
PRESERVE_BASE, PRESERVE_EVERY = 460_000, 4
CARRY_EVERY = 8                                  # besides the persistence families, one step in eight carries state
DECISIONS = {'operation': ('decide', 'si'), 'operand': ('composer', 'si'), 'status': ('observe',),
             'output': ('output', 'si')}


def continuation(scale: float = 1.0, mix: tuple = MIX) -> tuple:
    """Continued training of a trained parent: alignment with decaying teaching, autonomous trajectories with the
    observation frozen (as the parent's own autonomous stage), then joint consolidation."""
    s = lambda n: max(1, int(n * scale))                                                   # noqa: E731
    common = dict(losses=LOSSES, mix=mix, depth=16, adaptive=True, floor=0.25)
    return (train.Stage('c1_align', s(1500), OWNERS, teacher=(1.0, 0.5), **common),
            train.Stage('c2_auto', s(3000), tuple(o for o in OWNERS if o != 'observe'), teacher=(0.5, 0.0),
                        **common),
            train.Stage('c3_joint', s(1500), OWNERS, teacher=(0.0, 0.0), lr_end=0.1, **common))


class Trainer(train.Trainer):
    def __init__(self, tower, stages: tuple, seed: int, *, selective: bool = False, delayed: bool = True,
                 preserve: bool = False, lr: float = 1e-3, rows: int = 8, weight_decay: float = 0.0,
                 core_frozen: bool = False):
        super().__init__(tower, stages, seed, lr=lr, rows=rows)
        self.optimizer = torch.optim.AdamW([p for _, p in self.named], lr=lr, weight_decay=weight_decay)
        self.selective, self.delayed, self.preserve = selective, delayed, preserve
        self.core_frozen = core_frozen
        self.targets: dict = {}
        self.preserved, self.skipped = 0, 0
        self.updates_by_owner: dict = {}
        self.events: dict = {'signatures': {}}

    def permitted(self, stage) -> frozenset:
        owners = set(stage.owners)
        if self.core_frozen:
            owners.discard(ownership.SHARED)
        return frozenset(owners)

    def draw(self, family: str, rows: int, depth: int, step: int):
        if family in tasks18.NEW18:
            return tasks18.make(family, tasks18.tasks.episode_seed(self.seed, 'train', step), rows)
        return train.episode(family, self.seed, rows, depth, step)

    # ------------------------------------------------------------- one update
    def step(self) -> dict:
        index, stage, inside = self.stage_at(self.step_count)
        allowed = self.permitted(stage)
        for name, p in self.named:
            p.requires_grad_(ownership.owner_of(name) in allowed)
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * (1.0 + (stage.lr_end - 1.0) * inside / max(1, stage.steps - 1))
        self.optimizer.zero_grad(set_to_none=True)
        losses = engine.Losses()
        if stage.pool:
            family, teacher = self._isolated(index, stage, losses), 1.0
        else:
            family = self.family_at(stage)
            ep = self.draw(family, self.rows, stage.depth, self.step_count)
            teacher = stage.teacher[0] + (stage.teacher[1] - stage.teacher[0]) * inside / max(1, stage.steps - 1)
            carry = family in tasks18.NEW18 or self.step_count % CARRY_EVERY == CARRY_EVERY - 1
            opt = engine.Options(teacher=teacher, supervise=True, seed=self.seed * 1_000_003 + self.step_count,
                                 carry=carry)
            engine.run_episode(self.tower, ep, opt, losses)
        names = [k for k in stage.losses if k in losses.items]
        parts = {k: losses.mean(k) for k in names}
        metrics = {'stage': stage.name, 'family': family, 'teacher': round(teacher, 3),
                   **{k: float(v.detach()) for k, v in parts.items()}}
        total = sum(parts.values()) if parts else None
        if parts and not stage.pool:
            value = float(sum(v.detach() for v in parts.values()))
            self.priority[family] = 0.7 * self.priority.get(family, value) + 0.3 * value
        extra: dict = {}
        if self.targets and not stage.pool and self.step_count % PRESERVE_EVERY == PRESERVE_EVERY - 1:
            extra = self._preservation()
            if extra:
                metrics['preserve'] = float(sum(extra.values()).detach())
        if (total is not None and total.requires_grad) or extra:
            self._backward(losses, names, total, extra, allowed)
            norm, by_owner = 0.0, {}
            for name, p in self.named:
                if p.grad is not None:
                    size = float(torch.nn.utils.clip_grad_norm_([p], self.clip)) ** 2
                    norm += size
                    owner = ownership.owner_of(name)
                    by_owner[owner] = by_owner.get(owner, 0.0) + size
            if not math.isfinite(norm):
                raise RuntimeError('non-finite gradient')
            metrics.update({f'grad_{k}': math.sqrt(v) for k, v in by_owner.items()})
            for owner in by_owner:
                self.updates_by_owner[owner] = self.updates_by_owner.get(owner, 0) + 1
            metrics['norm'] = math.sqrt(norm)
            self.optimizer.step()
        self.step_count += 1
        if self.preserve and self.stage_done():
            self._store(index, stage)
        return metrics

    def _backward(self, losses, names, total, extra: dict, allowed: frozenset) -> None:
        if total is not None and not torch.isfinite(total):
            raise RuntimeError('non-finite loss')
        if not self.selective:
            for kind, term in extra.items():
                total = term if total is None else total + term
            total.backward()
            return
        groups = credit.signatures(losses, names, allowed, self.delayed)
        for kind, term in extra.items():
            key = (credit.CLASS[kind], frozenset(DECISIONS[kind]) & allowed)
            groups[key] = groups[key] + term if key in groups else term
        for klass, sig in groups:
            key = f"{klass}:{'+'.join(sorted(sig)) or '-'}"
            self.events['signatures'][key] = self.events['signatures'].get(key, 0) + 1
        credit.backward(groups, self.named, ownership.owner_of)

    # ------------------------------------------------------------- decision preservation
    def _record(self, family: str, index: int, depth: int) -> list:
        ep = self.draw(family, 8, depth, index)
        record: list = []
        opt = engine.Options(teacher=1.0, supervise=True, seed=self.seed * 1_000_003 + index, record=record)
        engine.run_episode(self.tower, ep, opt, engine.Losses())
        return [(n, v, m) for n, v, m, _ in record if n in DECISIONS]

    def _store(self, stage_index: int, stage) -> None:
        for i, family in enumerate(dict.fromkeys(stage.mix)):
            index = PRESERVE_BASE + 100 * stage_index + i
            with torch.no_grad():
                chosen = [(n, v.detach().clone(), m.clone()) for n, v, m in self._record(family, index, stage.depth)]
            total = sum(m.numel() for _, _, m in chosen)
            if not total:
                continue
            solved = sum(int(m.sum()) for _, _, m in chosen) / total
            if family not in self.targets or solved >= self.targets[family]['solved']:
                self.targets[family] = {'solved': solved, 'index': index, 'depth': stage.depth, 'records': chosen}

    def _preservation(self) -> dict:
        families = sorted(self.targets)
        family = families[(self.step_count // PRESERVE_EVERY) % len(families)]
        target = self.targets[family]
        current = self._record(family, target['index'], target['depth'])
        if [(n, v.shape) for n, v, _ in current] != [(n, v.shape) for n, v, _ in target['records']]:
            self.skipped += 1                      # the forced trajectory changed length: nothing to compare
            return {}
        terms: dict = {}
        count = 0
        for (name, new, _), (_, old, mask) in zip(current, target['records']):
            if not bool(mask.any()):
                continue
            p = F.softmax(old[mask], -1)
            kl = (p * (p.clamp_min(1e-12).log() - F.log_softmax(new[mask], -1))).sum()
            terms[name] = terms.get(name, 0) + kl
            count += int(mask.sum())
        if not count:
            return {}
        self.preserved += count
        return {name: value / count for name, value in terms.items()}

    # ------------------------------------------------------------- resume
    def state_dict(self) -> dict:
        out = super().state_dict()
        out.update({'selective': self.selective, 'delayed': self.delayed, 'preserve': self.preserve,
                    'core_frozen': self.core_frozen, 'targets': self.targets, 'preserved': self.preserved,
                    'skipped': self.skipped, 'updates_by_owner': dict(self.updates_by_owner),
                    'signatures': dict(self.events['signatures'])})
        return out

    def load_state_dict(self, payload: dict) -> None:
        super().load_state_dict(payload)
        self.targets = payload.get('targets', {})
        self.preserved, self.skipped = payload.get('preserved', 0), payload.get('skipped', 0)
        self.updates_by_owner = dict(payload.get('updates_by_owner', {}))
        self.events = {'signatures': dict(payload.get('signatures', {}))}
