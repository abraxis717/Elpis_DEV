"""R17 training regimes on the R16 trainer. The model is whatever the arm built; only these differ, each opt-in:

replay     every second update of every stage that does not train from a pool draws every family in turn
preserve   after each stage, the decisions the model then makes correctly on the labelled program's own prefix are
           stored per family (from the stage where the family was most solved); every fourth later update replays one
           family and adds KL(stored || current) on those decisions ('decisions') or 1 - cosine of the stored
           observe attributes and request vectors ('features')
optimizer  'normuon': orthogonalized Nesterov momentum with a per-neuron second moment for every linear weight
           matrix, AdamW for the rest, same learning rate and schedule. 'normuon_cwd' adds the upstream grouping's
           cautious weight decay (0.1) on the matrices
names      'random': each training episode of a family that takes identity bytes draws them from a 52-byte pool that
           excludes both held-out identity sets and every marker byte (exploratory, PLAN_AMENDMENT_4)

NorMuon follows Superintelligence-1 train.py (Apache-2.0, commit 078be52) and the NorMuon description; it is
reimplemented here, and the polar factor is computed exactly by SVD instead of the PS2-55 polynomial circuit.
"""
from __future__ import annotations

import dataclasses
import math

import torch
from torch.nn import functional as F

from elpis_unified.native import engine, tasks, train

DECISIONS = ('operation', 'operand', 'status', 'output')
FEATURES = ('attr', 'request')
PRESERVE_BASE = 460_000                      # preservation episodes use training indices no update reaches
PRESERVE_EVERY = 4
# the familiar A..X and bytes no task uses as a marker; neither tasks.UNSEEN (R16) nor the sealed identities
IDENTITY_POOL = tuple(tasks.NAMES) + tuple(range(0x7B, 0x90)) + tuple(range(0xCA, 0xD1))


def identities(seed: int, step: int) -> tuple:
    """As many identity bytes as the familiar alphabet has, drawn from the pool for one episode."""
    gen = torch.Generator().manual_seed(tasks.episode_seed(seed, 'train', step) * 31 + 7)
    order = torch.randperm(len(IDENTITY_POOL), generator=gen)[:len(tasks.NAMES)]
    return tuple(IDENTITY_POOL[i] for i in order.tolist())


def reader_owned(stages: tuple) -> tuple:
    """The event reader trains whenever either of its consumers trains."""
    return tuple(dataclasses.replace(s, owners=s.owners + ('reader',))
                 if set(s.owners) & {'composer', 'decide'} and 'reader' not in s.owners else s for s in stages)


def regime_stages(stages: tuple, regime: dict) -> tuple:
    if regime.get('replay'):
        stages = tuple(s if s.pool else dataclasses.replace(s, replay=2) for s in stages)
    return stages


class NorMuon(torch.optim.Optimizer):
    def __init__(self, params, lr: float, momentum: float = 0.95, beta2: float = 0.95, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, beta2=beta2, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, momentum, beta2, wd = group['lr'], group['momentum'], group['beta2'], group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state['buf'] = torch.zeros_like(p)
                    state['v'] = torch.zeros_like(p[..., :1])
                state['buf'].mul_(momentum).add_(p.grad)
                update = p.grad.add(state['buf'], alpha=momentum)
                norm = update.norm()
                if norm <= 1e-12:
                    continue
                U, S, Vh = torch.linalg.svd(update / (norm + 1e-7), full_matrices=False)
                keep = S > 1e-6 * S.max()                      # zero directions stay zero, as under the iteration
                update = (U * keep) @ Vh
                size = update.norm()
                state['v'].lerp_(update.pow(2).mean(-1, keepdim=True), 1 - beta2)
                scaled = update / state['v'].sqrt().add(1e-10)
                update = scaled * (size / scaled.norm().add(1e-10))
                update = update * (0.2 * math.sqrt(max(p.shape)))
                if wd:
                    p.addcmul_(p, (update * p >= 0).to(p.dtype), value=-lr * wd)
                p.add_(update, alpha=-lr)


class MuonAdamW:
    """NorMuon for linear weight matrices, AdamW (the baseline settings) for every other native parameter."""

    def __init__(self, named: list, lr: float, cautious_wd: bool):
        matrix = [p for n, p in named if p.dim() == 2 and n.endswith('.weight')
                  and not any(k in n for k in ('.kind', 'count'))]
        ids = {id(p) for p in matrix}
        rest = [p for _, p in named if id(p) not in ids]
        self.muon = NorMuon(matrix, lr, weight_decay=0.1 if cautious_wd else 0.0)
        self.adam = torch.optim.AdamW(rest, lr=lr, weight_decay=0.0)
        self.matrix_parameters = sum(p.numel() for p in matrix)

    @property
    def param_groups(self) -> list:
        return self.adam.param_groups + self.muon.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.adam.step()
        self.muon.step()

    def state_dict(self) -> dict:
        return {'adam': self.adam.state_dict(), 'muon': self.muon.state_dict()}

    def load_state_dict(self, payload: dict) -> None:
        self.adam.load_state_dict(payload['adam'])
        self.muon.load_state_dict(payload['muon'])


class Trainer(train.Trainer):
    def __init__(self, tower, stages: tuple, seed: int, *, regime: dict | None = None, rows: int = 8,
                 pool_rows: int = 8, lr: float = 2e-3):
        regime = dict(regime or {})
        module = tower.relational.native
        if getattr(module, 'r17', None) is not None and module.r17.uses_rows:
            stages = reader_owned(stages)
        super().__init__(tower, regime_stages(stages, regime), seed, lr=lr, rows=rows)
        self.regime, self.pool_rows = regime, pool_rows
        self.targets: dict = {}              # family -> {'solved', 'index', 'depth', 'records'}
        self.preserved, self.skipped, self.muon_parameters = 0, 0, 0
        if regime.get('optimizer'):
            self.optimizer = MuonAdamW(self.named, lr, regime['optimizer'] == 'normuon_cwd')
            self.muon_parameters = self.optimizer.matrix_parameters

    def draw(self, family: str, rows: int, depth: int, step: int):
        if self.regime.get('names') != 'random':
            return super().draw(family, rows, depth, step)
        return train.episode(family, self.seed, rows, depth, step, names=identities(self.seed, step))

    def step(self) -> dict:
        index, stage, inside = self.stage_at(self.step_count)
        for name, p in self.named:
            p.requires_grad_(train.owner_of(name) in stage.owners)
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
            opt = engine.Options(teacher=teacher, supervise=True, seed=self.seed * 1_000_003 + self.step_count)
            engine.run_episode(self.tower, ep, opt, losses)
        parts = {k: losses.mean(k) for k in stage.losses if k in losses.items}
        metrics = {'stage': stage.name, 'family': family, 'teacher': round(teacher, 3),
                   **{k: float(v.detach()) for k, v in parts.items()}}
        total = sum(parts.values()) if parts else None
        if parts and not stage.pool:
            value = float(sum(v.detach() for v in parts.values()))
            self.priority[family] = 0.7 * self.priority.get(family, value) + 0.3 * value
        if self.targets and not stage.pool and self.step_count % PRESERVE_EVERY == PRESERVE_EVERY - 1:
            extra = self._preservation()
            if extra is not None:
                total = extra if total is None else total + extra
                metrics['preserve'] = float(extra.detach())
        if total is not None and total.requires_grad:
            if not torch.isfinite(total):
                raise RuntimeError('non-finite loss')
            total.backward()
            norm = 0.0
            for _, p in self.named:
                if p.grad is not None:
                    norm += float(torch.nn.utils.clip_grad_norm_([p], self.clip)) ** 2
            if not math.isfinite(norm):
                raise RuntimeError('non-finite gradient')
            metrics['norm'] = math.sqrt(norm)
            self.optimizer.step()
        self.step_count += 1
        if self.regime.get('preserve') and self.stage_done():
            self._store(index, stage)
        return metrics

    def _record(self, family: str, index: int, depth: int) -> tuple:
        ep = self.draw(family, self.pool_rows, depth, index)
        record: list = []
        opt = engine.Options(teacher=1.0, supervise=True, seed=self.seed * 1_000_003 + index, record=record)
        engine.run_episode(self.tower, ep, opt, engine.Losses())
        return record

    def _store(self, stage_index: int, stage) -> None:
        kinds = DECISIONS if self.regime['preserve'] == 'decisions' else FEATURES
        for i, family in enumerate(dict.fromkeys(train.ALL)):
            index = PRESERVE_BASE + 100 * stage_index + i
            with torch.no_grad():
                record = self._record(family, index, stage.depth)
            chosen = [(n, v.detach().clone(), m.clone()) for n, v, m, _ in record if n in kinds]
            total = sum(m.numel() for _, _, m in chosen)
            if not total:
                continue
            solved = sum(int(m.sum()) for _, _, m in chosen) / total
            if family not in self.targets or solved >= self.targets[family]['solved']:
                self.targets[family] = {'solved': solved, 'index': index, 'depth': stage.depth, 'records': chosen}

    def _preservation(self):
        families = sorted(self.targets)
        family = families[(self.step_count // PRESERVE_EVERY) % len(families)]
        target = self.targets[family]
        kinds = DECISIONS if self.regime['preserve'] == 'decisions' else FEATURES
        current = [(n, v, m) for n, v, m, _ in self._record(family, target['index'], target['depth']) if n in kinds]
        if [(n, v.shape) for n, v, _ in current] != [(n, v.shape) for n, v, _ in target['records']]:
            self.skipped += 1                      # the forced trajectory changed length: nothing to compare
            return None
        terms, count = [], 0
        for (name, new, _), (_, old, mask) in zip(current, target['records']):
            if not bool(mask.any()):
                continue
            if name in FEATURES:
                terms.append((1 - F.cosine_similarity(new[mask], old[mask], dim=-1)).sum())
            else:
                p = F.softmax(old[mask], -1)
                terms.append((p * (p.clamp_min(1e-12).log() - F.log_softmax(new[mask], -1))).sum())
            count += int(mask.sum())
        if not count:
            return None
        self.preserved += count
        return sum(terms) / count

    def state_dict(self) -> dict:
        out = super().state_dict()
        out.update({'regime': self.regime, 'targets': self.targets, 'preserved': self.preserved,
                    'skipped': self.skipped})
        return out

    def load_state_dict(self, payload: dict) -> None:
        super().load_state_dict(payload)
        self.targets = payload.get('targets', {})
        self.preserved, self.skipped = payload.get('preserved', 0), payload.get('skipped', 0)
