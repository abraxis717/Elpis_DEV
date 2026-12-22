"""Bounded, reproducible training over the unified tower.

Differentiable contract
  learned          embed, ERSA, APRA, norm/substrate/final, tied Decode, HARP soft
                   hierarchical readout, lexical fusion, geometric conditioning code,
                   evidence hops (Interpretation) and page proposal bank (Addressing)
  deterministic    conditioning key, Walsh table, protected projection, trigram index
  discrete         evidence page selection: the forward value is the hard pick and the
                   gradient is the Tower's straight-through mixture over the same
                   candidates; lexical page proposals are not differentiated
  recurrent state  carried across truncation windows, graph detached at each boundary
  inference state  sessions, resident context and temporal records are never trained
  accounting       counters and diagnostics never enter the loss

Ablations (``TrainingConfig.disable`` while training, ``evaluate(disable=...)`` for
measurement) remove one component's contribution from the shared computation; see
``ABLATIONS``.

Frozen by policy (explicit, never implicit): the lineage's auxiliary modules
(``core.correction`` unless joint training, ``backbone.writer``,
``backbone.qatt``), parameters this path cannot reach (evidence head
``local_bias`` and ``select_scale``, padding-only special rows) and diagnostic
heads without a supervision target (``support``, ``stop``).
"""
from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import resource

import torch
from torch.nn import functional as F

from .checkpoint import cpu_state, state_digest
from .config import TowerConfig

SCHEMA = 'elpis-unified-trainer/1'

# Component ablations understood by the trainer (training and evaluation share one computation).
ABLATIONS = {
    'experts': 'every expert site disabled',
    'retrieval': 'no HARP candidate pages',
    'temporal': 'no conditioning signal',
    'geometry_code': 'learned conditioning code zeroed (radial gain only)',
    'retention': 'recurrent state reset at every truncation window',
    'refinement': 'evidence targets answered by the byte path, without evidence hops',
    'hops': 'evidence recurrence limited to one hop',
    'apra': 'APRA residual removed (orientation decoded directly)',
}

FROZEN_POLICY = (
    ('core.correction.', 'lineage: frozen unless joint (fixed-profile) training'),
    ('core.backbone.writer.', 'lineage: legacy page writer, not on the unified path'),
    ('core.backbone.qatt.', 'lineage: legacy orient attention, not on the unified path'),
    ('evidence.interpretation.head.local_bias', 'native joint reranking bias, absent here'),
    ('evidence.interpretation.head.select_scale', 'scales a prior that is zero in this recurrence'),
    ('evidence.special', 'rows reached only as masked padding tokens'),
    ('evidence.interpretation.support.', 'diagnostic head without supervision'),
    ('evidence.interpretation.stop.', 'diagnostic head without supervision'),
)


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
    lr: float = 3e-3
    sparse_lr: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    tbptt: int = 64
    train_correction: bool = False
    evidence_weight: float = 1.0
    retrieval_weight: float = 0.5
    chunk: int = 64
    deterministic: bool = True   # CPU indexing-backward accumulation is otherwise order dependent
    only: tuple = ()             # when set, train only parameters under these prefixes (frozen base)
    disable: tuple = ()          # component ablations applied while training (see ABLATIONS)

    def __post_init__(self):
        object.__setattr__(self, 'only', tuple(self.only))
        object.__setattr__(self, 'disable', tuple(self.disable))
        need(set(self.disable) <= set(ABLATIONS), f'unknown ablation; known: {sorted(ABLATIONS)}')


@dataclasses.dataclass
class EvidenceTarget:
    """Predict ``y[row, position]`` from the latent at that position by evidence hops."""
    row: int
    position: int
    archive: torch.Tensor          # CPU int64 [1, N], N multiple of 32
    query: torch.Tensor            # int64 [1, 1..256]
    gold_page: int | None = None   # page holding the answer (retrieval supervision)


@dataclasses.dataclass
class Batch:
    x: torch.Tensor                          # int64 [B, T] input bytes
    y: torch.Tensor                          # int64 [B, T] next bytes
    mask: torch.Tensor | None = None         # bool [B, T], scored positions
    pages: torch.Tensor | None = None        # uint8 [16, 32] or [B, 16, 32] HARP candidates
    signal: torch.Tensor | None = None       # float [B] in [-1, 1], temporal conditioning
    evidence: tuple = ()                     # EvidenceTarget items

    def validate(self):
        need(self.x.ndim == 2 and self.x.shape == self.y.shape and self.x.dtype == self.y.dtype == torch.long,
             'batch geometry')
        need(self.mask is None or (self.mask.shape == self.x.shape and self.mask.dtype == torch.bool
                                   and bool(self.mask.any())), 'batch mask')
        for t in self.evidence:
            need(0 <= t.row < len(self.x) and 0 <= t.position < self.x.shape[1], 'evidence target position')


def trainability(name: str, config: TrainingConfig) -> str | None:
    """Reason ``name`` is frozen, or None when it is trainable."""
    if config.only and not any(name.startswith(prefix) for prefix in config.only):
        return 'outside the selected substrate (TrainingConfig.only)'
    if name == 'geometry.code' and 'geometry_code' in config.disable:
        return 'conditioning code ablated'
    for prefix, reason in FROZEN_POLICY:
        if name == prefix or (prefix.endswith('.') and name.startswith(prefix)):
            if prefix == 'core.correction.' and config.train_correction:
                return None
            return reason
    return None


def apply_trainability(tower, config: TrainingConfig) -> dict:
    frozen = {}
    for name, p in tower.named_parameters():
        reason = trainability(name, config)
        p.requires_grad_(reason is None)
        if reason is not None:
            frozen[name] = reason
    return {'trainable': [n for n, p in tower.named_parameters() if p.requires_grad], 'frozen': frozen}


@contextlib.contextmanager
def deterministic_algorithms(enabled: bool):
    """Scope ``torch.use_deterministic_algorithms`` and restore the caller's setting."""
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if enabled:
        torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@contextlib.contextmanager
def ablated(tower, disable):
    """Apply the module-level ablations (experts, conditioning code) and restore them."""
    experts = getattr(tower, 'experts', None)
    code = tower.geometry.code
    previous = None if experts is None else experts.disabled
    saved = None
    try:
        if 'experts' in disable and experts is not None:
            experts.disabled = set(experts.norms)
        if 'geometry_code' in disable and code is not None:
            saved = code.detach().clone()
            with torch.no_grad():
                code.zero_()
        yield
    finally:
        if experts is not None:
            experts.disabled = previous
        if saved is not None:
            with torch.no_grad():
                code.copy_(saved)


def process_memory() -> dict:
    """Current and peak resident set of this process (Linux), in bytes."""
    with open('/proc/self/statm') as f:
        current = int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    return {'rss_bytes': current, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def detach_state(state):
    """Explicit truncation boundary: numerical state is kept, the graph is dropped."""
    state.cells = [c.detach() for c in state.cells]
    state.tails = [t if t is None else t.detach() for t in state.tails]
    return state


def clip_gradients(parameters, max_norm: float) -> float:
    """Global-norm clipping over dense and sparse gradients together."""
    grads = []
    for p in parameters:
        if p.grad is None:
            continue
        if p.grad.is_sparse:
            p.grad = p.grad.coalesce()
            grads.append(p.grad.values())
        else:
            grads.append(p.grad)
    if not grads:
        return 0.0
    norm = math.sqrt(sum(float(g.pow(2).sum()) for g in grads))
    if math.isfinite(norm) and norm > max_norm:
        for g in grads:
            g.mul_(max_norm / (norm + 1e-6))
    return norm


class Trainer:
    def __init__(self, tower, config: TrainingConfig | None = None):
        self.tower, self.config = tower, config or TrainingConfig()
        need(1 <= self.config.tbptt and 1 <= self.config.chunk <= 64, 'window geometry')
        tower.set_mode(True, trainable=True)
        self.policy = apply_trainability(tower, self.config)
        groups = tower.optimizer_groups()
        self.parameters = groups['dense'] + groups['sparse']
        self.dense = torch.optim.AdamW(groups['dense'], lr=self.config.lr, weight_decay=self.config.weight_decay)
        self.sparse = torch.optim.SparseAdam(groups['sparse'], lr=self.config.sparse_lr) if groups['sparse'] else None
        self.step_count = 0

    # ------------------------------------------------------------------ loss
    def _latents(self, h, code, profile):
        return self.tower.emit(self.tower.latent(h, profile, code))

    def _window(self, batch: Batch, state, i: int, j: int, total: int, metrics: dict, disable: frozenset):
        cfg, tower = self.config, self.tower
        if 'retention' in disable:
            state = tower.new_state(len(batch.x))
        h, code, _, state = tower.features(batch.x[:, i:j], None if 'retrieval' in disable else batch.pages,
                                           state=state, chunk=cfg.chunk,
                                           signal=None if 'temporal' in disable else batch.signal)
        y = batch.y[:, i:j]
        mask = torch.ones_like(y, dtype=torch.bool) if batch.mask is None else batch.mask[:, i:j]
        profiles = ('one', 'fixed') if cfg.train_correction else ('one',)
        loss = h.new_zeros(())
        if mask.any():
            for profile in profiles:
                logits = tower.emit(h) if 'apra' in disable else self._latents(h, code, profile)
                ce = F.cross_entropy(logits[mask], y[mask], reduction='sum')
                loss = loss + ce / (total * len(profiles))
                if profile == 'one':
                    metrics['byte_ce_sum'] += float(ce.detach())
                    metrics['correct'] += int((logits[mask].argmax(-1) == y[mask]).sum())
            metrics['positions'] += int(mask.sum())
        targets = [t for t in batch.evidence if i <= t.position < j]
        for t in targets:
            latent = h[t.row, t.position - i:t.position - i + 1]
            if 'refinement' in disable:
                at = None if code is None else code[t.row, t.position - i:t.position - i + 1]
                logits = self._latents(latent, at, 'one')
                trace = None
            else:
                z, trace = tower.evidence_refine(latent, t.archive, t.query, hops=1 if 'hops' in disable else None)
                logits = tower.emit(tower.finish(latent, z))
            answer = batch.y[t.row, t.position:t.position + 1]
            ce = F.cross_entropy(logits, answer)
            loss = loss + cfg.evidence_weight * ce / len(batch.evidence)
            metrics['evidence_ce_sum'] += float(ce.detach())
            metrics['evidence_correct'] += int(logits.argmax(-1) == answer)
            metrics['evidence_targets'] += 1
            if t.gold_page is not None and trace is not None:
                metrics['path_hits'] += int(t.gold_page * 32 in trace['path'])
                metrics['gold_targets'] += 1
                steps = trace['steps']
                if cfg.retrieval_weight and steps and 'retrieval_logits' in steps[0]:
                    retrieval = F.cross_entropy(steps[0]['retrieval_logits'][None], torch.tensor([t.gold_page]))
                    loss = loss + cfg.retrieval_weight * retrieval / len(batch.evidence)
                    metrics['retrieval_ce_sum'] += float(retrieval.detach())
                    metrics['retrieval_targets'] += 1
        return loss, state

    def _run(self, batch: Batch, scale: float | None, metrics: dict, disable: frozenset = frozenset()):
        batch.validate()
        length = batch.x.shape[1]
        total = int(batch.mask.sum()) if batch.mask is not None else batch.x.numel()
        state = self.tower.new_state(len(batch.x))
        for i in range(0, length, self.config.tbptt):
            j = min(i + self.config.tbptt, length)
            loss, state = self._window(batch, state, i, j, total, metrics, disable)
            if scale is not None and loss.requires_grad:
                (loss * scale).backward()
            metrics['loss'] += float(loss.detach()) * (scale if scale is not None else 1.0)
            state = detach_state(state)
        return state

    @staticmethod
    def _new_metrics():
        return dict.fromkeys(('loss', 'byte_ce_sum', 'correct', 'positions', 'evidence_ce_sum', 'evidence_correct',
                              'evidence_targets', 'retrieval_ce_sum', 'retrieval_targets', 'path_hits', 'gold_targets'), 0)

    @staticmethod
    def _summary(m: dict) -> dict:
        out = {'loss': m['loss'], 'positions': m['positions'],
               'byte_ce': m['byte_ce_sum'] / max(m['positions'], 1),
               'byte_accuracy': m['correct'] / max(m['positions'], 1)}
        out['bits_per_byte'] = out['byte_ce'] / math.log(2)
        if m['evidence_targets']:
            out['evidence_ce'] = m['evidence_ce_sum'] / m['evidence_targets']
            out['evidence_accuracy'] = m['evidence_correct'] / m['evidence_targets']
        if m['gold_targets']:
            out['path_recall'] = m['path_hits'] / m['gold_targets']
        if m['retrieval_targets']:
            out['retrieval_ce'] = m['retrieval_ce_sum'] / m['retrieval_targets']
        return out

    # ------------------------------------------------------------------ steps
    def backward(self, batches) -> dict:
        """Accumulate gradients of the mean micro-batch loss (no optimizer step)."""
        self.dense.zero_grad(set_to_none=True)
        if self.sparse is not None:
            self.sparse.zero_grad(set_to_none=True)
        metrics = self._new_metrics()
        disable = frozenset(self.config.disable)
        with deterministic_algorithms(self.config.deterministic), ablated(self.tower, disable):
            for batch in batches:
                self._run(batch, 1.0 / len(batches), metrics, disable)
        return self._summary(metrics)

    def step(self, batches) -> dict:
        """One optimizer step; ``len(batches)`` is the gradient accumulation factor."""
        report = self.backward(batches)
        norm = clip_gradients(self.parameters, self.config.grad_clip)
        need(math.isfinite(norm), 'non-finite gradient')
        with deterministic_algorithms(self.config.deterministic):
            self.dense.step()
            if self.sparse is not None:
                self.sparse.step()
        self.step_count += 1
        report.update(grad_norm=norm, step=self.step_count)
        return report

    @torch.no_grad()
    def evaluate(self, batches, disable=()) -> dict:
        """Held-out measurement; ``disable`` adds ablations to the training configuration's."""
        need(set(disable) <= set(ABLATIONS), f'unknown ablation; known: {sorted(ABLATIONS)}')
        disable = frozenset(self.config.disable) | frozenset(disable)
        metrics = self._new_metrics()
        with ablated(self.tower, disable):
            for batch in batches:
                self._run(batch, None, metrics, disable)
        metrics['loss'] /= max(len(batches), 1)
        return self._summary(metrics)

    def memory_report(self) -> dict:
        """Process memory plus the bytes held by parameters and optimizer state."""
        optimizer = 0
        for opt in (self.dense, self.sparse):
            if opt is None:
                continue
            for state in opt.state.values():
                optimizer += sum(v.numel() * v.element_size() for v in state.values() if torch.is_tensor(v))
        return {**process_memory(), 'optimizer_state_bytes': optimizer,
                'parameter_bytes': sum(p.numel() * p.element_size() for p in self.tower.parameters())}

    def gradient_report(self) -> dict:
        """Gradient norm per trainable parameter (None when absent)."""
        report = {}
        for name, p in self.tower.named_parameters():
            if not p.requires_grad:
                continue
            g = p.grad
            if g is not None and g.is_sparse:
                g = g.to_dense()
            report[name] = None if g is None else float(g.norm())
        return report

    # ------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict:
        model = cpu_state(self.tower)
        return {'schema': SCHEMA, 'config': dataclasses.asdict(self.config), 'tower_config': self.tower.config.to_dict(),
                'model': model, 'state_sha256': state_digest(model), 'dense': self.dense.state_dict(),
                'sparse': None if self.sparse is None else self.sparse.state_dict(), 'step': self.step_count}

    def save(self, path) -> str:
        payload = self.state_dict()
        torch.save(payload, path)
        return payload['state_sha256']

    @classmethod
    def load(cls, path, tower=None) -> 'Trainer':
        from .tower import UnifiedTower
        payload = torch.load(path, map_location='cpu', weights_only=True)
        need(payload.get('schema') == SCHEMA, 'not a unified trainer checkpoint')
        need(state_digest(payload['model']) == payload['state_sha256'], 'checkpoint state digest mismatch')
        config = TowerConfig.from_dict(payload['tower_config'])
        if tower is None:
            tower = UnifiedTower(config)
        need(tower.config == config, 'tower configuration differs from the checkpoint')
        tower.load_weights(payload['model'])
        trainer = cls(tower, TrainingConfig(**payload['config']))
        trainer.dense.load_state_dict(payload['dense'])
        if trainer.sparse is not None:
            trainer.sparse.load_state_dict(payload['sparse'])
        trainer.step_count = payload['step']
        return trainer

    def close(self):
        """Return the tower to frozen evaluation (controlled transition)."""
        return self.tower.seal_inference()
