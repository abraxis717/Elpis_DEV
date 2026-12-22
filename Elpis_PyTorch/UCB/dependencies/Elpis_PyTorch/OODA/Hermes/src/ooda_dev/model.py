"""The consolidated unified model root: ONE jointly trainable PyTorch model.

OODAModel owns exactly two learned submodules — the canonical ``Core``
(byte-native ERSA/APRA/Decode backbone plus its learned correction) and the
HARP ``Observe`` module (page encoder, query projection, evidence projection).
There is no second model, no external retrieval service, no shadow parameter
ownership, and no independent optimizer for any component.

Public surface (all documented in ARCHITECTURE.md):

Training path (differentiable, canonical):
    forward(x, pages=None) -> (logits, scores, state)
    train()/eval() go through controlled transitions that advance authority.

Inference path (frozen, authority-guarded):
    encode(x, state)            canonical multi-byte admission (chunked <=64)
    encode_byte(x, state)       exact T=1 transition (plan-dispatched when installed)
    decision(h, profile, code)  canonical Core.decision
    read(z)                     canonical tied Decode readout

Lifecycle:
    install_inference_plan() / retire_inference_plan()
    load_weights(state) / to_device(device) / set_mode(train)  -- controlled transitions
    publish_resident(pages) / retire_resident()                 -- carrier ownership
    note()                                                      -- bounded counters
"""
from __future__ import annotations

import torch
from torch import nn

from .authority import Authority, AuthorityError
from .carrier import ResidentCarrier
from .inference_plan import InferencePlan, PlanError


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


class OODAModel(nn.Module):
    """One root. Core (OBSERVE-recurrence, ORIENT, DECIDE, ACT) + HARP Observe."""

    def __init__(self, core: nn.Module, harp: nn.Module | None = None, *, with_resident: bool = False):
        super().__init__()
        need(isinstance(core, nn.Module), 'core must be a module')
        self.core = core
        self.harp = harp
        self.authority = Authority(self)
        self._plan: InferencePlan | None = None
        self.plans_installed = 0
        self.plans_retired = 0
        self.transitions = 0
        if with_resident:
            need(harp is not None, 'resident carrier requires the HARP module')
            harp.add_module('resident', ResidentCarrier())
        elif harp is not None:
            harp.add_module('resident', ResidentCarrier())

    # ------------------------------------------------------------ property access
    @property
    def resident(self):
        need(self.harp is not None, 'no HARP module')
        r = getattr(self.harp, 'resident', None)
        need(isinstance(r, ResidentCarrier), 'no resident carrier installed')
        return r

    # ------------------------------------------------------ controlled transitions
    def _transition(self):
        """Every controlled mutation advances the generation and retires plans."""
        if self._plan is not None:
            self._plan.retire()
            self._plan = None
            self.plans_retired += 1
        self.authority.advance()
        self.transitions += 1

    def set_mode(self, train: bool, *, trainable: bool | None = None):
        """Idempotent controlled transition: advances the generation only on a real change."""
        changed = bool(self.training != train)
        if trainable is not None:
            current = all(p.requires_grad for p in self.parameters())
            changed = changed or (current != bool(trainable))
        if not changed:
            return self
        self._transition()
        self.train(train)
        if trainable is not None:
            self.requires_grad_(trainable)
        return self

    def load_weights(self, state, *, strict: bool = True):
        self._transition()
        self.load_state_dict(state, strict=strict)
        self.authority.capture()
        return self

    def to_device(self, device):
        self._transition()
        self.to(device)
        self.authority.capture()
        return self

    # ---------------------------------------------------------- authority boundary
    def seal_authority(self):
        """Transaction-boundary full revalidation + re-capture at the current generation."""
        self.authority.revalidate()
        self.authority.capture()
        return self.authority.generation

    # ------------------------------------------------------------ inference plans
    @torch.no_grad()
    def install_inference_plan(self):
        need(not self.training, 'plan install requires eval mode')
        self.authority.revalidate()  # fail closed: refuse to pin drifted weights
        self.authority.capture()
        self._plan = InferencePlan(self, self.authority)
        self.plans_installed += 1
        return self._plan

    def retire_inference_plan(self):
        if self._plan is not None:
            self._plan.retire()
            self._plan = None
            self.plans_retired += 1

    @property
    def plan(self):
        return self._plan

    def _guard(self):
        self.authority.check()
        plan = self._plan
        if plan is not None and plan.generation != self.authority.generation:
            raise AuthorityError('plan bound to a retired generation')

    # ------------------------------------------------------------- inference ops
    @torch.no_grad()
    def encode(self, x, state):
        """Canonical multi-byte encode (chunked <=64). Always canonical arithmetic."""
        return self.core.backbone.encode(x, state)

    def encode_byte(self, x, state):
        """Exact T=1 encode. Plan-dispatched when an active plan exists.

        With a plan installed this is a guarded inference operation (eval, no
        grad). Without a plan it falls back to the canonical encode, which
        remains differentiable for the training path.
        """
        m = self.core.backbone
        need(x.ndim == 2 and x.shape == (state.batch, 1), 'single-byte geometry')
        plan = self._plan
        if plan is not None:
            self._guard()
            z, c, t = plan.encode_step(x, state.cells[0], state.tails[0])
            state.cells = [c]
            state.tails = [t]
            state.position += 1
            return z
        return m.encode(x, state)

    def decision(self, h, profile='one', code=None):
        """Canonical decision. Plan-dispatched only for ('one', None) with a plan."""
        if profile == 'one' and code is None and self._plan is not None:
            self._guard()
            return self._plan.decision(h)
        return self.core.decision(h, profile, code)

    def read(self, z):
        """Tied Decode readout. Plan-dispatched with a plan; canonical otherwise."""
        if self._plan is not None:
            self._guard()
            return self._plan.read(z)
        return self.core.read(z)

    # ------------------------------------------------------ differentiable forward
    def forward(self, x, pages=None):
        """Canonical joint forward used for training and gradient qualification.

        Per position: encode -> optional HARP evidence -> decision('one').
        Returns (logits [B,T,256], hierarchy scores or [], state).
        """
        s = self.core.backbone.new_state(len(x))
        out = []
        scores = []
        for i in range(x.shape[1]):
            h = self.core.backbone.encode(x[:, i:i + 1], s)[:, -1]
            c = None
            if pages is not None:
                c, a, b = self.harp(h, pages)
                scores.extend((a, b))
            out.append(self.core.decision(h, 'one', c))
        return torch.stack(out, 1), scores, s

    # ------------------------------------------------------------------ resident
    @torch.no_grad()
    def publish_resident(self, pages):
        need(self.harp is not None and not self.training, 'resident publication requires frozen eval with HARP')
        self.authority.revalidate()
        gen = self.resident.admit(self.harp, pages, authority=self.authority)
        self.authority.capture()
        return gen

    @torch.no_grad()
    def retire_resident(self):
        self.resident.retire()

    # ---------------------------------------------------------------- counters
    def note(self):
        return {
            'generation': self.authority.generation,
            'transitions': self.transitions,
            'plans_installed': self.plans_installed,
            'plans_retired': self.plans_retired,
            'plan': None if self._plan is None else self._plan.note(),
            'authority': self.authority.note(),
            'parameters': sum(p.numel() for p in self.parameters()),
            'resident': self.resident.note() if self.harp is not None else None,
        }