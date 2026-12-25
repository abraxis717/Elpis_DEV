"""UnifiedTower: the canonical Elpis PyTorch module hierarchy.

UnifiedTower *is* the consolidated OODA model (``ooda_dev.OODAModel``), so the
qualified parameter names (``core.*``, ``harp.*``), its authority/generation
contract, inference plans and Session work unchanged. On top of it, this class
owns the remaining tower components exactly once:

    geometry   Sophontic protected conditioning (deterministic key buffer and a
               zero-initialised learned temporal code)
    evidence   optional APRA evidence recurrence with its address bank
    lexical    optional n-gram / PLE fusion before the ERSA mixer
    experts    optional shared routed expert substrate (bounded residual sites)
    relational optional faculty-specific relational substrate (``elpis_unified.relational``);
               it acts only through the relational policy, never on the direct path

Ownership rules: learned parameters live here and nowhere else; recurrent
state, resident context, temporal records, typed state and accounting belong to
state objects and sessions and never enter ``state_dict``. Fresh
initialization is deterministic per component (enabling an optional component
does not change the weights of the others). Fresh weights are not checkpoint
parity.
"""
from __future__ import annotations

import contextlib
import functools
import warnings
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from elpis_ooda.runtime import Core, need
from ooda_dev.apra import refine_state
from ooda_dev.harp import Observe
from ooda_dev.model import OODAModel

from .carrier import CorrectedCarrier
from .config import DIM, TowerConfig
from .evidence import EvidenceRefiner
from .experts import ExpertSubstrate
from .geometry import GeometricConditioner
from .lexical import LexicalFusion

CHUNK = 64          # ERSA admission chunk of the qualified core
HARP_PAGES = 16     # bounded candidate geometry of the HARP hierarchy


def component_seed(seed: int, name: str) -> int:
    raw = hashlib.sha256(f'elpis-unified-init/1|{seed}|{name}'.encode()).digest()
    return int.from_bytes(raw[:8], 'little') >> 1


@contextlib.contextmanager
def seeded(seed: int, name: str):
    """Deterministic module construction that leaves the caller's RNG untouched."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(component_seed(seed, name))
        yield


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()


class UnifiedTower(OODAModel):
    def __init__(self, config: TowerConfig | None = None):
        config = config or TowerConfig()
        with seeded(config.seed, 'core'):
            core = Core()
        with seeded(config.seed, 'harp'):
            harp = Observe()
        super().__init__(core, harp)          # also installs harp.resident (bounded carrier)
        harp.resident = CorrectedCarrier()    # the successor carrier: seal() keeps reads exact
        self.config = config
        self.geometry = GeometricConditioner(config.geometry)
        self.evidence = None
        if config.evidence is not None:
            with seeded(config.seed, 'evidence'):
                self.evidence = EvidenceRefiner(config.evidence)
            self.evidence.reset_from_seed(component_seed(config.seed, 'evidence-reset'))
        self.lexical = None
        if config.lexical is not None:
            with seeded(config.seed, 'lexical'):
                self.lexical = LexicalFusion(config.lexical)
            self.lexical.reset_from_seed(component_seed(config.seed, 'lexical-reset'))
        self.experts = None
        if config.experts is not None:
            with seeded(config.seed, 'experts'):
                self.experts = ExpertSubstrate(config.experts)
            self.experts.reset_from_seed(component_seed(config.seed, 'experts-reset'))
        self.relational = None
        if config.relational is not None:
            from .relational.substrate import RelationalSubstrate, second_hop_module
            with seeded(config.seed, 'relational'):
                self.relational = RelationalSubstrate(config.relational)
            if config.relational.extension is not None:       # its own stream: R12 weights are unchanged
                from .relational.extension import Extension
                with seeded(config.seed, 'relational-r13'):
                    self.relational.extension = Extension(config.relational)
            if config.relational.second_hop in ('message', 'content'):
                with seeded(config.seed, 'relational-r14-hop2'):
                    self.relational.second_hop = second_hop_module(config.relational)
            if config.relational.memory is not None:          # R14 controller, again its own stream
                from .relational.memory_control import MemoryController
                with seeded(config.seed, 'relational-r14'):
                    self.relational.memory = MemoryController(config.relational.width, config.relational.memory)
        self.authority.capture()

    # ------------------------------------------------------------- placement
    @property
    def device(self) -> torch.device:
        return self.core.backbone.embed.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.core.backbone.embed.weight.dtype

    def placements(self) -> set:
        """Distinct (device, dtype) of every floating parameter and buffer."""
        tensors = list(self.parameters()) + [b for b in self.buffers() if b.is_floating_point()]
        return {(str(t.device), t.dtype) for t in tensors}

    # -------------------------------------------------------- recurrent state
    def new_state(self, batch: int = 1):
        """Recurrent ERSA state (cells, conv tails, position) plus lexical history."""
        state = self.core.backbone.new_state(batch)
        state.history = None if self.lexical is None else self.lexical.new_history(batch, self.device)
        return state

    def encode_bytes(self, x: torch.Tensor, state) -> torch.Tensor:
        """Orient: at most 64 new bytes per call, returns ``[B, T, 128]``."""
        m = self.core.backbone
        memory = self.memory_policy()
        if memory is not None and memory.policy != 'augment':   # R14: the byte step under the authority policy
            need(x.ndim == 2 and 0 < x.shape[1] <= CHUNK and x.shape[0] == state.batch, 'byte geometry')
            from .relational.memory import byte_step
            plan = getattr(self, '_memory_plan', None)
            if plan is not None and plan[0] == self.authority.generation and x.shape == (1, 1) \
                    and not torch.is_grad_enabled() and getattr(state, 'protect', None) is None:
                self._guard()                               # the traced partitioned step (bit-identical)
                h, cells, tails = plan[1](m.embed(x), state.cells[0], state.tails[0])
            else:
                h, cells, tails = byte_step(self, m.embed(x), state.cells[0], state.tails[0], memory,
                                            getattr(state, 'protect', None))
            state.cells, state.tails = [cells], [tails]
            state.position += x.shape[1]
            return self.expert('orient', h)
        if self.lexical is None or not self.lexical.enabled:
            z = m.encode(x, state)
            if self.lexical is not None:
                state.history = self.lexical.next_history(x, state.history)
            return self.expert('orient', z)
        need(x.ndim == 2 and 0 < x.shape[1] <= CHUNK and x.shape[0] == state.batch, 'byte geometry')
        z = m.embed(x)
        z, state.history = self.lexical(z, x, state.history)
        z, cells, tails = m.blocks[0](z, state.cells[0], state.tails[0])
        state.cells, state.tails = [cells], [tails]
        state.position += x.shape[1]
        return self.expert('orient', z)

    def encode(self, x, state):
        """``OODAModel.encode`` contract, through the tower's orientation (lexical, experts)."""
        if not hasattr(state, 'history'):
            state.history = None if self.lexical is None else self.lexical.new_history(state.batch, self.device)
        return self.encode_bytes(x, state)

    def encode_byte(self, x, state):
        """Traced T=1 specialization while it is exact; the tower orientation otherwise."""
        if self.lexical is None and not self.modulated() and not self.memory_partitions_bytes():
            return super().encode_byte(x, state)
        need(x.ndim == 2 and x.shape == (state.batch, 1), 'single-byte geometry')
        return self.encode(x, state)

    def install_inference_plan(self):
        """The traced canonical plan and, under a partitioned authority policy, a traced byte step for it."""
        plan = super().install_inference_plan()
        self._memory_plan = None
        memory = self.memory_policy()
        if memory is not None and memory.policy == 'partition':
            self._memory_plan = (self.authority.generation, self._trace_memory_step(memory))
        return plan

    def retire_inference_plan(self):
        super().retire_inference_plan()
        self._memory_plan = None

    def _trace_memory_step(self, memory):
        from .relational.memory import byte_step
        state = self.new_state(1)
        z = self.core.backbone.embed(torch.zeros(1, 1, dtype=torch.long, device=self.device))
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter('ignore', torch.jit.TracerWarning)
            return torch.jit.trace(lambda a, b, c: byte_step(self, a, b, c, memory),
                                   (z, state.cells[0], state.tails[0]), check_trace=False)

    def memory_policy(self):
        """The R14 explicit-memory configuration, if any."""
        return None if self.relational is None else self.relational.config.memory

    def memory_partitions_bytes(self) -> bool:
        """Whether byte steps differ from the canonical block (policies ``partition`` and ``override``)."""
        memory = self.memory_policy()
        return memory is not None and memory.policy != 'augment'

    # ------------------------------------------------------------- experts
    def expert(self, site: str, target: torch.Tensor, source: torch.Tensor | None = None) -> torch.Tensor:
        return target if self.experts is None else self.experts.apply(site, target, source)

    def finish(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Cross-component residual: the APRA latent conditioned on the orientation."""
        return self.expert('cross', z, h)

    def hop_transform(self):
        """Per-hop APRA expert for the evidence recurrence, or None."""
        if self.experts is None or not self.experts.enabled('decide'):
            return None
        return functools.partial(self.expert, 'decide')

    def orient(self, x: torch.Tensor, state, chunk: int = CHUNK) -> torch.Tensor:
        need(0 < chunk <= CHUNK, 'chunk bound')
        return torch.cat([self.encode_bytes(x[:, i:i + chunk], state) for i in range(0, x.shape[1], chunk)], 1)

    # ------------------------------------------------------------ Observe (HARP)
    def hierarchy(self, pages: torch.Tensor):
        """Keys, values and group keys of 16 admitted pages (one HARP page encoding)."""
        need(pages.shape == (HARP_PAGES, 32), 'bounded candidate geometry')
        harp = self.harp
        mask = (torch.arange(32, device=pages.device)[None, :] < 24).expand_as(pages)
        keys = F.normalize(harp.encode_page(pages, mask), dim=-1).reshape(4, 4, 32)
        values = harp.encode_evidence(pages).reshape(4, 4, DIM)
        return keys, values, F.normalize(keys.mean(1), dim=-1)

    def hierarchy_batch(self, pages: torch.Tensor):
        """``hierarchy`` for ``[B,16,32]`` page sets in one encoding pass: keys ``[B,4,4,32]``,
        values ``[B,4,4,128]``, group keys ``[B,4,32]``."""
        need(pages.ndim == 3 and pages.shape[1:] == (HARP_PAGES, 32), 'bounded candidate geometry')
        batch, flat, harp = len(pages), pages.reshape(-1, 32), self.harp
        mask = (torch.arange(32, device=pages.device)[None, :] < 24).expand_as(flat)
        keys = F.normalize(harp.encode_page(flat, mask), dim=-1).reshape(batch, 4, 4, 32)
        values = harp.encode_evidence(flat).reshape(batch, 4, 4, DIM)
        return keys, values, F.normalize(keys.mean(2), dim=-1)

    def retrieve(self, h: torch.Tensor, hierarchy):
        """HARP hierarchical readout for ``h [N,128]`` -> (code, group scores, leaf scores)."""
        keys, values, groups = hierarchy
        q = self.harp.project_query(h)
        group_scores = q @ groups.T
        leaf_scores = torch.einsum('bd,gld->bgl', q, keys)
        weights = group_scores.softmax(-1)[..., None] * leaf_scores.softmax(-1)
        return torch.einsum('bgl,gld->bd', weights, values), group_scores, leaf_scores

    def retrieve_sequence(self, h: torch.Tensor, pages: torch.Tensor):
        """Retrieval for every position of ``h [B,T,128]``; pages ``[16,32]`` or ``[B,16,32]``."""
        batch, length, dim = h.shape
        if pages.ndim == 2:
            code, gs, ls = self.retrieve(h.reshape(-1, dim), self.hierarchy(pages))
        else:                                   # one page set per row, encoded together
            need(pages.shape[0] == batch, 'one page set per batch row')
            keys, values, groups = self.hierarchy_batch(pages)
            q = self.harp.project_query(h.reshape(-1, dim)).reshape(batch, length, -1)
            gs = torch.einsum('btd,bgd->btg', q, groups)
            ls = torch.einsum('btd,bgld->btgl', q, keys)
            weights = gs.softmax(-1)[..., None] * ls.softmax(-1)
            code = torch.einsum('btgl,bgld->btd', weights, values)
        return (code.reshape(batch, length, dim), gs.reshape(batch, length, 4),
                ls.reshape(batch, length, 4, 4))

    # ------------------------------------------------------------ Decide / Act
    def latent(self, h: torch.Tensor, profile: str = 'one', code: torch.Tensor | None = None) -> torch.Tensor:
        """APRA latent of ``Core.decision`` (before Decode); parity-qualified."""
        need(profile in ('one', 'fixed'), 'profile')
        m = self.core.backbone
        c = torch.zeros_like(h) if code is None else code
        q = torch.zeros_like(h) if code is None else m.query(torch.cat((h, h), -1))
        z = self.expert('decide', h + .5 * m.apra(torch.cat((h, c, c * q), -1)))
        if profile == 'fixed':
            d = .5 * self.core.correction(torch.cat((z, z, z), -1))
            z = z + d * (.125 / (_rms(d) / _rms(z))).clamp(max=1.)
        return self.finish(h, z)

    def decide(self, h: torch.Tensor, profile: str = 'one', code: torch.Tensor | None = None) -> torch.Tensor:
        return self.emit(self.latent(h, profile, code))

    def emit(self, z: torch.Tensor) -> torch.Tensor:
        """Canonical (differentiable) Decode of a latent, after the decode-preparation site."""
        return self.core.read(self.expert('decode', z))

    # ------------------------------------------------- inference decision surface
    def modulated(self) -> bool:
        """True when optional learned modulation makes the traced plan inapplicable."""
        return self.experts is not None and self.experts.active()

    def plan_eligible(self, profile: str, code) -> bool:
        return self.plan is not None and profile == 'one' and code is None and not self.modulated()

    def decision(self, h, profile='one', code=None, *, allow_plan: bool = True):
        """Canonical decision; the traced plan serves ('one', no code) exactly as in OODAModel."""
        if allow_plan and self.plan_eligible(profile, code):
            self._guard()
            return self.plan.decision(h)
        if self.modulated():
            return self.act(self.latent(h, profile, code))
        return self.core.decision(h, profile, code)

    def refined_logits(self, h, evidence):
        """Anchored APRA evidence refinement (ooda_dev.apra) through tied Decode."""
        z = refine_state(self.core, h, self.expert('observe', evidence))
        return self.act(self.finish(h, self.expert('decide', z)))

    def act(self, z):
        """Decode preparation and readout of a refined latent."""
        return self.read(self.expert('decode', z))

    # ------------------------------------------------------- APRA evidence hops
    def evidence_refine(self, h, archive, query, **kwargs):
        need(self.evidence is not None, 'evidence refiner not configured')
        return self.evidence.refine(h, self.core.backbone.embed.weight, archive, query,
                                    transform=self.hop_transform(), **kwargs)

    # ------------------------------------------------- geometric conditioning
    def condition(self, state, signal: torch.Tensor):
        """Apply one bounded publication to the recurrent state (protected replacement)."""
        delta = None
        if self.experts is not None and self.experts.enabled('geometry'):
            current = self.geometry.addressed(state.cells[0])            # [B, 4, 32]
            delta = self.experts.residual('geometry', current.flatten(1)).reshape(current.shape)
        state.cells = [self.geometry(state.cells[0], signal, delta)]
        return state

    # ---------------------------------------------------- differentiable forward
    def features(self, x, pages=None, *, state=None, chunk: int = CHUNK, signal=None):
        """Orientation and optional HARP evidence for every position: ``(h, code, scores, state)``.

        Orientation is chunked (algebraically equal to the per-byte recurrence)
        and the HARP pages are encoded once per call, not once per position.
        ``signal`` conditions the incoming state once, at the window boundary.
        """
        need(x.ndim == 2 and x.dtype == torch.long and x.shape[1] > 0, 'byte geometry')
        state = self.new_state(len(x)) if state is None else state
        if signal is not None:
            self.condition(state, signal)
        h = self.orient(x, state, chunk)
        code, scores = None, []
        if pages is not None:
            code, gs, ls = self.retrieve_sequence(h, pages)
            code = self.expert('observe', code)
            for t in range(x.shape[1]):
                scores.extend((gs[:, t], ls[:, t]))
        return h, code, scores, state

    def forward(self, x, pages=None, *, profile: str = 'one', state=None, chunk: int = CHUNK, signal=None):
        """Training forward with the ``OODAModel.forward`` contract:
        ``(logits [B,T,256], [gs_0, ls_0, gs_1, ls_1, ...], state)``.
        """
        h, code, scores, state = self.features(x, pages, state=state, chunk=chunk, signal=signal)
        return self.emit(self.latent(h, profile, code)), scores, state

    # ------------------------------------------------------------ optimizers
    def optimizer_groups(self) -> dict:
        """Disjoint ownership of trainable parameters: dense (AdamW) and sparse (SparseAdam)."""
        sparse_ids = set()
        if self.lexical is not None:
            sparse_ids.add(id(self.lexical.ple.table.weight))
        dense = [p for p in self.parameters() if p.requires_grad and id(p) not in sparse_ids]
        sparse = [p for p in self.parameters() if p.requires_grad and id(p) in sparse_ids]
        return {'dense': dense, 'sparse': sparse}

    # ---------------------------------------------------------- transitions
    def seal_inference(self):
        """Controlled transition to frozen evaluation; captures authority for sessions and plans."""
        self._transition()
        self.eval()
        self.requires_grad_(False)
        self.authority.capture()
        return self

    def move(self, device=None, dtype=None):
        """Controlled device / dtype transition (retires plans, re-captures authority)."""
        self._transition()
        self.to(device=device, dtype=dtype)
        self.authority.capture()
        return self
