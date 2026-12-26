"""RelationalConfig: the learnable relational substrate of a tower (``TowerConfig.relational``).

``None`` (the default) builds no relational parameters and leaves the tower as
R11 built it. A configured substrate is neutral until trained: every output head
is zero and every router logit is zero, so a relational action equals the direct
action bit for bit.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contracts import RELATIONSHIPS
from .extension import ExtensionConfig
from .memory import MemoryConfig

SUBSTRATES = ('dense', 'sparse', 'hybrid')
EXPERT_FACULTIES = ('orient', 'observe', 'decide', 'act')       # geometry and temporal stay dense
NAMESPACE = 'CTXT:ns0'
# R14E: 'message' adds a second-hop correction message of its own; 'from_neutral' anchors the second
# refinement on the direct latent instead of the first refinement; 'content' supervises the second page's value
# from the second correction in training
SECOND_HOPS = ('message', 'from_neutral', 'content')


@dataclass(frozen=True)
class RelationalConfig:
    substrate: str = 'dense'
    sparse: tuple = ('decide',)          # faculties with expert banks when substrate == 'hybrid'
    width: int = 64
    dense_hidden: int = 128              # SwiGLU width of a dense faculty block (matches the expert bank)
    experts: int = 4
    expert_hidden: int = 32
    top_k: int = 2
    register_width: int = 64
    max_hops: int = 2
    temperature: float = 20.0
    integrate_cap: float = 1.0        # the integration correction stays within this multiple of RMS(z)
    evidence_cap: float = 1.0         # the evidence handed to APRA within this multiple of RMS(h)
    stimulus_cap: float = 1.0         # a stimulation within this multiple of the input embedding's RMS
    gate_bias: float = -3.0           # publication gates start closed, so published results persist            # training relaxation of page selection
    cursor: int = 24                     # value byte read from the selected page
    namespace: str = NAMESPACE           # 8-byte cue of the resident context
    relationships: tuple = tuple(n for n in RELATIONSHIPS if n != 'observe.stimulate')
    extension: ExtensionConfig | None = None          # R13 relationships; None is exactly R12
    memory: MemoryConfig | None = None                # R14 explicit memory control; None is exactly R13
    second_hop: str | None = None                     # R14E successor of the second hop; None is exactly R13
    interface_calibration: str | None = None          # R14I: 'bounded' learned input gains; None is exactly R13

    def __post_init__(self):
        if isinstance(self.extension, dict):
            object.__setattr__(self, 'extension', ExtensionConfig(**self.extension))
        if isinstance(self.memory, dict):
            object.__setattr__(self, 'memory', MemoryConfig(**self.memory))
        object.__setattr__(self, 'sparse', tuple(self.sparse))
        object.__setattr__(self, 'relationships', tuple(self.relationships))
        if self.substrate not in SUBSTRATES:
            raise ValueError(f'substrate in {SUBSTRATES}')
        if not set(self.sparse) <= set(EXPERT_FACULTIES):
            raise ValueError(f'expert faculties in {EXPERT_FACULTIES}')
        if not set(self.relationships) <= set(RELATIONSHIPS):
            raise ValueError('unknown relationship')
        if self.interface_calibration not in (None, 'bounded'):
            raise ValueError('interface calibration')
        if self.width < 8 or self.dense_hidden < 1 or self.experts < 2 or self.expert_hidden < 1 \
                or not 1 <= self.top_k <= self.experts or self.register_width < 1 or not 1 <= self.max_hops <= 4 \
                or not self.temperature > 0 or not 24 <= self.cursor < 32 or len(self.namespace.encode()) != 8:
            raise ValueError('invalid relational geometry')
        if self.extension is not None and self.extension.relationships and self.expert_faculties():
            raise ValueError('extension relationships are computed by dense faculty blocks')
        if self.extension is not None and 'observe.stimulate' in self.relationships \
                and {'orient.lookup', 'decide.lookup'} & set(self.extension.relationships):
            raise ValueError('evidence stimulation is defined for the learned query, not operand lookups')
        if self.memory is not None and (self.expert_faculties() or 'observe.stimulate' in self.relationships):
            raise ValueError('explicit memory is computed by dense faculties and not combined with evidence '
                             'stimulation')

        if self.second_hop not in (None, *SECOND_HOPS):
            raise ValueError(f'second_hop in {SECOND_HOPS}')

    def expert_faculties(self) -> tuple:
        if self.substrate == 'sparse':
            return EXPERT_FACULTIES
        if self.substrate == 'hybrid':
            return self.sparse
        return ()

    def enabled(self, relation: str) -> bool:
        return relation in self.relationships
