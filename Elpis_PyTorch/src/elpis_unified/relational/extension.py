"""R13 relationships over the R12 substrate: stimulation of the frozen recurrence, operand lookups,
retention and recall of byte operands.

Everything here is optional. A ``RelationalConfig`` without an ``extension`` builds no extension
parameter, and its execution is the R12 arithmetic unchanged. Extension parameters are created in
their own initialization stream after the R12 substrate, so an extended tower's R12 parameters equal
those of the unextended one.

An *operand* is a short byte string (an identity) that a relationship moves between faculties:

    window span   a run of 1..``span_length`` recent bytes ending ``offset`` positions back
    value field   bytes 24..31 of a retrieved resident page, up to the first zero
    register      the operand the drone retained earlier

A lookup turns an operand into the key of a resident page with the frozen HARP page encoder: the
query page is the configured namespace followed by the operand in the key field, encoded with the
same mask as resident keys. The query handed to the frozen read is that key lifted through the
pseudo-inverse of the frozen query projection, so ``project_query`` returns it exactly and the read
(exact cue match, ranking by key similarity, value byte) is unchanged. Identity generalization then
comes from the shared encoder; what is learned is which operand to look up, and when.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .contracts import Relationship

KEY_FIELD = (8, 24)          # key bytes of a resident page (after the 8-byte cue)
VALUE_FIELD = (24, 32)

# relationship -> (source faculty, heads {name: width; 0 = substrate width, 'span' = operand sources})
RELATIONSHIPS = {
    'orient.stimulate': ('orient', {'orient.stimulate': 128, 'orient.stimulate.gate': 1}),
    'orient.lookup': ('orient', {'orient.lookup': 'sources'}),
    'decide.lookup': ('decide', {'decide.lookup': 'sources2'}),
    'orient.retain': ('orient', {'orient.retain.gate': 1}),
    'observe.retain': ('observe', {'observe.retain.gate': 1}),
    'state.operand': ('state', {'state.operand': 0}),
    'state.copy': ('orient', {'state.copy.gate': 1}),           # the orientation proposes the copy
    'orient.evolve': ('orient', {}),                               # no parameters: the frozen recurrence itself
}
PURPOSE = {
    'orient.stimulate': 'feed a function of the orientation into the next recurrent input, to hold information '
                        'in the frozen recurrence',
    'orient.lookup': 'choose which operand (window span, register or the R12 learned query) to look up',
    'decide.lookup': 'choose the second-hop operand (retrieved value field, register, window span or learned)',
    'orient.retain': 'keep the looked-up window operand in the register',
    'observe.retain': "keep the retrieved page's value operand in the register",
    'state.operand': "interpret the register operand's byte code during a decision",
    'state.copy': "copy the register operand's embedding into the decision latent",
    'orient.evolve': 'apply the pending stimulation at once, as a byte-free transition of the frozen recurrence, '
                     'instead of adding it to the next byte',
}


def _r(name, source, destination, payload, ownership, differentiable, validity, cost, test):
    return Relationship(name, source, destination, PURPOSE[name], payload, ownership, differentiable, validity, cost,
                        test)


# the same declaration as the R12 relationships carry (contracts.RELATIONSHIPS)
SPECS = {r.name: r for r in (
    _r('orient.stimulate', 'orient', 'orient', 'value (128-d) and gate from the orientation h; added to the next '
       'input embedding, capped', 'ERSA state: the drone', 'continuous',
       'applied at the next recurrent step only; protected columns unchanged', '1 head pass and 1 serial step',
       'register and delayed recall with the recurrence intact against neutralized'),
    _r('orient.lookup', 'orient', 'observe', 'one logit per operand source (learned query, window spans, register) '
       'from h and the recent byte window', 'window: the drone; register: the drone', 'relaxed',
       'a span must lie inside the window; an empty register reads nothing; the resident read validates as R12',
       '1 head pass; per source an encoder pass (cached) and 1 read', 'unseen-identity retrieval accuracy'),
    _r('decide.lookup', 'decide', 'observe', 'one logit per second source (learned, value field, register, spans) '
       'from the correction, hypothesis and h', 'hypothesis; register: the drone', 'relaxed',
       'the value field must be non-empty; only after a continuation', '1 head pass and 1 read',
       'two-hop accuracy on unseen identities'),
    _r('orient.retain', 'orient', 'state', 'gate and span choice: keep a window operand in the register',
       'register: the drone', 'relaxed', 'write iff the span is valid and logit > 0; tagged with revisions',
       '1 head pass', 'recall-then-lookup accuracy'),
    _r('observe.retain', 'observe', 'state', 'gate: keep the retrieved page value operand (bytes 24..31)',
       'register: the drone', 'relaxed', 'only after a retrieval not itself sourced from the register; tagged with '
       'revisions', '1 head pass', 'retain-then-use accuracy'),
    _r('state.operand', 'state', 'act', 'the retained operand as its frozen byte codes, added to the recall message',
       'register: the drone', 'continuous', 'register tags match the current revisions', '1 head pass',
       'accuracy of decisions depending on the retained identity'),
    _r('state.copy', 'state', 'act', 'gate from h: add the retained single-byte operand embedding (RMS-matched) to '
       'the decision latent', 'register: the drone', 'continuous', 'register tags match; gate > 0', '1 head pass',
       'copy-type recall accuracy'),
    _r('orient.evolve', 'orient', 'orient', 'the pending stimulation payload (capped against the frozen embedding '
       'RMS) applied as a byte-free latent-input transition of the frozen recurrence', 'ERSA state: the drone',
       'continuous', 'at most once per position; dropped if the context, epoch or generation changed; no position '
       'advance', '1 recurrent step, no channel block unless a reflection asks for the orientation',
       'recall with internal transitions; state unchanged when ablated'),
)}


@dataclass(frozen=True)
class ExtensionConfig:
    relationships: tuple = ()
    stimulus_control: str | None = None      # 'fixed' | 'random': controls that replace learned stimulation
    stimulate_gate_bias: float = 0.0
    retain_gate_bias: float = -3.0
    span_offsets: int = 2                    # window spans ending 0..span_offsets-1 bytes back
    span_length: int = 3                     # window spans of 1..span_length bytes
    window: int = 4                          # recent byte embeddings the lookup heads read
    candidate_limit: int = 64                # exact candidates per cue the successor read ranks
    fixed_sources: tuple = ()                # control: the first and second operand source, always
    random_selection: bool = False           # control: sources and retention gates drawn at random
    verify_top_k: int = 0                    # R14F: among the top ranked, the first page whose key bytes are the
                                             # operand's (0: the ranking alone decides, as R13)

    def __post_init__(self):
        object.__setattr__(self, 'relationships', tuple(self.relationships))
        if not set(self.relationships) <= set(RELATIONSHIPS):
            raise ValueError(f'extension relationships in {tuple(RELATIONSHIPS)}')
        object.__setattr__(self, 'fixed_sources', tuple(self.fixed_sources))
        if self.stimulus_control not in (None, 'fixed', 'random'):
            raise ValueError('stimulus control is fixed or random')
        if self.fixed_sources and (len(self.fixed_sources) != 2 or self.fixed_sources[0] not in self.sources()
                                   or self.fixed_sources[1] not in self.sources2()):
            raise ValueError('fixed sources name one of sources() and one of sources2()')
        if not (1 <= self.span_offsets <= 4 and 1 <= self.span_length <= 8 and 1 <= self.window <= 8
                and self.candidate_limit >= 1 and self.verify_top_k >= 0):
            raise ValueError('extension geometry')

    def enabled(self, relation: str) -> bool:
        return relation in self.relationships

    def stimulates(self) -> bool:
        return self.enabled('orient.stimulate') or self.stimulus_control is not None

    def spans(self) -> list:
        """``(offset, length)`` of the window operands."""
        return [(o, n) for o in range(self.span_offsets) for n in range(1, self.span_length + 1)]

    def sources(self) -> list:
        """Operand sources of the first lookup: the R12 learned query, window spans, the register."""
        return ['learned'] + [f'span{o}.{n}' for o, n in self.spans()] + ['register']

    def sources2(self) -> list:
        return ['learned', 'value', 'register'] + [f'span{o}.{n}' for o, n in self.spans()]


class Extension(nn.Module):
    """The extension parameters: per relationship an embedding and a head, plus the window and operand
    input interfaces. Each relationship runs its source faculty's inputs, block and norm (dense)."""

    def __init__(self, config):
        super().__init__()
        ext, w = config.extension, config.width
        self.ext = ext
        relations = ext.relationships
        self.embeddings = nn.ParameterDict()
        self.heads = nn.ModuleDict()
        self.inputs = nn.ModuleDict()
        if {'orient.lookup', 'orient.retain', 'decide.lookup'} & set(relations):
            size = 128 * ext.window
            self.inputs['window'] = nn.Sequential(nn.RMSNorm(size, eps=1e-6), nn.Linear(size, w, bias=False))
        if {'state.operand', 'state.copy'} & set(relations):
            self.inputs['operand'] = nn.Sequential(nn.RMSNorm(128, eps=1e-6), nn.Linear(128, w, bias=False))
        for name in relations:
            _, heads = RELATIONSHIPS[name]
            if not heads:
                continue
            key = name.replace('.', '_')
            embedding = nn.Parameter(torch.zeros(w))
            nn.init.normal_(embedding, std=0.02)
            self.embeddings[key] = embedding
            for head, size in heads.items():
                if size == 'sources':
                    size = len(ext.sources())
                elif size == 'sources2':
                    size = len(ext.sources2())
                elif size == 0:
                    size = w
                if head == 'orient.retain.gate':
                    size = 1 + len(ext.spans())         # the gate and the span it keeps
                module = nn.Linear(w, size)
                nn.init.zeros_(module.weight)
                bias = 0.0
                if head == 'orient.stimulate.gate':
                    bias = ext.stimulate_gate_bias
                elif head.endswith('retain.gate') or head == 'state.copy.gate':
                    bias = ext.retain_gate_bias
                nn.init.constant_(module.bias, bias)
                if head == 'orient.retain.gate':
                    with torch.no_grad():
                        module.bias[1:] = 0.0
                self.heads[head.replace('.', '_')] = module

    def emit(self, faculty, relation: str, values: dict) -> dict:
        """``{head: output}`` of one extension relationship computed on ``faculty`` (a ``FacultySubstrate``).

        ``values`` holds the faculty's own inputs and any of the extension inputs (``window``,
        ``operand``); leading shapes are preserved."""
        shape = next(iter(values.values())).shape[:-1]
        flat = {k: v.reshape(-1, v.shape[-1]) for k, v in values.items()}
        projected = sum(faculty.inputs[name](flat[name]) for name in faculty.inputs if name in flat)
        for name in self.inputs:
            if name in flat:
                projected = projected + self.inputs[name](flat[name])
        x = projected + self.embeddings[relation.replace('.', '_')]
        rep = x + faculty.block(faculty.norm(x), 0)
        out = {}
        for head in RELATIONSHIPS[relation][1]:
            y = self.heads[head.replace('.', '_')](rep)
            out[head] = y.reshape(*shape, y.shape[-1])
        return out

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
