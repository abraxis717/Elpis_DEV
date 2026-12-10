"""Shadow observation of a Tower Session, and the neural-score evidence boundary (R9E).

Shadow mode is the first coupling stage (specification section 13): RALPH watches, the Tower
decides. ``ShadowObserver`` copies the trace of a completed Session cycle through
``tower_contract`` and checks that the Tower clock did not move while it read. It never calls a
Session method, never registers a callback, never touches the APRA ``control`` slot (that slot
is reserved for ``LiveCommit.observe``) and keeps only plain Python, at most ``limit`` records.
It has no learned parameters.

Neural scores are not statistical evidence. ``score_evidence`` refuses to turn a Tower score
into a BunnyNet evidence block unless the caller declares a ``ScoreCalibration``: a linear map
from the score to an observation of a declared design row, a noise variance and a bounded
systematic perturbation, each with a written justification. Even then the result is only
CALIBRATED_BY_DECLARATION: BunnyNet's conclusions become conditional on that declaration, which
RALPH does not check against data. A calibration cannot declare a neural score CLEAN, and the
returned block is not ingested anywhere; the caller decides whether to propose it to a governor.

Anything other than a ``ScoreCalibration`` is refused in its place: a Boolean such as
``verified=True``, a status string, a digest, a provenance object. Every block made here has a
source id starting with ``neural:``, so BunnyNet can revoke all neural-derived evidence by source.
The boundary is enforced in this adapter only: BunnyNet cannot tell where the numbers of an
``EvidenceBlock`` built directly by a caller came from.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from ..bunnynet.contracts import BiasModel
from ..bunnynet.exact import SpecificationError, as_vec, q
from ..bunnynet.provenance import BlockProvenance
from ..bunnynet.sufficient_state import EvidenceBlock
from .tower_contract import NEURAL_SCORE_STATUS, ContractViolation, TraceRecord, clock_of, copy_trace

UNCERTIFIED_EVIDENCE = "UNCERTIFIED_EVIDENCE"
CALIBRATED_BY_DECLARATION = "CALIBRATED_BY_DECLARATION"
NEURAL_SOURCE_PREFIX = "neural:"
SCORE_FIELDS = ("support_logits", "stop_logits")


class NeuralScoreRefused(ValueError):
    """A neural score offered as statistical evidence without a declared calibration."""

    status = UNCERTIFIED_EVIDENCE


class ShadowObserver:
    """Bounded, read-only observer. ``observe`` is called by the host after a cycle returns."""

    def __init__(self, limit: int = 64):
        if type(limit) is not int or limit < 1:
            raise SpecificationError("observer.limit", "positive int")
        self.limit = limit
        self.records: list = []
        self.labels: list = []
        self.dropped = 0

    def observe(self, session, label: str = "") -> TraceRecord:
        before = clock_of(session)
        record = copy_trace(session)
        if clock_of(session) != before or record.clock != before:
            raise ContractViolation("the Tower clock moved during a shadow observation")
        self.records.append(record)
        self.labels.append(str(label))
        if len(self.records) > self.limit:
            self.records.pop(0)
            self.labels.pop(0)
            self.dropped += 1
        return record

    def nbytes(self) -> int:
        return sum(r.nbytes() for r in self.records)

    def summary(self) -> dict:
        return dict(observed=len(self.records) + self.dropped, retained=len(self.records), dropped=self.dropped,
                    nbytes=self.nbytes(), terminations=[r.termination for r in self.records],
                    proof_status=[r.proof_status for r in self.records],
                    score_status=sorted({s.score_status for r in self.records for s in r.steps}))


@dataclass(frozen=True)
class ScoreCalibration:
    """Declared map from a Tower score to one observation z = scale * score + offset.

    The declaration states that z = design_row . xi + eta + eps with Var(eps) = variance and eta
    inside ``bias``. ``field``/``step``/``component`` select the score in a TraceRecord.
    """

    source: str
    design_row: tuple
    variance: Fraction
    bias: BiasModel
    justification: str
    field: str = "support_logits"
    step: int = -1
    component: int = 0
    scale: Fraction = Fraction(1)
    offset: Fraction = Fraction(0)

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source:
            raise SpecificationError("calibration.source", "non-empty str")
        object.__setattr__(self, "design_row", as_vec(self.design_row, "calibration.design_row"))
        variance = q(self.variance, "calibration.variance")
        if variance <= 0:
            raise SpecificationError("calibration.variance", "positive")
        object.__setattr__(self, "variance", variance)
        if not isinstance(self.bias, BiasModel):
            raise SpecificationError("calibration.bias", "a neural score needs a declared BiasModel; it cannot be CLEAN")
        if len(self.bias.directions) != 1:
            raise SpecificationError("calibration.bias", "one observation row")
        if not isinstance(self.justification, str) or not self.justification.strip():
            raise SpecificationError("calibration.justification", "a calibration needs a written justification")
        if self.field not in SCORE_FIELDS:
            raise SpecificationError("calibration.field", f"one of {SCORE_FIELDS}")
        if type(self.step) is not int or type(self.component) is not int:
            raise SpecificationError("calibration.step", "int")
        object.__setattr__(self, "scale", q(self.scale, "calibration.scale"))
        object.__setattr__(self, "offset", q(self.offset, "calibration.offset"))
        if self.scale == 0:
            raise SpecificationError("calibration.scale", "non-zero")


def _score(record: TraceRecord, cal: ScoreCalibration) -> Fraction:
    try:
        step = record.steps[cal.step]
        value = getattr(step, cal.field)
        while isinstance(value, tuple) and len(value) == 1 and isinstance(value[0], tuple):
            value = value[0]
        x = value[cal.component] if isinstance(value, tuple) else value
    except (IndexError, TypeError) as exc:
        raise SpecificationError("calibration.selector", f"no such score: {exc}") from None
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
        raise SpecificationError("calibration.selector", "selected score is not a finite number")
    return Fraction(x)  # exact value of the binary float, no rounding


def score_evidence(record: TraceRecord, calibration: ScoreCalibration | None, *, block_id: str):
    """Return (EvidenceBlock, BlockProvenance, status) or raise NeuralScoreRefused."""
    if not isinstance(record, TraceRecord):
        raise SpecificationError("record", "TraceRecord from tower_contract.copy_trace")
    if calibration is None:
        raise NeuralScoreRefused(f"{NEURAL_SCORE_STATUS}: a Tower score is not statistical evidence without a "
                                 "declared calibration")
    if not isinstance(calibration, ScoreCalibration):
        raise NeuralScoreRefused(f"{NEURAL_SCORE_STATUS}: {type(calibration).__name__} is not a ScoreCalibration; "
                                 "a flag, status, digest or provenance does not calibrate a score")
    z = calibration.scale * _score(record, calibration) + calibration.offset
    block = EvidenceBlock(block_id, NEURAL_SOURCE_PREFIX + calibration.source, (calibration.design_row,),
                          ((calibration.variance,),), (z,))
    return block, BlockProvenance(bias=calibration.bias), CALIBRATED_BY_DECLARATION
