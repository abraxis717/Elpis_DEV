"""R11E: the independent reference protocol (brief section 7).

Up to R11D every truth was drawn by the generator that also produced the observations. R11E adds a track in
which the reference value of a quantity is determined independently of the procedures that produce the
evidence and of the decision procedures that use it. This module holds the protocol: identities, the
reference record of brief section 7.4, the refusals, the labels and the ingestion contract for measured data.
The computational quantities, procedures and faults are in ``integration.reference_bench``.

Identity
--------
``identity(fn)`` names a procedure by module, qualified name and the SHA-256 of its source text, and
``quantity_digest`` names a quantity by the SHA-256 of its canonical definition. A digest establishes identity,
not correctness: it says which procedure produced a value, never that the value is right.

Reference record (``ReferenceRecord``; every field of brief section 7.4)
--------------------------------------------------------------------------
* quantity: the digest of the quantity's definition;
* sources: the identities of the procedures under test (the evidence procedures and the decision procedure);
* reference: the identity of the procedure that determines the reference value;
* independence: why the reference does not depend on the procedures under test;
* procedure: how the reference value is computed or measured;
* kind and enclosure (the reference uncertainty): EXACT (lower == upper), CERTIFIED (a rigorous enclosure),
  CALIBRATED (an enclosure that holds with probability at least ``coverage``) or APPROXIMATE (a value without a
  bound, recorded as lower == upper);
* shared: the dependencies that the reference and the procedures under test do share;
* scope: the evaluation scope;
* cross_checks: further determinations of the same quantity by other procedures ((identity, lower, upper), ...).

``check_record`` refuses a record (it returns the problems) when a field is missing; the enclosure is invalid;
the reference, or a cross-check, is a procedure under test (the same implementation is never its own
reference); a shared dependency names a procedure under test; the record is about another quantity (stale or
foreign); a cross-check's enclosure is disjoint from the reference's (REFERENCE_CONFLICT: the reference itself is
in doubt); or the reference is APPROXIMATE, which cannot label anything.

Labels
------
``label(lower, upper, record)`` compares a committed interval with the reference enclosure: CORRECT if the
enclosure lies inside the interval, INCORRECT if they are disjoint, UNRESOLVED_BY_REFERENCE if they overlap
without containment. Reference uncertainty is never resolved in favour of either side. Under a CALIBRATED
reference every label is conditional on its enclosure, which fails with probability at most 1 - coverage;
the number of labels resting on such references is reported with them. Two valid enclosures of one quantity
never give contradictory resolved labels (both contain the true value), so a coarser certified reference can
only leave more labels unresolved. ``label_point_as_exact`` is the unsafe practice the protocol forbids
(an approximate value used as if exact); it exists to measure what that practice does.

Ingestion contract (``IngestionRow``, ``validate_rows``)
-------------------------------------------------------
The repository holds no independently sourced measured quantity with documented reference authority, so the
real-evidence obligation is HOLD (``REAL_EVIDENCE_STATUS``). A future dataset enters this track only through
rows that satisfy the contract: the quantity, unit and value; the declared variance and the basis of that
declaration; the instrument and its calibration record; the reference (identity, kind, enclosure, coverage);
the independence justification and shared dependencies; the acquisition epoch, provenance, licence and the
SHA-256 of the raw record. ``validate_rows`` refuses incomplete or inconsistent rows; it does not, and cannot,
establish that a row is true.
"""
from __future__ import annotations

import hashlib
import inspect
import re
from dataclasses import dataclass
from fractions import Fraction

from .bunnynet.exact import SpecificationError

KINDS = ("EXACT", "CERTIFIED", "CALIBRATED", "APPROXIMATE")
LABELS = ("CORRECT", "INCORRECT", "UNRESOLVED_BY_REFERENCE")
VARIANCE_BASES = ("CALIBRATION_RECORD", "REPLICATE_ANALYSIS", "ANALYTIC", "MANUFACTURER_SPECIFICATION",
                  "CALLER_DECLARED")
REAL_EVIDENCE_STATUS = "HOLD"
REAL_EVIDENCE_REASON = ("no independently sourced measured quantity with documented reference authority is in the "
                        "repository; R11E's references are computational (exact or certified) and its faults are "
                        "injected (semi-real). Natural-world observational validation has not been performed.")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Identity:
    """A procedure's name (module and qualified name) and the SHA-256 of its source text."""

    name: str
    digest: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise SpecificationError("identity.name", "non-empty string")
        if not isinstance(self.digest, str) or not _HEX64.match(self.digest):
            raise SpecificationError("identity.digest", "SHA-256 hex digest")


def identity(fn) -> Identity:
    """The identity of a Python procedure: its qualified name and the digest of its source text."""
    return Identity(f"{fn.__module__}.{fn.__qualname__}", sha256_text(inspect.getsource(fn)))


def quantity_digest(definition: str) -> str:
    if not isinstance(definition, str) or not definition.strip():
        raise SpecificationError("quantity.definition", "non-empty canonical text")
    return sha256_text(definition)


def _fr(x, name: str) -> Fraction:
    if isinstance(x, bool) or not isinstance(x, (int, Fraction)):
        raise SpecificationError(name, "int or Fraction (exact)")
    return Fraction(x)


@dataclass(frozen=True)
class ReferenceRecord:
    quantity: str
    sources: tuple
    reference: Identity
    independence: str
    procedure: str
    kind: str
    lower: Fraction
    upper: Fraction
    shared: tuple
    scope: str
    coverage: Fraction | None = None
    cross_checks: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "lower", _fr(self.lower, "record.lower"))
        object.__setattr__(self, "upper", _fr(self.upper, "record.upper"))
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "shared", tuple(self.shared))
        object.__setattr__(self, "cross_checks", tuple((c[0], _fr(c[1], "cross_check.lower"),
                                                        _fr(c[2], "cross_check.upper")) for c in self.cross_checks))
        if self.coverage is not None:
            object.__setattr__(self, "coverage", _fr(self.coverage, "record.coverage"))

    @property
    def width(self) -> Fraction:
        return self.upper - self.lower


def check_record(record: ReferenceRecord, *, quantity: str, under_test=()) -> tuple:
    """The problems that refuse ``record`` as the reference for ``quantity`` (a digest) when the procedures in
    ``under_test`` (identities) are evaluated; () if it is admissible."""
    if not isinstance(record, ReferenceRecord):
        return ("REFERENCE_RECORD_REQUIRED",)
    out = []
    for name in ("quantity", "independence", "procedure", "scope"):
        v = getattr(record, name)
        if not isinstance(v, str) or not v.strip():
            out.append(f"MISSING_FIELD:{name}")
    if not record.sources or any(not isinstance(s, Identity) for s in record.sources):
        out.append("MISSING_FIELD:sources")
    if not isinstance(record.reference, Identity):
        out.append("MISSING_FIELD:reference")
    if any(not isinstance(s, str) or not s.strip() for s in record.shared):
        out.append("MISSING_FIELD:shared")
    if record.kind not in KINDS:
        out.append("INVALID_KIND")
    if record.lower > record.upper:
        out.append("INVALID_ENCLOSURE")
    if record.kind in ("EXACT", "APPROXIMATE") and record.lower != record.upper:
        out.append(f"{record.kind}_REFERENCE_WITH_WIDTH")
    if record.kind == "CALIBRATED":
        if record.coverage is None or not 0 < record.coverage < 1:
            out.append("CALIBRATED_REFERENCE_WITHOUT_COVERAGE")
    elif record.coverage is not None:
        out.append("COVERAGE_ON_UNCALIBRATED_REFERENCE")
    if record.kind == "APPROXIMATE":
        out.append("APPROXIMATE_REFERENCE_IS_NOT_A_LABEL")
    if record.quantity != quantity:
        out.append("STALE_OR_FOREIGN_QUANTITY")
    tested = [s for s in tuple(under_test) + record.sources if isinstance(s, Identity)]
    names, digests = {s.name for s in tested}, {s.digest for s in tested}
    if isinstance(record.reference, Identity) and (record.reference.name in names
                                                   or record.reference.digest in digests):
        out.append("REFERENCE_IS_UNDER_TEST")
    if any(any(n in s for n in names) for s in record.shared if isinstance(s, str)):
        out.append("SHARES_IMPLEMENTATION_UNDER_TEST")
    for ident, lo, hi in record.cross_checks:
        if not isinstance(ident, Identity) or ident.name in names or ident.digest in digests:
            out.append("CROSS_CHECK_IS_UNDER_TEST")
        elif isinstance(record.reference, Identity) and ident.digest == record.reference.digest:
            out.append("CROSS_CHECK_IS_THE_REFERENCE")
        if lo > hi:
            out.append("INVALID_CROSS_CHECK_ENCLOSURE")
        elif hi < record.lower or record.upper < lo:
            out.append("REFERENCE_CONFLICT")
    return tuple(dict.fromkeys(out))


def label(lower, upper, record: ReferenceRecord) -> str:
    """CORRECT, INCORRECT or UNRESOLVED_BY_REFERENCE for the committed interval [lower, upper]."""
    lower, upper = _fr(lower, "label.lower"), _fr(upper, "label.upper")
    if record.kind == "APPROXIMATE":
        raise SpecificationError("label", "an APPROXIMATE reference labels nothing")
    if lower > upper:
        raise SpecificationError("label", "lower <= upper")
    if lower <= record.lower and record.upper <= upper:
        return "CORRECT"
    if record.upper < lower or upper < record.lower:
        return "INCORRECT"
    return "UNRESOLVED_BY_REFERENCE"


def label_point_as_exact(lower, upper, value) -> str:
    """The forbidden practice, kept to measure it: an approximate value treated as the exact truth."""
    lower, upper, value = _fr(lower, "label.lower"), _fr(upper, "label.upper"), _fr(value, "label.value")
    return "CORRECT" if lower <= value <= upper else "INCORRECT"


# --------------------------------------------------------------------------- ingestion contract (HOLD)

@dataclass(frozen=True)
class IngestionRow:
    """One externally measured value, as a future reference-backed dataset must supply it."""

    dataset: str  # dataset name and version
    row_id: str
    quantity: str  # canonical definition of what is measured
    unit: str
    value: Fraction  # the recorded value, exactly as recorded (decimal strings become exact Fractions)
    variance: Fraction  # declared variance of the measurement error, in unit^2
    variance_basis: str  # one of VARIANCE_BASES
    instrument: str  # identity of the instrument or procedure that produced the value
    calibration: str  # identity of its calibration record, or "NONE"
    reference_identity: str  # identity of the independent reference procedure or instrument
    reference_kind: str  # one of KINDS
    reference_lower: Fraction
    reference_upper: Fraction
    reference_coverage: Fraction | None
    independence: str
    shared: tuple
    acquired: str  # acquisition epoch or timestamp, as recorded
    provenance: str  # archive, publication or custody record
    licence: str
    raw_sha256: str  # SHA-256 of the raw record bytes


def validate_rows(rows, raw: dict | None = None) -> dict:
    """{row_id: problems} for every row with a problem. ``raw`` maps row ids to raw record bytes; when given,
    each row's raw_sha256 is checked against them. Validation establishes completeness and consistency only."""
    problems: dict = {}
    seen = set()
    for r in rows:
        out = []
        if not isinstance(r, IngestionRow):
            problems[repr(r)[:40]] = ["INGESTION_ROW_REQUIRED"]
            continue
        for name in ("dataset", "row_id", "quantity", "unit", "instrument", "calibration", "reference_identity",
                     "independence", "acquired", "provenance", "licence"):
            v = getattr(r, name)
            if not isinstance(v, str) or not v.strip():
                out.append(f"MISSING_FIELD:{name}")
        for name in ("value", "variance", "reference_lower", "reference_upper"):
            if isinstance(getattr(r, name), bool) or not isinstance(getattr(r, name), (int, Fraction)):
                out.append(f"INEXACT_OR_MISSING:{name}")
        if not out:
            if r.variance <= 0:
                out.append("NONPOSITIVE_VARIANCE")
            if r.reference_lower > r.reference_upper:
                out.append("INVALID_REFERENCE_ENCLOSURE")
            if r.reference_kind in ("EXACT", "APPROXIMATE") and r.reference_lower != r.reference_upper:
                out.append(f"{r.reference_kind}_REFERENCE_WITH_WIDTH")
        if r.variance_basis not in VARIANCE_BASES:
            out.append("UNKNOWN_VARIANCE_BASIS")
        elif r.variance_basis == "CALIBRATION_RECORD" and r.calibration == "NONE":
            out.append("CALIBRATION_BASIS_WITHOUT_RECORD")
        if r.reference_kind not in KINDS:
            out.append("INVALID_REFERENCE_KIND")
        elif r.reference_kind == "APPROXIMATE":
            out.append("APPROXIMATE_REFERENCE_IS_NOT_A_LABEL")
        elif r.reference_kind == "CALIBRATED" and (r.reference_coverage is None or not 0 < r.reference_coverage < 1):
            out.append("CALIBRATED_REFERENCE_WITHOUT_COVERAGE")
        elif r.reference_kind != "CALIBRATED" and r.reference_coverage is not None:
            out.append("COVERAGE_ON_UNCALIBRATED_REFERENCE")
        if r.reference_coverage is not None and (isinstance(r.reference_coverage, bool)
                                                 or not isinstance(r.reference_coverage, (int, Fraction))):
            out.append("INEXACT_OR_MISSING:reference_coverage")
        if isinstance(r.reference_identity, str) and r.reference_identity.strip() and \
                r.reference_identity in (r.instrument, r.calibration):
            out.append("REFERENCE_IS_THE_INSTRUMENT_OR_ITS_CALIBRATION")
        if any(isinstance(s, str) and s in (r.instrument,) for s in r.shared):
            out.append("SHARES_THE_INSTRUMENT")
        if not isinstance(r.raw_sha256, str) or not _HEX64.match(r.raw_sha256):
            out.append("MISSING_FIELD:raw_sha256")
        elif raw is not None:
            blob = raw.get(r.row_id)
            if blob is None:
                out.append("RAW_RECORD_MISSING")
            elif hashlib.sha256(blob).hexdigest() != r.raw_sha256:
                out.append("RAW_RECORD_DIGEST_MISMATCH")
        key = (r.dataset, r.row_id)
        if key in seen:
            out.append("DUPLICATE_ROW")
        seen.add(key)
        if out:
            problems[r.row_id if isinstance(r.row_id, str) else repr(r.row_id)] = out
    return problems


__all__ = ["IngestionRow", "Identity", "KINDS", "LABELS", "REAL_EVIDENCE_REASON", "REAL_EVIDENCE_STATUS",
           "ReferenceRecord", "VARIANCE_BASES", "check_record", "identity", "label", "label_point_as_exact",
           "quantity_digest", "sha256_text", "validate_rows"]
