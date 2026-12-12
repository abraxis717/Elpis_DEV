# R11E reference contract: missing real evidence, ingestion and qualification

**Real-evidence obligation: HOLD.** The repository holds no independently sourced measured quantity with
documented reference authority. `ralph.reference.REAL_EVIDENCE_STATUS` is `"HOLD"`, and nothing in R11
changes it.

This document covers what R11E's reference-backed track established and what it did not, the exact reference
requirements that are missing, the ingestion and qualification contract a future dataset must satisfy, and a
compact specification for that dataset. The code is in `src/ralph/reference.py` (protocol, labels, ingestion
contract) and `src/ralph/integration/reference_bench.py` (the computational track).

## 1. What R11E established, and what it did not

| track | reference | evidence | what it is |
|---|---|---|---|
| POLY: the integral of an integer polynomial on [0, 1] | EXACT. The antiderivative in exact rationals, cross-checked by Boole's rule, which is a separate procedure and exact for degree ≤ 5 | Monte Carlo over CPython's Mersenne Twister, computed exactly | computational reference-backed qualification |
| EXP: the integral of exp(cx) on [0, 1] | CERTIFIED. A Taylor series with a rigorous remainder (width below 10⁻³⁷), cross-checked by (1 + c/m)^m ≤ e^c ≤ (1 − c/m)^−m | Monte Carlo through the platform's binary64 `math.exp`. Every evaluation is checked against a certified enclosure | computational reference-backed qualification |
| fault cells | as above | genuine procedures with injected faults: a mis-scaled generator, a 4-point quadrature that declares itself an MC estimate, a stale result about another quantity, and mirrored copies | semi-real evidence qualification |
| measured quantities | none | none | **HOLD**: no natural-world observational validation |

In the computational track the reference shares no code with the procedures under test, with the decision
procedures, or with BunnyNet. Every reference record lists what is shared: the quantity's definition,
Python's integer and `fractions` arithmetic, and, for EXP, the Taylor series as mathematics. The protocol
refuses a reference that is a procedure under test, whether it is identified by name or by source digest.

## 2. The missing reference requirements

Real evidence needs everything below. The repository supplies none of it.

1. **A measured quantity from outside the repository.** The value must be produced by an instrument or an
   external process, not by code in this repository. Receipts, pinned hashes, frozen manifests and smoke
   outputs are records of the repository's own computations. A hash establishes identity, not correctness,
   and a file is not authoritative because it exists in the repository.
2. **An independent reference for that quantity.** It must come from a different instrument or procedure,
   with a stated uncertainty: kind CALIBRATED with a coverage probability, or CERTIFIED. Its calibration
   chain must not pass through the instrument under test or through that instrument's calibration record.
3. **A declared error model for each measurement.** The declaration needs a basis (`CALIBRATION_RECORD`,
   `REPLICATE_ANALYSIS`, `ANALYTIC` or `MANUFACTURER_SPECIFICATION`) and must be fixed before the reference
   is consulted. `CALLER_DECLARED` is admitted only as what it is: a declaration without support.
4. **Provenance and custody.** This means the acquisition time, the archive or custody record, a licence
   that permits the analysis and the publication of derived results, and the raw record bytes with their
   SHA-256.
5. **An independence statement.** It must list the shared dependencies (operator, environment, standard,
   time) and say why they do not determine both the measurement and the reference.
6. **A held-out split fixed before any evaluation.** Development and evaluation rows must be separated by
   a rule recorded in advance, such as a hash of the quantity's identity.

## 3. Ingestion contract

A row enters the track only as an `IngestionRow`, and `validate_rows` must return no problem for it. Every
value must be exact (`int` or `Fraction`; a loader converts decimal strings to `Fraction`), and floats and
Booleans are refused.

| field | meaning | refused when |
|---|---|---|
| dataset, row_id | dataset name and version; row identity | missing; (dataset, row_id) duplicated |
| quantity, unit | canonical definition of what is measured; unit | missing |
| value | the recorded value, exactly as recorded | not exact |
| variance, variance_basis | declared error variance (unit²) and its basis | not exact or ≤ 0; unknown basis; basis CALIBRATION_RECORD with calibration "NONE" |
| instrument, calibration | identity of the instrument or procedure, and of its calibration record | missing |
| reference_identity | identity of the independent reference | missing; equal to the instrument or its calibration |
| reference_kind, reference_lower, reference_upper, reference_coverage | EXACT, CERTIFIED, CALIBRATED or APPROXIMATE, with its enclosure and, for CALIBRATED only, its coverage | invalid kind; lower > upper; width on EXACT; APPROXIMATE (it labels nothing); CALIBRATED without a coverage in (0, 1); a coverage on any other kind; inexact values |
| independence, shared | why the reference is independent; the shared dependencies | missing; the instrument listed as shared |
| acquired, provenance, licence | acquisition epoch, custody record, licence | missing |
| raw_sha256 | SHA-256 of the raw record bytes | not a digest; raw record missing or with a different digest (when the raw bytes are supplied) |

Validation establishes completeness and consistency, not truth. A complete row whose value is wrong
validates, as a test in `tests/controller/test_r11e_reference.py` shows. Finding wrong values is the job of
the qualification.

## 4. Qualification contract

An admitted dataset is evaluated as R11E's computational track was:

* **Evidence.** Each row becomes one evidence block in BunnyNet, holding the value with its declared
  variance. Its partition is the instrument, and its quantity identity is the SHA-256 of the canonical
  definition. Rows that disagree with the quantity identity are stale or foreign and are dropped.
  Declarations without a supported basis are dropped by the checked approach and reported.
* **Reference record.** Each reference becomes a `ReferenceRecord` with every field of brief §7.4: source
  identities, reference identity, independence justification, procedure, kind and enclosure (the reference
  uncertainty), shared dependencies, evaluation scope and cross-checks. `check_record` must return no problem
  against the identities of the procedures under test, which are the decision procedure and BunnyNet's
  admission.
* **Labels.** CORRECT if the reference enclosure lies inside the committed interval, INCORRECT if the two are
  disjoint, UNRESOLVED_BY_REFERENCE otherwise. An APPROXIMATE reference labels nothing.
* **Reference uncertainty.** With CALIBRATED references every label is conditional on its enclosure. The
  number of labels that could be wrong is at most the number of reference failures, whose expectation is at
  most Σ(1 − coverage). Report miss rates with that bound added in both directions, and report the count of
  labels that rest on CALIBRATED references. Never treat an approximate reference measurement as an exact
  label.
* **Preregistered hypotheses.** These follow R11E's form: valid declarations hold; stressors are adequate
  (the naive approach must visibly fail where a fault is planted); protection holds within its scope and
  fails outside it; the reference resolves commitments; and utility is compared with the strongest direct
  baseline. Use seed or row-cluster bootstrap intervals, held-out rows only, and report every metric.

## 5. Specification for an independently sourced measurement dataset

The acquisition itself is outside R11. The specification is deliberately small.

* **Size.** At least 100 quantities, split about 30/70 into development and held-out rows by a hash of the
  quantity identity before any analysis. At α = 0.1 this gives held-out miss-rate intervals of about ±0.07.
* **Per quantity.** At least two measurement procedures that do not share an instrument, each with a declared
  variance and a basis. At least one reference that is CERTIFIED, or CALIBRATED with coverage ≥ 0.99. The
  reference's standard uncertainty should be at most a tenth of the smallest declared measurement standard
  deviation, so that UNRESOLVED labels stay rare. The tenth is a design target, not a requirement of the
  protocol.
* **Faults.** Corrupted copies of genuine rows, if any, are generated by documented transforms. They are
  flagged as semi-real and never mixed with genuine rows without the flag.
* **Exclusions.** Rows are excluded if their reference comes from the same instrument, the same calibration
  certificate or the procedure under test, or was computed by RALPH, BunnyNet or any Elpis component.
* **Format.**
  * one JSON Lines file of `IngestionRow` fields, with values as exact decimal strings;
  * a `raw/` directory holding the original records, named by row_id;
  * a manifest with the SHA-256 of every file;
  * the licence;
  * a datasheet describing acquisition, instruments, calibration chains and known shared dependencies.
* **Source classes that could satisfy it.** These are named here only as types; none has been obtained or
  assessed.
  * Interlaboratory comparisons that publish a reference value with its uncertainty.
  * Calibration records of instruments measured against a traceable standard.
  * Repeated measurements of artefacts whose value is certified by a separate laboratory.

## 6. Changing the status

HOLD remains until a dataset that meets §5 has passed `validate_rows` with no problem and its qualification
has been preregistered and run on held-out rows. Passing every synthetic and computational test does not
change it. The absence of independently established real evidence is a limitation of R11.
