"""R11E: the independent reference protocol (``ralph.reference``): records, refusals, labels and the ingestion
contract.

Controls exercised here: R11-C19 (a stale or foreign reference is refused), R11-C25 (a reference-backed label
needs a reference with authority: the implementation under test is never its own reference, an approximate
value labels nothing, and reference uncertainty is never resolved in favour of either side).
"""
import hashlib
import random
import unittest
from fractions import Fraction as F

from ralph.bunnynet.exact import SpecificationError
from ralph.reference import (KINDS, LABELS, REAL_EVIDENCE_REASON, REAL_EVIDENCE_STATUS, Identity, IngestionRow,
                             ReferenceRecord, check_record, identity, label, label_point_as_exact, quantity_digest,
                             validate_rows)


def _procedure_under_test(x):
    return x + 1


def _reference_procedure(x):
    return x + 1  # the same arithmetic in a separately identified procedure


def _cross_check_procedure(x):
    return 1 + x


Q = quantity_digest("integral_0^1 x dx")
UT = identity(_procedure_under_test)
REF = identity(_reference_procedure)
XC = identity(_cross_check_procedure)


def _record(**kw):
    base = dict(quantity=Q, sources=(UT,), reference=REF, independence="separate procedure, no shared code",
                procedure="exact antiderivative", kind="EXACT", lower=F(1, 2), upper=F(1, 2),
                shared=("the definition",), scope="unit test", coverage=None, cross_checks=((XC, F(1, 2), F(1, 2)),))
    base.update(kw)
    return ReferenceRecord(**base)


def _problems(**kw):
    return check_record(_record(**kw), quantity=Q, under_test=(UT,))


class Records(unittest.TestCase):
    def test_identity_names_a_procedure_by_source_digest(self):
        self.assertTrue(UT.name.endswith("_procedure_under_test"))
        self.assertEqual(len(UT.digest), 64)
        self.assertNotEqual(UT.digest, REF.digest)  # identical behaviour, distinct identities
        with self.assertRaises(SpecificationError):
            Identity("x", "not-a-digest")
        with self.assertRaises(SpecificationError):
            Identity("", "0" * 64)
        with self.assertRaises(SpecificationError):
            quantity_digest("  ")

    def test_admissible_record_has_no_problems(self):
        self.assertEqual(check_record(_record(), quantity=Q, under_test=(UT,)), ())
        cal = _record(kind="CALIBRATED", lower=F(49, 100), upper=F(51, 100), coverage=F(99, 100))
        self.assertEqual(check_record(cal, quantity=Q, under_test=(UT,)), ())

    def test_record_refusals(self):
        cases = [
            (dict(independence=" "), "MISSING_FIELD:independence"),
            (dict(sources=()), "MISSING_FIELD:sources"),
            (dict(reference="REF"), "MISSING_FIELD:reference"),
            (dict(kind="TRUSTED"), "INVALID_KIND"),
            (dict(kind="CERTIFIED", lower=F(1), upper=F(0), cross_checks=()), "INVALID_ENCLOSURE"),
            (dict(lower=F(0), upper=F(1)), "EXACT_REFERENCE_WITH_WIDTH"),
            (dict(kind="CALIBRATED", lower=F(0), upper=F(1)), "CALIBRATED_REFERENCE_WITHOUT_COVERAGE"),
            (dict(kind="CALIBRATED", lower=F(0), upper=F(1), coverage=F(1)), "CALIBRATED_REFERENCE_WITHOUT_COVERAGE"),
            (dict(coverage=F(9, 10)), "COVERAGE_ON_UNCALIBRATED_REFERENCE"),
            (dict(kind="APPROXIMATE"), "APPROXIMATE_REFERENCE_IS_NOT_A_LABEL"),
        ]
        for kw, problem in cases:
            with self.subTest(problem=problem, kw=kw):
                self.assertIn(problem, _problems(**kw))
        self.assertEqual(check_record("a record", quantity=Q), ("REFERENCE_RECORD_REQUIRED",))

    def test_same_implementation_is_never_its_own_reference(self):
        """Brief 7.1: the implementation under test is not its sole reference, by name or by source digest."""
        self.assertIn("REFERENCE_IS_UNDER_TEST", check_record(_record(reference=UT), quantity=Q, under_test=(UT,)))
        renamed = Identity("elsewhere.renamed_copy", UT.digest)
        self.assertIn("REFERENCE_IS_UNDER_TEST", check_record(_record(reference=renamed), quantity=Q,
                                                              under_test=(UT,)))
        # the record's own sources count as under test even if the caller forgets to pass them
        self.assertIn("REFERENCE_IS_UNDER_TEST", check_record(_record(reference=UT), quantity=Q, under_test=()))
        self.assertIn("SHARES_IMPLEMENTATION_UNDER_TEST", _problems(shared=(f"calls {UT.name}",)))

    def test_cross_checks_are_independent_and_agree(self):
        self.assertIn("CROSS_CHECK_IS_UNDER_TEST", _problems(cross_checks=((UT, F(1, 2), F(1, 2)),)))
        self.assertIn("CROSS_CHECK_IS_THE_REFERENCE", _problems(cross_checks=((REF, F(1, 2), F(1, 2)),)))
        self.assertIn("REFERENCE_CONFLICT", _problems(cross_checks=((XC, F(3, 5), F(7, 10)),)))
        self.assertIn("INVALID_CROSS_CHECK_ENCLOSURE", _problems(cross_checks=((XC, F(1), F(0)),)))

    def test_stale_or_foreign_reference_is_refused(self):
        """C19: a record about another (or a superseded) quantity is not authority for this one."""
        other = quantity_digest("integral_0^1 x dx [superseded]")
        self.assertIn("STALE_OR_FOREIGN_QUANTITY", check_record(_record(), quantity=other, under_test=(UT,)))

    def test_records_hold_exact_values_only(self):
        """A caller-supplied Boolean or a float is not an enclosure."""
        with self.assertRaises(SpecificationError):
            _record(lower=True, upper=True)
        with self.assertRaises(SpecificationError):
            _record(lower=0.5, upper=0.5)
        with self.assertRaises(SpecificationError):
            _record(kind="CALIBRATED", coverage=0.99)


class Labels(unittest.TestCase):
    def test_labels(self):
        exact = _record()
        self.assertEqual(label(F(0), F(1), exact), "CORRECT")
        self.assertEqual(label(F(3, 5), F(1), exact), "INCORRECT")
        self.assertEqual(label(F(1, 2), F(1, 2), exact), "CORRECT")
        cert = _record(kind="CERTIFIED", lower=F(45, 100), upper=F(55, 100), cross_checks=())
        self.assertEqual(label(F(0), F(1), cert), "CORRECT")
        self.assertEqual(label(F(0), F(1, 2), cert), "UNRESOLVED_BY_REFERENCE")  # uncertainty decides nothing
        self.assertEqual(label(F(56, 100), F(1), cert), "INCORRECT")
        self.assertEqual(set(LABELS), {"CORRECT", "INCORRECT", "UNRESOLVED_BY_REFERENCE"})
        with self.assertRaises(SpecificationError):
            label(F(0), F(1), _record(kind="APPROXIMATE"))
        with self.assertRaises(SpecificationError):
            label(F(1), F(0), exact)

    def test_valid_enclosures_never_contradict(self):
        """Two valid enclosures of one value never give opposite resolved labels; a coarser one only leaves more
        labels unresolved."""
        rng = random.Random("R11E|enclosures")
        unresolved_fine = unresolved_coarse = 0
        for _ in range(3000):
            truth = F(rng.randint(-1000, 1000), 100)
            fine = _record(kind="CERTIFIED", lower=truth - F(rng.randint(0, 5), 100),
                           upper=truth + F(rng.randint(0, 5), 100), cross_checks=())
            coarse = _record(kind="CERTIFIED", lower=fine.lower - F(rng.randint(0, 300), 100),
                             upper=fine.upper + F(rng.randint(0, 300), 100), cross_checks=())
            a, b = sorted((F(rng.randint(-1500, 1500), 100), F(rng.randint(-1500, 1500), 100)))
            lf, lc = label(a, b, fine), label(a, b, coarse)
            self.assertIn(lf, ("CORRECT" if a <= truth <= b else "INCORRECT", "UNRESOLVED_BY_REFERENCE"))
            if lc != "UNRESOLVED_BY_REFERENCE":
                self.assertEqual(lc, lf)  # coarse resolved => fine resolved identically
            unresolved_fine += lf == "UNRESOLVED_BY_REFERENCE"
            unresolved_coarse += lc == "UNRESOLVED_BY_REFERENCE"
        self.assertGreater(unresolved_coarse, unresolved_fine)
        self.assertGreater(unresolved_fine, 0)

    def test_approximate_value_as_exact_label_is_the_unsafe_practice(self):
        """An APPROXIMATE value labels nothing under the protocol; used as if exact it can call a correct interval
        incorrect."""
        truth = F(1, 2)
        approx = F(1, 2) + F(1, 1000)  # a truncated value, off by 1/1000, without a bound
        self.assertEqual(label_point_as_exact(F(49, 100), F(1, 2), approx), "INCORRECT")
        self.assertTrue(F(49, 100) <= truth <= F(1, 2))
        self.assertIn("APPROXIMATE_REFERENCE_IS_NOT_A_LABEL", _problems(kind="APPROXIMATE", lower=approx,
                                                                        upper=approx))


# --------------------------------------------------------------------------- ingestion contract

RAW = b"2026-01-01T00:00:00Z,thermometer-7,293.150 K\n"


def _row(**kw):
    base = dict(dataset="example v0 (contract test, not a measurement)", row_id="r1",
                quantity="temperature of bath B at t0", unit="K", value=F(29315, 100), variance=F(1, 10000),
                variance_basis="CALIBRATION_RECORD", instrument="thermometer-7", calibration="cal-2025-12",
                reference_identity="reference thermometer R-1", reference_kind="CALIBRATED",
                reference_lower=F(29314, 100), reference_upper=F(29316, 100), reference_coverage=F(95, 100),
                independence="separate instrument with a separate calibration chain", shared=("the bath",),
                acquired="2026-01-01T00:00:00Z", provenance="lab notebook 3, p. 12", licence="CC-BY-4.0",
                raw_sha256=hashlib.sha256(RAW).hexdigest())
    base.update(kw)
    return IngestionRow(**base)


class Ingestion(unittest.TestCase):
    def test_real_evidence_obligation_is_hold(self):
        self.assertEqual(REAL_EVIDENCE_STATUS, "HOLD")
        self.assertIn("not been performed", REAL_EVIDENCE_REASON)
        self.assertEqual(set(KINDS), {"EXACT", "CERTIFIED", "CALIBRATED", "APPROXIMATE"})

    def test_valid_row_passes_and_validation_is_not_truth(self):
        self.assertEqual(validate_rows([_row()], raw={"r1": RAW}), {})
        # a complete, consistent row whose value is wrong still validates: the contract checks form, not truth
        self.assertEqual(validate_rows([_row(value=F(99999))]), {})

    def test_row_refusals(self):
        cases = [
            (dict(unit=""), "MISSING_FIELD:unit"),
            (dict(provenance=" "), "MISSING_FIELD:provenance"),
            (dict(value=293.15), "INEXACT_OR_MISSING:value"),
            (dict(variance=True), "INEXACT_OR_MISSING:variance"),
            (dict(variance=F(0)), "NONPOSITIVE_VARIANCE"),
            (dict(variance_basis="TRUST_ME"), "UNKNOWN_VARIANCE_BASIS"),
            (dict(calibration="NONE"), "CALIBRATION_BASIS_WITHOUT_RECORD"),
            (dict(reference_kind="APPROXIMATE", reference_lower=F(1), reference_upper=F(1), reference_coverage=None),
             "APPROXIMATE_REFERENCE_IS_NOT_A_LABEL"),
            (dict(reference_coverage=None), "CALIBRATED_REFERENCE_WITHOUT_COVERAGE"),
            (dict(reference_coverage=0.95), "INEXACT_OR_MISSING:reference_coverage"),
            (dict(reference_kind="EXACT", reference_coverage=None), "EXACT_REFERENCE_WITH_WIDTH"),
            (dict(reference_kind="CERTIFIED"), "COVERAGE_ON_UNCALIBRATED_REFERENCE"),
            (dict(reference_lower=F(2), reference_upper=F(1)), "INVALID_REFERENCE_ENCLOSURE"),
            (dict(reference_identity="thermometer-7"), "REFERENCE_IS_THE_INSTRUMENT_OR_ITS_CALIBRATION"),
            (dict(reference_identity="cal-2025-12"), "REFERENCE_IS_THE_INSTRUMENT_OR_ITS_CALIBRATION"),
            (dict(shared=("thermometer-7",)), "SHARES_THE_INSTRUMENT"),
            (dict(raw_sha256="abc"), "MISSING_FIELD:raw_sha256"),
        ]
        for kw, problem in cases:
            with self.subTest(problem=problem, kw=kw):
                self.assertIn(problem, validate_rows([_row(**kw)])["r1"])

    def test_raw_record_identity(self):
        self.assertEqual(validate_rows([_row()], raw={})["r1"], ["RAW_RECORD_MISSING"])
        self.assertEqual(validate_rows([_row()], raw={"r1": RAW + b" "})["r1"], ["RAW_RECORD_DIGEST_MISMATCH"])
        self.assertEqual(validate_rows([_row(), _row()])["r1"], ["DUPLICATE_ROW"])
        self.assertEqual(validate_rows(["row"]), {"'row'": ["INGESTION_ROW_REQUIRED"]})


if __name__ == "__main__":
    unittest.main()
