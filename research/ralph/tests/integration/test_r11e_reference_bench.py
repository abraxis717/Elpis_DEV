"""R11E bench (``ralph.integration.reference_bench``): independent computational references, procedures under test
and injected faults.

Controls exercised here: R11-C18 (decision procedures see readings only, never a reference), R11-C19 (stale
evidence and stale references are refused), R11-C23 (deterministic replay) and R11-C25 (references are
independent of every procedure under test, cross-checked, and approximate values label nothing).
"""
import inspect
import random
import unittest
from dataclasses import replace
from fractions import Fraction as F
from unittest import mock

from ralph.integration import reference_bench as rb
from ralph.reference import check_record, identity, label

DEV = (1000, 1001)


def _tasks(cell, n=6, seeds=DEV):
    return [rb.make_task(cell, s, i) for s in seeds for i in range(n)]


class ExactReferences(unittest.TestCase):
    def test_faulhaber_sums_and_grid_moments(self):
        for j in range(7):
            for n in (1, 2, 3, 10, 17):
                self.assertEqual(rb.power_sum(j, n), sum(k ** j for k in range(n)))
        self.assertEqual((rb.bernoulli(1), rb.bernoulli(2), rb.bernoulli(3)), (F(-1, 2), F(1, 6), 0))
        self.assertEqual(rb.grid_moment(0), 1)
        self.assertEqual(rb.grid_moment(1), F(rb.GRID - 1, 2 * rb.GRID))
        self.assertEqual(rb.grid_moment(2), F((rb.GRID - 1) * (2 * rb.GRID - 1), 6 * rb.GRID ** 2))

    def test_boole_cross_check_equals_the_antiderivative(self):
        rng = random.Random("R11E|boole")
        for _ in range(200):
            coeffs = tuple(rng.randint(-9, 9) for _ in range(rng.randint(1, 6)))
            self.assertEqual(rb.poly_boole(coeffs), rb.poly_reference(coeffs))
        with self.assertRaises(ValueError):
            rb.poly_boole((0,) * 6 + (1,))  # degree 6: Boole's rule is no longer exact

    def test_exp_references_enclose_each_other(self):
        for c in rb.EXP_C:
            fine, coarse, cross = rb.exp_reference(c), rb.exp_reference(c, rb.COARSE_TERMS), rb.exp_limit_bounds(c)
            self.assertTrue(coarse[0] <= fine[0] <= fine[1] <= coarse[1])
            self.assertLessEqual(max(fine[0], cross[0]), min(fine[1], cross[1]))
            e = rb.exp_enclosure(F(c), rb.FINE_TERMS)
            self.assertLessEqual(max(fine[0], (e[0] - 1) / c), min(fine[1], (e[1] - 1) / c))
            self.assertLess(fine[1] - fine[0], F(1, 10 ** 30))
            self.assertEqual(rb.exp_partial_sum(c), coarse[0])

    def test_declarations_bound_the_exact_mse_under_the_grid_model(self):
        """For POLY, the MSE of each MC procedure over the 2^53 grid is known exactly; the ANALYTIC declaration
        (computed without the reference) must dominate it."""
        for t in _tasks("calibrated_poly", 10):
            q, theta = t.quantity, rb.poly_reference(t.quantity.coeffs)
            for n in (4, 16, 64, 256):
                exact = rb.grid_variance(q.coeffs) / n + (rb.grid_mean(q.coeffs) - theta) ** 2
                self.assertGreaterEqual(rb.declare_mc(q, n), exact)
            g = tuple((F(a) + b) / 2 for a, b in zip(q.coeffs, rb.p_reflect(q.coeffs)))
            self.assertGreaterEqual(rb.declare_antithetic(q, 8),
                                    rb.grid_variance(g) / 8 + (rb.grid_mean(g) - theta) ** 2)
        for c in rb.EXP_C:  # EXP: the declaration dominates the integral variance (lower-bounded rigorously)
            q = rb.Quantity("EXP", c=c)
            integral_var_lo = (rb.exp_enclosure(2 * c, 40)[0] - 1) / (2 * c) - rb.exp_reference(c)[1] ** 2
            self.assertGreater(integral_var_lo, 0)
            self.assertGreaterEqual(rb.declare_mc(q, 16), integral_var_lo / 16)

    def test_injected_faults_violate_their_declarations(self):
        """The faults are genuine: in expectation (SC) or deterministically (RL) the error exceeds the declaration."""
        sc_viol = rl_viol = n = 0
        for t in _tasks("fault_scaled", 10) + _tasks("fault_quadrature", 10):
            q, theta = t.quantity, rb.poly_reference(t.quantity.coeffs)
            scaled = tuple(F(c) * rb.SCALE ** k for k, c in enumerate(q.coeffs))
            sc_viol += rb.grid_variance(scaled) / 256 + (rb.grid_mean(scaled) - theta) ** 2 > rb.declare_mc(q, 256)
            rl_viol += (rb.riemann_left(q, 4) - theta) ** 2 > rb.declare_mc(q, 256)
            n += 1
        self.assertEqual(sc_viol, n)
        self.assertGreaterEqual(rl_viol, 0.9 * n)
        for t in _tasks("fault_stale", 10):
            st = next(r for r in t.readings if r.procedure == "ST")
            self.assertNotEqual(st.quantity, t.quantity.digest)
        for t in _tasks("fault_mirrored", 3):
            first = t.readings[0]
            mirrors = [r for r in t.readings if r.procedure == "MR"]
            self.assertEqual(len(mirrors), 7)
            self.assertTrue(all(r.value == first.value and r.source != first.source for r in mirrors))


class ReferenceRecords(unittest.TestCase):
    def test_bench_reference_records_are_admissible_and_independent(self):
        tested = rb.under_test()
        names = {t.name for t in tested}
        for cell in ("calibrated_poly", "reference_coarse"):
            for t in _tasks(cell, 2):
                q = t.quantity
                fine = rb.reference_record(q, tested)
                self.assertEqual(check_record(fine, quantity=q.digest, under_test=tested), ())
                self.assertNotIn(fine.reference.name, names)
                self.assertEqual(fine.kind, "EXACT" if q.kind == "POLY" else "CERTIFIED")
                for field in ("independence", "procedure", "scope"):
                    self.assertTrue(getattr(fine, field).strip())
                self.assertTrue(fine.shared and fine.cross_checks)
                if q.kind == "EXP":
                    coarse = rb.reference_record(q, tested, kind="COARSE")
                    self.assertEqual(check_record(coarse, quantity=q.digest, under_test=tested), ())
                    self.assertGreater(coarse.width, fine.width)
                    approx = rb.reference_record(q, tested, kind="APPROXIMATE")
                    self.assertEqual(check_record(approx, quantity=q.digest, under_test=tested),
                                     ("APPROXIMATE_REFERENCE_IS_NOT_A_LABEL",))

    def test_a_procedure_under_test_is_refused_as_reference(self):
        """C25: the decision procedure, BunnyNet's admission or an evidence procedure cannot be the reference."""
        tested = rb.under_test()
        t = rb.make_task("calibrated_poly", 1000, 0)
        fine = rb.reference_record(t.quantity, tested)
        for fn in (rb.approach_checked, rb.mc_mean, rb.robust_assess):
            bad = replace(fine, reference=identity(fn))
            self.assertIn("REFERENCE_IS_UNDER_TEST", check_record(bad, quantity=t.quantity.digest, under_test=tested))
        bad = replace(fine, cross_checks=((identity(rb.approach_naive), fine.lower, fine.upper),))
        self.assertIn("CROSS_CHECK_IS_UNDER_TEST", check_record(bad, quantity=t.quantity.digest, under_test=tested))
        other = rb.make_task("calibrated_poly", 1000, 1).quantity
        self.assertIn("STALE_OR_FOREIGN_QUANTITY", check_record(fine, quantity=other.digest, under_test=tested))


def _forbidden(*a, **k):
    raise AssertionError("reference accessed")


class Approaches(unittest.TestCase):
    def test_approaches_see_no_reference(self):
        """C18: decision procedures take readings (and, for checked, the quantity's digest) only; with every
        reference routine disabled they still run."""
        for name, fn in rb.APPROACH_FUNCTIONS.items():
            params = tuple(inspect.signature(fn).parameters)
            self.assertEqual(params, ("readings", "quantity") if name == "checked" else ("readings",))
        tasks = [rb.make_task(c, 1000, 0) for c in rb.CELL_NAMES]
        patches = [mock.patch.object(rb, fn, _forbidden) for fn in
                   ("poly_reference", "poly_boole", "exp_reference", "exp_limit_bounds", "exp_partial_sum",
                    "reference_record")]
        for p in patches:
            p.start()
        try:
            for t in tasks:
                for name in rb.APPROACHES:
                    self.assertIn(rb.run(t, name)["decision"], ("COMMIT", "ABSTAIN"))
        finally:
            for p in patches:
                p.stop()

    def test_evidence_checks_drop_stale_mirrored_and_unsupported(self):
        t = rb.make_task("fault_stale", 1000, 0)
        kept, dropped = rb.evidence_checks(t.readings, t.quantity.digest)
        self.assertEqual(dropped, (("ST1", "STALE_OR_FOREIGN_QUANTITY"),))
        self.assertEqual(len(kept), 2)
        t = rb.make_task("fault_mirrored", 1000, 0)
        kept, dropped = rb.evidence_checks(t.readings, t.quantity.digest)
        self.assertEqual([k.source for k in kept], ["MC1"])
        self.assertEqual([r for _, r in dropped], ["MIRRORED:MC1"] * 7)
        t = rb.make_task("plugin_small", 1000, 0)
        out = rb.approach_checked(t.readings, t.quantity.digest)
        self.assertEqual((out["decision"], out["reason"]), ("ABSTAIN", "NO_ADMISSIBLE_EVIDENCE"))
        self.assertEqual({r for _, r in out["dropped"]}, {"UNSUPPORTED_DECLARATION:PLUG_IN"})

    def test_commitments_are_bunnynet_intervals(self):
        t = rb.make_task("calibrated_poly", 1000, 3)
        for name in rb.APPROACHES:
            out = rb.run(t, name)
            self.assertEqual(out["decision"], "COMMIT")
            self.assertTrue(out["lower"] <= out["estimate"] <= out["upper"])
        naive, gauss = rb.approach_naive(t.readings), rb.approach_gaussian(t.readings)
        self.assertEqual(naive["estimate"], gauss["estimate"])
        self.assertLess(gauss["upper"] - gauss["lower"], naive["upper"] - naive["lower"])


class ScoringAndReplay(unittest.TestCase):
    def test_scoring_is_deterministic(self):
        """C23: the same key gives the same task and the same scored record."""
        for cell in ("calibrated_exp", "fault_mirrored"):
            a, b = rb.make_task(cell, 1001, 2), rb.make_task(cell, 1001, 2)
            self.assertEqual(a, b)
            self.assertEqual(rb.score_task(a), rb.score_task(b))
        self.assertNotEqual(rb.make_task("calibrated_poly", 1001, 2), rb.make_task("calibrated_poly", 1002, 2))

    def test_libm_declaration_is_checked_on_every_evaluation(self):
        t = rb.make_task("calibrated_exp", 1000, 0)
        out = rb.libm_check(t)
        self.assertEqual((out["evaluations"], out["violations"]), (16 + 32, 0))
        self.assertLessEqual(out["worst_relative"], rb.LIBM_RELATIVE)
        x, v = t.libm[0]
        bad = replace(t, libm=((x, v * (1 + F(1, 2 ** 40))),) + t.libm[1:])
        self.assertEqual(rb.libm_check(bad)["violations"], 1)  # the check can fail

    def test_coarse_reference_never_contradicts_the_fine_one(self):
        tested = rb.under_test()
        for t in _tasks("reference_coarse", 5):
            out = rb.score_task(t, tested)
            self.assertEqual((out["record_problems"]["FINE"], out["record_problems"]["COARSE"]), ([], []))
            self.assertEqual(out["record_problems"]["APPROXIMATE"], ["APPROXIMATE_REFERENCE_IS_NOT_A_LABEL"])
            for row in out["approaches"].values():
                if row["decision"] != "COMMIT":
                    continue
                self.assertNotEqual(row["label"], "UNRESOLVED_BY_REFERENCE")
                if row["label_coarse"] != "UNRESOLVED_BY_REFERENCE":
                    self.assertEqual(row["label_coarse"], row["label"])
                self.assertIn(row["label_approximate_as_exact"], ("CORRECT", "INCORRECT"))
        rec = rb.reference_record(rb.Quantity("EXP", c=F(2)), tested, kind="COARSE")
        self.assertEqual(label(rec.lower + rec.width / 3, rec.upper + 1, rec), "UNRESOLVED_BY_REFERENCE")


if __name__ == "__main__":
    unittest.main()
