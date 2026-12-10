"""BN-C15: combined radius and sequential coverage.

Exact admission: U <= U_max with only rational bias terms iff D >= 0 and k^2 V <= D^2
(D = U_max - B_prov - B_quant); the sign condition matters. One square-root bias term is
decided exactly; several are decided by certified intervals or reported unresolved.
Coverage: Chebyshev k^2 = 1/alpha needs zero-mean noise and known covariance only; a Gaussian
quantile needs declared Gaussian noise and is a labelled floating-point verification.
Fixed-time coverage is refused at repeated or adaptive looks; the union schedule
alpha_t = 6 alpha / (pi_up^2 t^2) has partial sums below alpha, proved here with exact
rational arithmetic, and is labelled conditional on per-look validity.
"""
import unittest
from fractions import Fraction as F

from bn_fixtures import FULL_ASSUMPTIONS, eye
from ralph.bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BlockProvenance, BunnyNet, CoverageSpec,
                            EvidenceBlock)
from ralph.bunnynet.contracts import (BASE_ASSUMPTIONS, Disposition as D, GAUSSIAN_NOISE, KNOWN_COVARIANCE,
                                      ZERO_MEAN_NOISE)
from ralph.bunnynet.uncertainty import (PI_SQUARED_UPPER, admit_radius, coverage_multiplier, exact_sqrt,
                                        scheduled_alpha, scheduled_alpha_partial_sum, sqrt_interval, two_roots_le)


class ExactAdmission(unittest.TestCase):
    def test_squared_form_with_sign_condition(self):
        # B = 3, U_max = 2: D = -1 < 0 and k^2 V = 1 <= D^2 = 1; the squared test alone would admit
        r = admit_radius(F(2), F(3), (), F(1), F(1))
        self.assertIs(r.disposition, D.NOT_ADMITTED)
        self.assertEqual(r.obligation, "D >= 0")
        self.assertIs(admit_radius(F(4), F(3), (), F(1), F(1)).disposition, D.ADMITTED)  # boundary U = U_max
        self.assertIs(admit_radius(F(4), F(3), (), F(1), F(1) + F(1, 10**30)).disposition, D.NOT_ADMITTED)

    def test_two_root_identity(self):
        for s1, s2, Dv in ((F(2), F(8), F(5)), (F(1, 4), F(9, 4), F(2)), (F(2), F(3), F(3)), (F(0), F(4), F(2))):
            lo1, hi1 = sqrt_interval(s1, 80)
            lo2, hi2 = sqrt_interval(s2, 80)
            expected_true = hi1 + hi2 <= Dv
            expected_false = lo1 + lo2 > Dv
            got = two_roots_le(s1, s2, Dv)
            if expected_true:
                self.assertTrue(got)
            if expected_false:
                self.assertFalse(got)
        self.assertTrue(two_roots_le(F(1, 4), F(9, 4), F(2)))  # 1/2 + 3/2 = 2 exactly

    def test_sqrt_intervals_are_certified(self):
        for x in (F(2), F(1, 3), F(10**12 + 1), F(49, 4)):
            for bits in (1, 16, 100):
                lo, hi = sqrt_interval(x, bits)
                self.assertLessEqual(lo * lo, x)
                self.assertLessEqual(x, hi * hi)
        self.assertEqual(exact_sqrt(F(49, 4)), F(7, 2))
        self.assertIsNone(exact_sqrt(F(2)))


class Coverage(unittest.TestCase):
    def test_chebyshev_is_exact_rational(self):
        c = coverage_multiplier(CoverageSpec("CHEBYSHEV", F(1, 20)), BASE_ASSUMPTIONS)
        self.assertIs(c.disposition, D.ADMITTED)
        self.assertEqual(c.k_squared, 20)
        self.assertTrue(c.claim.startswith("CHEBYSHEV_EXACT_RATIONAL:FIXED_TIME_SINGLE_LOOK"))
        missing = coverage_multiplier(CoverageSpec("CHEBYSHEV", F(1, 20)), frozenset({KNOWN_COVARIANCE}))
        self.assertIs(missing.disposition, D.UNSUPPORTED_ASSUMPTION)

    def test_gaussian_requires_declaration_and_is_labelled_float_verified(self):
        spec = CoverageSpec("GAUSSIAN", F(1, 20), gaussian_k=F(196, 100))
        self.assertIs(coverage_multiplier(spec, BASE_ASSUMPTIONS).disposition, D.UNSUPPORTED_ASSUMPTION)
        ok = coverage_multiplier(spec, BASE_ASSUMPTIONS | {GAUSSIAN_NOISE})
        self.assertIs(ok.disposition, D.ADMITTED)  # 1.96 > 1.959963985
        self.assertIn("FLOAT_VERIFIED_WITH_MARGIN", ok.claim)
        low = coverage_multiplier(CoverageSpec("GAUSSIAN", F(1, 20), gaussian_k=F(1959, 1000)),
                                  BASE_ASSUMPTIONS | {GAUSSIAN_NOISE})
        self.assertIs(low.disposition, D.NOT_ADMITTED)

    def test_fixed_time_refused_at_repeated_or_adaptive_looks(self):
        for spec in (CoverageSpec("CHEBYSHEV", F(1, 20), look=2), CoverageSpec("CHEBYSHEV", F(1, 20), adaptive=True)):
            self.assertIs(coverage_multiplier(spec, BASE_ASSUMPTIONS).disposition, D.UNSUPPORTED_ASSUMPTION)

    def test_union_schedule_partial_sums_below_alpha_exactly(self):
        alpha = F(1, 20)
        self.assertLess(PI_SQUARED_UPPER - F(9869604401, 10**9), F(1, 10**3))
        self.assertGreater(PI_SQUARED_UPPER, F(98696044011, 10**10))  # pi^2 = 9.8696044010893...
        for looks in (1, 2, 10, 100, 1000):
            self.assertLess(scheduled_alpha_partial_sum(alpha, looks), alpha)
        # tail bound: sum_{t>T} 1/t^2 <= 1/T, so the infinite sum is < alpha too
        T = 1000
        tail = 6 * alpha / (PI_SQUARED_UPPER * T)
        self.assertLess(scheduled_alpha_partial_sum(alpha, T) + tail, alpha)
        c = coverage_multiplier(CoverageSpec("CHEBYSHEV", alpha, "UNION_SCHEDULE", look=7, adaptive=True),
                                BASE_ASSUMPTIONS)
        self.assertIs(c.disposition, D.ADMITTED)
        self.assertEqual(c.alpha_look, scheduled_alpha(alpha, 7))
        self.assertIn("CONDITIONAL_ON_PER_LOOK_VALIDITY", c.claim)


class GovernedSequentialMonitoring(unittest.TestCase):
    def test_stopping_rule_with_union_schedule(self):
        bn = BunnyNet(1, assumptions=FULL_ASSUMPTIONS)
        bn.apply(AddPartition("p"))
        admitted_at = None
        for t in range(1, 40):
            bn.apply(AddEvidence("p", EvidenceBlock(f"z{t}", "s", ((1,),), ((1,),), (F(t % 5),)),
                                 BlockProvenance(clean=True)))
            fixed = bn.assess(AdmissionQuery("identity", (1,), F(1), CoverageSpec("CHEBYSHEV", F(1, 10), look=t)))
            if t > 1:
                self.assertIs(fixed.disposition, D.UNSUPPORTED_ASSUMPTION)
            spec = CoverageSpec("CHEBYSHEV", F(1, 10), "UNION_SCHEDULE", look=t, adaptive=True)
            rep = bn.assess(AdmissionQuery("identity", (1,), F(1), spec))
            if rep.disposition is D.ADMITTED:
                admitted_at = t
                break
            self.assertIs(rep.disposition, D.NOT_ADMITTED)
        # k_t^2 V_t = (pi_up^2 t^2 / (6 alpha)) / t <= 1  <=>  t <= 6 alpha / pi_up^2 < 1: never with alpha = 1/10.
        # A valid Chebyshev union-bound radius GROWS with t: an honest negative result.
        self.assertIsNone(admitted_at)
        self.assertEqual(rep.variance, F(1, 39))

    def test_gaussian_union_schedule_tightens(self):
        from math import ceil
        from statistics import NormalDist
        bn = BunnyNet(1, assumptions=FULL_ASSUMPTIONS | {GAUSSIAN_NOISE})
        bn.apply(AddPartition("p"))
        alpha, admitted_at = F(1, 10), None
        for t in range(1, 80):
            bn.apply(AddEvidence("p", EvidenceBlock(f"z{t}", "s", ((1,),), ((1,),), (F(t % 5),)),
                                 BlockProvenance(clean=True)))
            quantile = NormalDist().inv_cdf(1 - float(scheduled_alpha(alpha, t)) / 2)
            k = F(ceil(quantile * 1000) + 1, 1000)  # the caller declares a rational k above the quantile
            spec = CoverageSpec("GAUSSIAN", alpha, "UNION_SCHEDULE", look=t, adaptive=True, gaussian_k=k)
            rep = bn.assess(AdmissionQuery("identity", (1,), F(1), spec))
            if rep.disposition is D.ADMITTED:
                admitted_at = t
                break
        self.assertIsNotNone(admitted_at)
        self.assertLessEqual(rep.radius_upper, 1)
        self.assertIn("GAUSSIAN_QUANTILE_FLOAT_VERIFIED_WITH_MARGIN:UNION_BOUND", rep.coverage_claim)


if __name__ == "__main__":
    unittest.main()
