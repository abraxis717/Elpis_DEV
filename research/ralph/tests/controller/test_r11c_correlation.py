"""R11C: covariance algebra, declarations and the low-rank structure (``ralph.correlation``).

Controls exercised: R11-C07 (equicorrelated variance matches the analytic form, through BunnyNet's own
exact solve), the singular limit, Loewner domination of the bounded declaration and its limits, and the
low-rank fast path against the general exact solve (its oracle), exact and in float64.
"""
import random
import unittest
from fractions import Fraction as F

from ralph.bunnynet import AddEvidence, AddPartition, AdmissionQuery, BunnyNet, CoverageSpec, EvidenceBlock
from ralph.bunnynet.contracts import Disposition as D
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.sufficient_state import contribution
from ralph.correlation import (BOUNDED, EQUICORRELATED, FLOAT_TOLERANCE, ILL_CONDITIONED, INDEPENDENT,
                               WITHIN_TOLERANCE, CovarianceDeclaration, LowRankCovariance, bound, collapse_singular,
                               dominates, effective_count, effective_limit, equicorrelated, equicorrelated_lowrank,
                               is_psd, mean_variance, relative_error, understatement)
from ralph.integration.correlation_bench import ASSUMPTIONS, CLEAN

RHOS = (F(0), F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(9, 10))


def ones(n):
    return tuple((F(1),) for _ in range(n))


def bn_variance(cov, n):
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    bn.apply(AddPartition("p"))
    bn.apply(AddEvidence("p", EvidenceBlock("b", "s", ones(n), cov, tuple(F(i) for i in range(n))), CLEAN))
    rep = bn.assess(AdmissionQuery("identity", (1,), F(10) ** 6,
                                   CoverageSpec("GAUSSIAN", F(1, 10), gaussian_k=F(1645, 1000))))
    return rep.variance


class Equicorrelated(unittest.TestCase):
    def test_matrix_entries(self):
        S = equicorrelated(3, 4, F(1, 4))
        self.assertEqual(S, ((4, 1, 1), (1, 4, 1), (1, 1, 4)))
        self.assertEqual(bound(2, 4, F(1, 4)), ((5, 1), (1, 5)))

    def test_bunnynet_variance_matches_the_closed_form(self):  # R11-C07
        for rho in RHOS:
            for n in (1, 2, 5, 16):
                v = bn_variance(equicorrelated(n, 4, rho), n)
                self.assertEqual(v, mean_variance(n, 4, rho))
                self.assertEqual(v, F(4) * (1 + (n - 1) * rho) / n)
                self.assertEqual(v / bn_variance(equicorrelated(n, 4, 0), n), understatement(n, rho))

    def test_effective_count_is_bounded_by_one_over_rho(self):
        for rho in RHOS[1:]:
            prev = F(0)
            for n in (1, 2, 4, 8, 64, 1024):
                ne = effective_count(n, rho)
                self.assertEqual(ne, F(n) / (1 + (n - 1) * rho))
                self.assertGreater(ne, prev)
                self.assertLess(ne, effective_limit(rho))
                prev = ne
        self.assertIsNone(effective_limit(0))
        self.assertEqual(effective_count(7, 0), 7)

    def test_invalid_parameters_are_refused(self):
        for args in ((3, 4, 1), (3, 4, F(-1, 4)), (0, 4, F(1, 4)), (3, 0, F(1, 4)), (3, -1, 0)):
            with self.assertRaises(SpecificationError):
                equicorrelated(*args)
        with self.assertRaises(SpecificationError):
            bound(3, 4, 1)
        with self.assertRaises(SpecificationError):
            equicorrelated(2.0, 4, 0)


class SingularLimit(unittest.TestCase):
    def test_singular_covariance_never_reaches_bunnynet(self):
        sing = ((4, 4), (4, 4))
        with self.assertRaises(SpecificationError):
            EvidenceBlock("b", "s", ones(2), sing, (1, 1))

    def test_collapse(self):
        self.assertEqual(collapse_singular([F(3, 2), F(3, 2)]), ("ONE_READING", F(3, 2)))
        self.assertEqual(collapse_singular([1, 2]), ("REFUTED", None))
        with self.assertRaises(SpecificationError):
            collapse_singular([])


class Loewner(unittest.TestCase):
    def test_psd_test(self):
        self.assertTrue(is_psd(((2, 1), (1, 2))))
        self.assertTrue(is_psd(((1, 1), (1, 1))))  # singular, PSD
        self.assertTrue(is_psd(((0, 0), (0, 3))))
        self.assertFalse(is_psd(((1, 2), (2, 1))))
        self.assertFalse(is_psd(((0, 1), (1, 0))))  # zero pivot, nonzero row
        self.assertFalse(is_psd(((1, 2), (0, 1))))  # not symmetric
        self.assertFalse(is_psd(((-1,),)))

    def test_bound_dominates_up_to_rho_max(self):
        for rm in (F(1, 4), F(1, 2), F(3, 4)):
            for rho in RHOS:
                for n in (2, 3, 8):
                    expected = rho <= rm or rho + n * (rm - rho) >= 0
                    self.assertEqual(dominates(bound(n, 4, rm), equicorrelated(n, 4, rho)), expected, (n, rho, rm))

    def test_entrywise_bound_is_not_loewner_domination(self):
        # two groups, correlation 1/2 within, 0 between: every entry is within rho_max = 1/2, yet the bound
        # does not dominate (v = (1, 1, -1, -1) has a negative quadratic form); scoring checks the
        # estimator's own variance instead
        h = F(1, 2)
        S = ((1, h, 0, 0), (h, 1, 0, 0), (0, 0, 1, h), (0, 0, h, 1))
        self.assertFalse(dominates(bound(4, 1, h), S))
        mean = (F(1, 4),) * 4
        var = sum(mean[i] * S[i][j] * mean[j] for i in range(4) for j in range(4))
        self.assertLessEqual(var, F(1, 4) + h)  # the mean's variance is still within the bound's


class Declarations(unittest.TestCase):
    def test_kinds(self):
        ind = CovarianceDeclaration(INDEPENDENT)
        eq = CovarianceDeclaration(EQUICORRELATED, F(1, 2))
        bd = CovarianceDeclaration(BOUNDED, F(3, 4))
        self.assertEqual(ind.mean_variance(16, 4), F(1, 4))
        self.assertEqual(eq.mean_variance(16, 4), F(17, 8))
        self.assertEqual(bd.mean_variance(16, 4), 4 * (F(1, 16) + F(3, 4)))
        self.assertEqual(bd.matrix(2, 4), bound(2, 4, F(3, 4)))
        self.assertTrue(bd.holds(F(1, 2)) and not bd.holds(F(9, 10)))
        self.assertTrue(eq.holds(F(1, 2)) and not eq.holds(F(1, 4)))
        self.assertEqual(eq.label(), "EQUICORRELATED(1/2)")
        with self.assertRaises(SpecificationError):
            CovarianceDeclaration(INDEPENDENT, F(1, 2))
        with self.assertRaises(SpecificationError):
            CovarianceDeclaration("ANY")


class LowRank(unittest.TestCase):
    def fixture(self, rng, n, k, e=0):
        D_ = tuple(F(rng.randint(1, 9), 10 ** e) for _ in range(n))
        U = tuple(tuple(F(rng.randint(-5, 5), rng.randint(1, 4)) for _ in range(k)) for _ in range(n))
        X = tuple(tuple(F(rng.randint(-3, 3)) for _ in range(2)) for _ in range(n))
        z = tuple(F(rng.randint(-50, 50), rng.randint(1, 7)) for _ in range(n))
        return LowRankCovariance(D_, U), X, z

    def test_woodbury_equals_the_general_exact_solve(self):
        rng = random.Random(7)
        for _ in range(40):
            lr, X, z = self.fixture(rng, rng.randint(1, 7), rng.randint(0, 3), rng.choice((0, 3)))
            a, b = lr.information(X, z), lr.oracle(X, z)
            self.assertEqual((a.W, a.c, a.q), (b.W, b.c, b.q))
            self.assertEqual((a.W, a.c, a.q), (lambda s: (s.W, s.c, s.q))(contribution(X, lr.matrix(), z)))

    def test_rank_deficient_loadings(self):
        U = ((F(1), F(1)), (F(2), F(2)), (F(-1), F(-1)))  # two identical nuisance directions
        lr = LowRankCovariance((F(1), F(2), F(3)), U)
        X, z = ((1,), (1,), (1,)), (F(1), F(2), F(4))
        a, b = lr.information(X, z), lr.oracle(X, z)
        self.assertEqual((a.W, a.c, a.q), (b.W, b.c, b.q))

    def test_equicorrelated_structure(self):
        lr = equicorrelated_lowrank(5, 4, F(1, 4))
        self.assertEqual(lr.matrix(), equicorrelated(5, 4, F(1, 4)))
        self.assertEqual(equicorrelated_lowrank(3, 4, 0).k, 0)
        with self.assertRaises(SpecificationError):
            equicorrelated_lowrank(5, 4, F(1, 2))  # s2 rho = 2 is not a rational square: no inexact structure

    def test_validation(self):
        with self.assertRaises(SpecificationError):
            LowRankCovariance((F(1), F(0)))
        with self.assertRaises(SpecificationError):
            LowRankCovariance((F(1), F(1)), ((F(1),), (F(1), F(2))))
        with self.assertRaises(SpecificationError):
            LowRankCovariance((F(1),)).information(((1,), (1,)), (1, 2))

    def test_float_results_are_within_tolerance_or_refused(self):
        rng = random.Random(11)
        accepted = refused = 0
        for _ in range(150):
            lr, X, z = self.fixture(rng, rng.randint(2, 8), rng.randint(1, 3), rng.choice((0, 4, 8, 12)))
            fl = lr.information_float(X, z)
            if fl.status == WITHIN_TOLERANCE:
                accepted += 1
                self.assertLessEqual(relative_error(lr.oracle(X, z), fl), FLOAT_TOLERANCE)
            else:
                refused += 1
                self.assertEqual(fl.status, ILL_CONDITIONED)
                self.assertIsNone(fl.W)
        self.assertGreater(accepted, 0)
        self.assertGreater(refused, 0)

    def test_near_singular_is_refused_in_float_but_exact_in_rationals(self):
        lr = LowRankCovariance(tuple(F(1, 10 ** 12) for _ in range(6)), tuple((F(1), F(i)) for i in range(6)))
        X = tuple((F(1), F(i)) for i in range(6))
        z = tuple(F(i * i, 3) for i in range(6))
        self.assertEqual(lr.information_float(X, z).status, ILL_CONDITIONED)
        a, b = lr.information(X, z), lr.oracle(X, z)
        self.assertEqual((a.W, a.c, a.q), (b.W, b.c, b.q))

    def test_relative_error_of_a_refusal_is_nan(self):
        lr = LowRankCovariance(tuple(F(1, 10 ** 12) for _ in range(6)), tuple((F(1), F(i)) for i in range(6)))
        X = tuple((F(1), F(i)) for i in range(6))
        fl = lr.information_float(X, tuple(F(i) for i in range(6)))
        self.assertNotEqual(relative_error(lr.oracle(X, tuple(F(i) for i in range(6))), fl),
                            relative_error(lr.oracle(X, tuple(F(i) for i in range(6))), fl))


if __name__ == "__main__":
    unittest.main()
