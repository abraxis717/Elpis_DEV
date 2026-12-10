"""BN-C11: quantization and norm correctness, including overflow.

Deterministic rounding errors |e_i| <= Delta_i / 2 give |u^T e| <= (1/2) sum |u_i| Delta_i, and
the bound is attained by the adversarial sign pattern. Coefficient and basis quantization add
their own terms. Saturation is refused (OVERFLOW). The provenance bias bound uses the L1
norm of G_b^T w; it is attained exactly, and L2 or L-infinity substitutes under-report it.
"""
import unittest
from fractions import Fraction as F
from itertools import product

from ralph.bunnynet.contracts import BiasModel, Disposition as D
from ralph.bunnynet.exact import SpecificationError, dot, matvec, transpose, vec_add, vec_sub
from ralph.bunnynet.provenance import provenance_bias_bound, worst_case_perturbation
from ralph.bunnynet.revision import (UniformQuantizer, basis_quantization_bound, coefficient_quantization_bound,
                                     quantization_bound, quantize)
from ralph.bunnynet.uncertainty import sqrt_interval


class Quantizer(unittest.TestCase):
    def test_round_to_nearest_ties_away_from_zero(self):
        qz = UniformQuantizer(F(1, 4), -100, 100)
        r = quantize((F(1, 8), F(-1, 8), F(3, 8), F(1, 10), F(0)), qz)
        self.assertIs(r.disposition, D.EXACT_REVISION)
        self.assertEqual(r.codes, (1, -1, 2, 0, 0))
        for v, qv, e in zip((F(1, 8), F(-1, 8), F(3, 8), F(1, 10), F(0)), r.values, r.errors):
            self.assertEqual(qv - v, e)
            self.assertLessEqual(abs(e), F(1, 8))

    def test_overflow_is_refused_not_saturated(self):
        qz = UniformQuantizer(F(1), -2, 2)
        r = quantize((F(1), F(5, 2), F(1)), qz)
        self.assertIs(r.disposition, D.OVERFLOW)
        self.assertEqual(r.overflow_index, 1)
        self.assertEqual(r.values, ())  # nothing partially stored

    def test_quantizer_validation(self):
        with self.assertRaises(SpecificationError):
            UniformQuantizer(F(0), -1, 1)
        with self.assertRaises(SpecificationError):
            UniformQuantizer(F(1), 2, 1)


class StoredValueBound(unittest.TestCase):
    def test_bound_holds_for_every_error_pattern_and_is_attained(self):
        u = (F(3), F(-1, 2), F(2))
        steps = (F(1, 10), F(1, 4), F(1))
        bound = quantization_bound(u, steps)
        self.assertEqual(bound, F(3, 20) + F(1, 16) + F(1))
        worst = F(0)
        for signs in product((-1, 0, 1), repeat=3):
            e = tuple(F(s) * d / 2 for s, d in zip(signs, steps))
            self.assertLessEqual(abs(dot(u, e)), bound)
            worst = max(worst, abs(dot(u, e)))
        self.assertEqual(worst, bound)

    def test_end_to_end_with_quantized_storage(self):
        P = ((1, 0, 1), (0, 1, 1))
        u = (F(1, 3), F(-2))
        qz = UniformQuantizer(F(1, 8), -10**6, 10**6)
        for z in ((F(7, 3), F(-1, 5), F(9, 7)), (F(100), F(-3, 11), F(0))):
            s = matvec(P, z)
            r = quantize(s, qz)
            err = dot(u, r.values) - dot(u, s)
            self.assertLessEqual(abs(err), quantization_bound(u, (qz.step, qz.step)))

    def test_coefficient_quantization(self):
        s_hat = (F(5, 2), F(-7, 4), F(1, 3))
        u = (F(1, 3), F(2, 7), F(-5))
        qz = UniformQuantizer(F(1, 16), -10**6, 10**6)
        u_hat = quantize(u, qz).values
        err = dot(u_hat, s_hat) - dot(u, s_hat)
        self.assertLessEqual(abs(err), coefficient_quantization_bound((qz.step,) * 3, s_hat))

    def test_basis_quantization_needs_a_declared_range(self):
        P = ((F(1, 3), F(2, 3)), (F(-1, 7), F(1)))
        qz = UniformQuantizer(F(1, 32), -10**6, 10**6)
        P_hat = tuple(quantize(row, qz).values for row in P)
        delta = tuple(tuple(qz.step for _ in row) for row in P)
        u = (F(2), F(-1, 2))
        z_max = F(3)
        bound = basis_quantization_bound(u, delta, z_max)
        for z in product((-z_max, z_max, F(0)), repeat=2):
            err = dot(u, matvec(P_hat, z)) - dot(u, matvec(P, z))
            self.assertLessEqual(abs(err), bound)
        with self.assertRaises(SpecificationError):
            basis_quantization_bound(u, delta, F(-1))


class NormCorrectness(unittest.TestCase):
    def test_l1_bound_is_exact_and_attained(self):
        bias = BiasModel(((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)), F(1, 2), "per-channel offsets")
        w = (F(1), F(1), F(-1), F(1, 2))
        g = matvec(transpose(bias.directions), w)  # G_b^T w = (3/2, 3/2, -1/2)
        b = provenance_bias_bound(w, bias)
        self.assertEqual(b, F(1, 2) * (F(3, 2) + F(3, 2) + F(1, 2)))
        eta = worst_case_perturbation(w, bias)
        self.assertEqual(abs(dot(w, eta)), b)  # attained by c* = c_max sign(G_b^T w)

    def test_l2_and_linf_substitutes_under_report(self):
        bias = BiasModel(((1, 0, 0), (0, 1, 0), (0, 0, 1)), F(1), "unit offsets")
        w = (F(1), F(1), F(1))
        b = provenance_bias_bound(w, bias)
        self.assertEqual(b, 3)
        l2_upper = sqrt_interval(F(3), 32)[1]  # sqrt(3) < 3
        self.assertLess(l2_upper, b)
        self.assertLess(max(abs(x) for x in w), b)
        eta = worst_case_perturbation(w, bias)
        self.assertEqual(dot(w, eta), 3)  # the actual worst-case bias exceeds both substitutes


if __name__ == "__main__":
    unittest.main()
