"""BN-C02: exact BLUE optimality against an independent reference.

The BLUE path (LDL solves of the normal system) is checked against row reduction of the
full KKT system, the certificate obligations are checked exactly, and the excess-variance
identity is checked for many unbiased alternatives built from the nullspace of X^T.
"""
import random
import unittest
from fractions import Fraction as F
from itertools import product

from bn_fixtures import eye, rand_int_matrix, rand_pd
from ralph.bunnynet.contracts import Disposition as D, LinearModel
from ralph.bunnynet.estimators import (blue, blue_kkt_reference, estimator_variance, excess_variance_identity,
                                       verify_blue_certificate)
from ralph.bunnynet.exact import matvec, nullspace, rank, transpose, vec_add, vec_scale
from ralph.bunnynet.identifiability import (indistinguishable_parameters, linear_identifiability,
                                            verify_nonidentifiability_witness, verify_unbiased_weights)


def cases():
    rng = random.Random(20260210)
    out = [
        (((1, 0), (1, 1), (0, 1), (2, 1)), ((2, 1, 0, 0), (1, 2, 0, 0), (0, 0, 1, 0), (0, 0, 0, 3)), (1, 1)),
        (((1,), (1,), (1,)), ((1, F(1, 2), 0), (F(1, 2), 1, F(1, 2)), (0, F(1, 2), 1)), (1,)),
        (((1, 1), (2, 2), (1, 0)), eye(3), (3, 1)),
    ]
    while len(out) < 40:
        n, p = rng.randint(2, 5), rng.randint(1, 3)
        X = rand_int_matrix(rng, n, p)
        if rank(X) == 0:
            continue
        S = rand_pd(rng, n)
        theta = tuple(F(rng.randint(-3, 3)) for _ in range(p))
        a = matvec(transpose(X), tuple(F(rng.randint(-2, 2)) for _ in range(n)))  # a in range(X^T)
        out.append((X, S, a if any(a) else theta))
    return out


class BlueAgainstIndependentReference(unittest.TestCase):
    def test_blue_equals_kkt_row_reduction(self):
        checked = 0
        for X, S, a in cases():
            m = LinearModel(X, S)
            r = blue(m, a)
            ref = blue_kkt_reference(m, a)
            if r.disposition is D.IDENTIFIABLE_CERTIFIED:
                self.assertEqual(r.weights, ref)
                checked += 1
            else:
                self.assertIs(r.disposition, D.NONIDENTIFIABLE_CERTIFIED)
                self.assertIsNone(ref)
        self.assertGreaterEqual(checked, 20)

    def test_certificate_obligations_hold_and_detect_tampering(self):
        for X, S, a in cases():
            r = blue(LinearModel(X, S), a)
            if r.disposition is not D.IDENTIFIABLE_CERTIFIED:
                continue
            self.assertEqual(verify_blue_certificate(X, S, a, r.weights, r.multiplier), (True, ""))
            self.assertEqual(r.variance, estimator_variance(S, r.weights))
            self.assertEqual(r.variance, sum(l * x for l, x in zip(r.multiplier, a)))
            bumped = (r.weights[0] + 1,) + r.weights[1:]
            ok, failed = verify_blue_certificate(X, S, a, bumped, r.multiplier)
            self.assertFalse(ok)
            for v in nullspace(transpose(X)):  # unbiased but not stationary
                ok, failed = verify_blue_certificate(X, S, a, vec_add(r.weights, v), r.multiplier)
                self.assertEqual((ok, failed), (False, "stationarity Sigma w = X lam"))

    def test_excess_variance_identity_over_unbiased_alternatives(self):
        for X, S, a in cases()[:15]:
            r = blue(LinearModel(X, S), a)
            if r.disposition is not D.IDENTIFIABLE_CERTIFIED:
                continue
            basis = nullspace(transpose(X))
            if not basis:
                continue
            for coeffs in product((F(-1), F(1, 2), F(2)), repeat=min(len(basis), 2)):
                w = r.weights
                for c, v in zip(coeffs, basis):
                    w = vec_add(w, vec_scale(v, c))
                self.assertTrue(verify_unbiased_weights(X, a, w))
                lhs, rhs = excess_variance_identity(S, w, r.weights)
                self.assertEqual(lhs, rhs)
                self.assertGreater(lhs, 0)  # any nonzero nullspace move strictly increases variance

    def test_effective_precision_belongs_to_one_estimator(self):
        X, S, a = ((1,), (1,)), ((1, 0), (0, 3)), (1,)
        r = blue(LinearModel(X, S), a)
        self.assertEqual(r.weights, (F(3, 4), F(1, 4)))
        self.assertEqual(r.effective_precision, F(4, 3))
        naive = (F(1, 2), F(1, 2))  # unbiased average
        self.assertEqual(1 / estimator_variance(S, naive), 1)  # its own precision, lower than the BLUE's


class Identifiability(unittest.TestCase):
    def test_rank_deficient_design(self):
        X = ((1, 1), (2, 2), (1, 1))
        self.assertIs(linear_identifiability(X, (1, 1)).disposition, D.IDENTIFIABLE_CERTIFIED)
        r = linear_identifiability(X, (1, 0))
        self.assertIs(r.disposition, D.NONIDENTIFIABLE_CERTIFIED)
        self.assertTrue(verify_nonidentifiability_witness(X, (1, 0), r.witness))

    def test_witness_gives_indistinguishable_parameters(self):
        X = ((1, 1, 0), (0, 0, 1))
        a = (1, 0, 0)
        r = blue(LinearModel(X, eye(2)), a)
        self.assertIs(r.disposition, D.NONIDENTIFIABLE_CERTIFIED)
        pair = indistinguishable_parameters(X, a, r.witness, (F(2), F(-1), F(5)))
        self.assertEqual(pair["mean_1"], pair["mean_2"])
        self.assertNotEqual(pair["target_1"], pair["target_2"])

    def test_fake_witness_rejected(self):
        X = ((1, 1),)
        self.assertFalse(verify_nonidentifiability_witness(X, (1, 1), (1, -1)))  # a^T v = 0
        self.assertFalse(verify_nonidentifiability_witness(X, (1, 0), (1, 1)))  # X v != 0
        with self.assertRaises(Exception):
            indistinguishable_parameters(X, (1, 0), (1, 1), (0, 0))


if __name__ == "__main__":
    unittest.main()
