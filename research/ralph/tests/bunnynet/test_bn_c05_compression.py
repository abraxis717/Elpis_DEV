"""BN-C05: compression destroys information, and the compressed covariance P Sigma P^T matters.

For s = P z the best unbiased estimator of a^T theta solves a KKT system with P X and the
compressed covariance P Sigma P^T (possibly singular). Its variance is never below the
full-data BLUE variance, with equality exactly when the BLUE weights lie in the row space
of P. Compression can also destroy identifiability. Treating the compressed coordinates as
if their covariance were P P^T (ignoring Sigma) gives a wrong variance and a worse estimator.
"""
import random
import unittest
from fractions import Fraction as F

from bn_fixtures import eye, rand_int_matrix, rand_pd
from ralph.bunnynet.contracts import Disposition as D, LinearModel
from ralph.bunnynet.estimators import blue
from ralph.bunnynet.exact import matmul, matvec, quad, rank, solve, transpose, vstack
from ralph.bunnynet.representation import RepresentationTask, compressed_blue


def task(X, S, a, limit=10**6):
    return RepresentationTask("t", X, a, S, F(limit))


class CompressionLosesInformation(unittest.TestCase):
    def test_compressed_variance_never_below_full_blue(self):
        rng = random.Random(11)
        checked = 0
        for _ in range(60):
            n, p, m = 4, 2, rng.randint(1, 3)
            X = rand_int_matrix(rng, n, p)
            if rank(X) < p:
                continue
            S = rand_pd(rng, n)
            a = (F(1), F(rng.randint(-2, 2)))
            full = blue(LinearModel(X, S), a)
            P = rand_int_matrix(rng, m, n)
            disp, u, var = compressed_blue(P, task(X, S, a))
            if disp is not D.IDENTIFIABLE_CERTIFIED:
                self.assertIs(disp, D.NONIDENTIFIABLE_CERTIFIED)
                PX = matmul(P, X)
                self.assertEqual(matvec(PX, u), tuple(F(0) for _ in range(m)))  # witness: P X v = 0
                continue
            w = matvec(transpose(P), u)  # the raw-space estimator it induces
            self.assertEqual(matvec(transpose(X), w), a)
            self.assertEqual(var, quad(w, S))
            self.assertGreaterEqual(var, full.variance)
            in_rowspace = solve(transpose(P), full.weights) is not None
            self.assertEqual(var == full.variance, in_rowspace)
            checked += 1
        self.assertGreater(checked, 20)

    def test_keeping_the_blue_row_is_lossless(self):
        X, S, a = ((1, 0), (1, 1), (0, 1)), ((2, 1, 0), (1, 2, 0), (0, 0, 1)), (1, 0)
        full = blue(LinearModel(X, S), a)
        P = (full.weights,)
        disp, u, var = compressed_blue(P, task(X, S, a))
        self.assertEqual((disp, var), (D.IDENTIFIABLE_CERTIFIED, full.variance))

    def test_compression_can_destroy_identifiability(self):
        X, a = eye(2), (1, 0)
        disp, witness, var = compressed_blue(((1, 1),), task(X, eye(2), a))
        self.assertIs(disp, D.NONIDENTIFIABLE_CERTIFIED)
        self.assertIsNone(var)
        self.assertEqual(witness[0] + witness[1], 0)

    def test_singular_compressed_covariance(self):
        X, S, a = ((1,), (1,), (1,)), ((1, 0, 0), (0, 2, 0), (0, 0, 3)), (1,)
        P1 = ((1, 1, 0),)
        P2 = vstack(P1, P1)  # duplicated row: P Sigma P^T singular, same information
        r1 = compressed_blue(P1, task(X, S, a))
        r2 = compressed_blue(P2, task(X, S, a))
        self.assertEqual(r1[2], r2[2])
        self.assertEqual(r1[2], F(3, 4))  # (z1 + z2) / 2

    def test_ignoring_the_compressed_covariance_is_wrong(self):
        X = ((1,), (1,), (1,))
        S = ((1, 0, 0), (0, 1, 0), (0, 0, 16))
        a = (1,)
        P = ((1, 0, 0), (0, 1, 1))  # second stored coordinate mixes a good and a very noisy reading
        disp, u, var = compressed_blue(P, task(X, S, a))
        # naive: pretend Cov(s) = P P^T instead of P Sigma P^T
        _, u_naive, var_naive_claimed = compressed_blue(P, task(X, eye(3), a))
        Q = matmul(matmul(P, S), transpose(P))
        true_var_of_naive = quad(u_naive, Q)
        self.assertNotEqual(var_naive_claimed, true_var_of_naive)  # its reported variance is wrong
        self.assertGreater(true_var_of_naive, var)  # and the estimator itself is worse
        self.assertEqual(var, F(17, 21))  # precision 1 + 2^2/17 from Cov(s) = diag(1, 17)


if __name__ == "__main__":
    unittest.main()
