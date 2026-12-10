"""BN-C14 (numerical part, R9C): float64 square-root backend against the exact reference.

Tolerance claims only. The exact rational reference is authoritative; these tests measure
how far the float64 square-root state (R^T R = [[W, c], [c^T, q]]) departs from it, show
that it does not square the condition number the way the normal equations do, and show a
rank-boundary case where its tolerance verdict disagrees with the exact certificate.
"""
import random
import unittest
from fractions import Fraction as F
from itertools import permutations

from bn_fixtures import eye, rand_int_matrix, rand_pd, rand_vec
from ralph.bunnynet.contracts import Disposition as D, LinearModel
from ralph.bunnynet.estimators import blue
from ralph.bunnynet.exact import dot
from ralph.bunnynet.identifiability import linear_identifiability
from ralph.bunnynet.sufficient_state import (EvidenceBlock, UnsupportedCorrelation, add_block, batch_reference,
                                             innovation_block, new_stream)

try:
    import numpy as np
    from ralph.bunnynet.numerical import (NumericalStatus, SquareRootState, normal_equations_estimate)
except ImportError:  # pragma: no cover - numpy is a declared research dependency
    np = None

EPS = 2.220446049250313e-16


def blocks_random(seed, count, d=3):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        n = rng.randint(1, 3)
        out.append(EvidenceBlock(f"b{i}", f"s{i}", rand_int_matrix(rng, n, d), rand_pd(rng, n), rand_vec(rng, n)))
    return out


def sqrt_state(blocks):
    st = SquareRootState(blocks[0].d)
    for b in blocks:
        st.add_block(b)
    return st


def exact_model(blocks):
    X = tuple(r for b in blocks for r in b.design)
    n = len(X)
    S = [[F(0)] * n for _ in range(n)]
    o = 0
    for b in blocks:
        for i in range(b.n):
            for j in range(b.n):
                S[o + i][o + j] = b.covariance[i][j]
        o += b.n
    z = tuple(v for b in blocks for v in b.observations)
    return LinearModel(X, tuple(map(tuple, S))), z


@unittest.skipIf(np is None, "numpy not available")
class Agreement(unittest.TestCase):
    def test_information_matches_exact_statistics(self):
        for seed in range(5):
            blocks = blocks_random(seed, 6)
            ref = batch_reference(blocks)
            W, c, q = sqrt_state(blocks).information()
            Wx = np.array([[float(v) for v in r] for r in ref.W])
            scale = 1 + np.abs(Wx).max()
            self.assertLess(np.abs(W - Wx).max() / scale, 1e-12)
            self.assertLess(np.abs(c - np.array([float(v) for v in ref.c])).max() / scale, 1e-12)
            self.assertLess(abs(q - float(ref.q)) / (1 + abs(float(ref.q))), 1e-12)

    def test_estimates_match_exact_blue(self):
        for seed in range(5):
            blocks = blocks_random(100 + seed, 6)
            model, z = exact_model(blocks)
            for a in ((1, 0, 0), (1, -2, 1), (F(1, 3), 0, 5)):
                ex = blue(model, a)
                num = sqrt_state(blocks).estimate(a)
                if ex.disposition is not D.IDENTIFIABLE_CERTIFIED:
                    continue
                tau = float(dot(ex.weights, z))
                self.assertIs(num.status, NumericalStatus.IDENTIFIABLE_WITHIN_TOLERANCE)
                self.assertLess(abs(num.estimate - tau), 1e-9 * (1 + abs(tau)))
                self.assertLess(abs(num.variance - float(ex.variance)) / float(ex.variance), 1e-9)

    def test_order_invariance_within_tolerance(self):
        blocks = blocks_random(7, 4)
        ref = sqrt_state(blocks).information()[0]
        for perm in permutations(blocks):
            self.assertLess(np.abs(sqrt_state(list(perm)).information()[0] - ref).max(), 1e-10 * (1 + np.abs(ref).max()))

    def test_merge_equals_single_stream(self):
        blocks = blocks_random(9, 8)
        merged = sqrt_state(blocks[:3]).merge(sqrt_state(blocks[3:]))
        whole = sqrt_state(blocks)
        self.assertLess(np.abs(merged.R.T @ merged.R - whole.R.T @ whole.R).max(),
                        1e-10 * (1 + np.abs(whole.R.T @ whole.R).max()))
        self.assertEqual((merged.n_obs, merged.blocks), (whole.n_obs, whole.blocks))


@unittest.skipIf(np is None, "numpy not available")
class Conditioning(unittest.TestCase):
    def collinear(self, k):
        eps = F(1, 10**k)
        return [EvidenceBlock(f"b{i}", "s", ((1, 1 + i * eps),), ((1,),), (F(2) + i * eps,)) for i in range(6)]

    def test_square_root_error_scales_with_condition_not_its_square(self):
        for k in (6, 7, 8):
            blocks = self.collinear(k)
            model, z = exact_model(blocks)
            ex = blue(model, (0, 1))
            tau, V = float(dot(ex.weights, z)), float(ex.variance)
            num = sqrt_state(blocks).estimate((0, 1))
            kappa = num.condition
            self.assertGreater(kappa, 10 ** (k - 1))
            sqrt_err = abs(num.estimate - tau)
            self.assertLess(sqrt_err, 1e3 * kappa * EPS)
            self.assertLess(abs(num.variance - V) / V, 1e3 * kappa * EPS)
            ne_tau, ne_V = normal_equations_estimate(blocks, (0, 1))
            self.assertGreater(abs(ne_tau - tau) + abs(ne_V - V) / V, 10 * (sqrt_err + abs(num.variance - V) / V))

    def test_rank_boundary_tolerance_verdict_is_not_a_certificate(self):
        blocks = [EvidenceBlock("u", "s", ((1, 1),), ((1,),), (F(2),)),
                  EvidenceBlock("v", "s", ((1, 1 + F(1, 10**14)),), ((1,),), (F(2),))]
        exact = linear_identifiability(((1, 1), (1, 1 + F(1, 10**14))), (0, 1))
        self.assertIs(exact.disposition, D.IDENTIFIABLE_CERTIFIED)
        num = sqrt_state(blocks).estimate((0, 1))
        self.assertIsNot(num.status, NumericalStatus.IDENTIFIABLE_WITHIN_TOLERANCE)  # float64 cannot see it
        self.assertTrue(num.claim.startswith("NUMERICAL_FLOAT64_TOLERANCE"))

    def test_rank_transitions_follow_the_exact_reference(self):
        rows = [((1, 0, 0),), ((0, 1, 1),), ((0, 0, 1),)]
        st = SquareRootState(3)
        seen = []
        for i, design in enumerate(rows):
            st.add_block(EvidenceBlock(f"r{i}", "s", design, ((1,),), (F(i + 1),)))
            exact = linear_identifiability(tuple(r[0] for r in rows[: i + 1]), (0, 1, 0)).disposition
            num = st.estimate((0, 1, 0)).status
            seen.append((exact, num))
        self.assertEqual(seen, [(D.NONIDENTIFIABLE_CERTIFIED, NumericalStatus.NONIDENTIFIABLE_WITHIN_TOLERANCE),
                                (D.NONIDENTIFIABLE_CERTIFIED, NumericalStatus.NONIDENTIFIABLE_WITHIN_TOLERANCE),
                                (D.IDENTIFIABLE_CERTIFIED, NumericalStatus.IDENTIFIABLE_WITHIN_TOLERANCE)])


@unittest.skipIf(np is None, "numpy not available")
class MemoryAndCorrelation(unittest.TestCase):
    def test_constant_memory_while_exact_rationals_grow(self):
        rng = random.Random(31)
        st = SquareRootState(2)
        exact = new_stream(2)
        bits = []
        for i in range(300):
            b = EvidenceBlock(f"b{i}", "s", ((F(rng.randint(1, 9), rng.randint(1, 9)), F(rng.randint(-9, 9), 7)),),
                              ((F(rng.randint(1, 5), rng.randint(1, 5)),),), (F(rng.randint(-50, 50), 11),))
            st.add_block(b)
            exact = add_block(exact, b)
            if i in (9, 99, 299):
                bits.append(max(max(x.numerator.bit_length(), x.denominator.bit_length())
                                for r in exact.stats.W for x in r))
                self.assertEqual(st.nbytes(), 3 * 3 * 8)
        self.assertLess(bits[0], bits[1])
        self.assertLess(bits[1], bits[2])  # exact cost grows with history; the float state does not

    def test_correlated_blocks_refused_unless_innovation_transformed(self):
        x = EvidenceBlock("x", "s1", ((1, 0), (0, 1)), ((2, 1), (1, 2)), (F(1), F(3)))
        y = EvidenceBlock("y", "s2", ((1, 1),), ((3,),), (F(5),), (("x", ((1, F(1, 2)),)),))
        st = SquareRootState(2)
        st.add_block(x)
        with self.assertRaises(UnsupportedCorrelation):
            st.add_block(y)
        st.add_block(innovation_block([x], y))
        ref = batch_reference([x, y])
        W, c, q = st.information()
        self.assertLess(np.abs(W - np.array([[float(v) for v in r] for r in ref.W])).max(), 1e-12)
        self.assertLess(abs(q - float(ref.q)), 1e-12)

    def test_non_finite_rows_refused(self):
        st = SquareRootState(1)
        with self.assertRaises(Exception):
            st.add_whitened(np.array([[np.inf, 1.0]]), 1)
        self.assertEqual(st.blocks, 0)


if __name__ == "__main__":
    unittest.main()
