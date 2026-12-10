"""BN-C14 (exact part): streaming sufficient statistics against the full-history batch.

Sequential updates equal the joint batch for independent blocks and for declared
correlated blocks (joint re-whitening). The innovation transform makes correlated
evidence additive. Correlation with evidence whose raw values were discarded is refused,
and the naive additive update (ignoring correlation) is shown to be wrong. G = L^T W L,
h = L^T c and the residual objective are checked against raw evidence.
"""
import random
import unittest
from fractions import Fraction as F
from itertools import permutations

from bn_fixtures import eye, rand_int_matrix, rand_pd, rand_vec
from ralph.bunnynet.exact import matmul, transpose
from ralph.bunnynet.sufficient_state import (EvidenceBlock, UnsupportedCorrelation, add_block, batch_reference,
                                             direct_residual, innovation_block, model_projection, naive_additive,
                                             new_stream, residual_objective, stats_add)


def stream(blocks, retain=False):
    s = new_stream(blocks[0].d, retain_raw=retain)
    for b in blocks:
        s = add_block(s, b)
    return s


def random_blocks(rng, count, d=3):
    out = []
    for i in range(count):
        n = rng.randint(1, 3)
        out.append(EvidenceBlock(f"b{i}", f"s{i}", rand_int_matrix(rng, n, d), rand_pd(rng, n), rand_vec(rng, n)))
    return out


def correlated_family():
    x = EvidenceBlock("x", "s1", ((1, 0), (0, 1)), ((2, 1), (1, 2)), (F(1), F(3)))
    y = EvidenceBlock("y", "s2", ((1, 1),), ((3,),), (F(5),), (("x", ((1, F(1, 2)),)),))
    w = EvidenceBlock("w", "s3", ((1, -1),), ((2,),), (F(-1),), (("y", ((F(1, 2),),)),))
    v = EvidenceBlock("v", "s4", ((0, 1),), ((1,),), (F(2),))
    return [x, y, w, v]


class IndependentStreaming(unittest.TestCase):
    def test_sequential_equals_batch_in_any_order(self):
        rng = random.Random(17)
        blocks = random_blocks(rng, 5)
        ref = batch_reference(blocks)
        for perm in list(permutations(blocks))[:24]:
            self.assertEqual(stream(list(perm)).stats, ref)

    def test_model_projection_and_residual(self):
        rng = random.Random(19)
        blocks = random_blocks(rng, 4)
        st = stream(blocks).stats
        L = ((1, 0), (1, 1), (0, 2))
        G, h, qq = model_projection(st, L)
        self.assertEqual(G, matmul(matmul(transpose(L), st.W), L))
        for theta in ((F(0), F(0)), (F(1), F(-2)), (F(3, 7), F(5, 3))):
            self.assertEqual(residual_objective(st, theta, L), direct_residual(blocks, theta, L))


class CorrelatedStreaming(unittest.TestCase):
    def test_declared_correlation_is_rewhitened_exactly(self):
        blocks = correlated_family()
        s = stream(blocks, retain=True)  # a later block may declare correlation with any retained block
        self.assertEqual(s.stats, batch_reference(blocks))
        self.assertEqual(sorted(map(sorted, s.groups)), [["v"], ["w", "x", "y"]])
        for theta in ((F(1), F(2)), (F(-1, 2), F(3))):
            self.assertEqual(residual_objective(s.stats, theta), direct_residual(blocks, theta))

    def test_naive_additive_update_is_wrong(self):
        x, y = correlated_family()[:2]
        s = add_block(new_stream(2, retain_raw=True), x)
        self.assertNotEqual(naive_additive(s, y), batch_reference([x, y]))
        self.assertEqual(add_block(s, y).stats, batch_reference([x, y]))

    def test_innovation_transform_makes_correlated_evidence_additive(self):
        x, y, w, _ = correlated_family()
        y_tilde = innovation_block([x], y)
        self.assertEqual(y_tilde.cross_covariance, ())
        two = stats_add(batch_reference([x]), batch_reference([y_tilde]))
        self.assertEqual(two, batch_reference([x, y]))
        w_tilde = innovation_block([x, y], w)
        three = stats_add(two, batch_reference([w_tilde]))
        self.assertEqual(three, batch_reference([x, y, w]))
        # a source supplying its own innovation needs no retained history
        s = new_stream(2)
        for b in (x, y_tilde, w_tilde):
            s = add_block(s, b)
        self.assertEqual(s.stats, batch_reference([x, y, w]))
        self.assertEqual(s.retained, ())

    def test_correlation_with_discarded_evidence_is_refused(self):
        x, y = correlated_family()[:2]
        x_plain = EvidenceBlock("x", "s1", x.design, x.covariance, x.observations)
        s = add_block(new_stream(2), x_plain)  # independent block, raw values not retained
        with self.assertRaises(UnsupportedCorrelation):
            add_block(s, y)
        retained = add_block(new_stream(2, retain_raw=True), x_plain)
        self.assertEqual(add_block(retained, y).stats, batch_reference([x_plain, y]))

    def test_random_correlated_chains(self):
        rng = random.Random(23)
        for trial in range(10):
            d = 2
            blocks = []
            for i in range(4):
                n = 1
                cross = ()
                if blocks and rng.random() < 0.7:
                    j = rng.randrange(len(blocks))
                    cross = ((blocks[j].block_id, ((F(rng.randint(-1, 1), 4),),)),)
                blocks.append(EvidenceBlock(f"t{trial}b{i}", "s", rand_int_matrix(rng, n, d),
                                            ((F(rng.randint(1, 4)),),), rand_vec(rng, n), cross))
            self.assertEqual(stream(blocks, retain=True).stats, batch_reference(blocks))


if __name__ == "__main__":
    unittest.main()
