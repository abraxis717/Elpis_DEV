"""BN-C03: a common systematic bias does not become identifiable with more data.
BN-C04: calibration anchors with known truth restore identifiability.

Model: z_i = mu + b + eps_i with an unrestricted common bias b. In (mu, b) the design rows
are (1, 1) and v = (1, -1) satisfies X v = 0 with e_mu^T v = 1, whatever n and Sigma.
An anchor observes a source with known truth mu_ref: z_c - mu_ref = b + eps_c, row (0, 1).
"""
import random
import unittest
from fractions import Fraction as F

from bn_fixtures import FULL_ASSUMPTIONS, diag, eye, rand_pd
from ralph.bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BlockProvenance, BunnyNet, CoverageSpec,
                            EvidenceBlock)
from ralph.bunnynet.contracts import Disposition as D, LinearModel
from ralph.bunnynet.estimators import blue
from ralph.bunnynet.identifiability import (linear_identifiability, nuisance_identifiability,
                                            verify_nonidentifiability_witness)


class CommonBiasIsNotIdentifiable(unittest.TestCase):
    def test_any_sample_size_and_covariance(self):
        rng = random.Random(7)
        for n in range(1, 13):
            for S in (eye(n), rand_pd(rng, n)):
                r = nuisance_identifiability(S, tuple((1,) for _ in range(n)))
                self.assertIs(r.disposition, D.NONIDENTIFIABLE_CERTIFIED)
                self.assertEqual(r.q_id, 0)
                self.assertEqual(r.kappa_id, 0)
                self.assertGreater(r.q_raw, 0)  # plenty of raw information, none of it identifying
                X = tuple((1, 1) for _ in range(n))
                self.assertTrue(verify_nonidentifiability_witness(X, (1, 0), r.witness))
                b = blue(LinearModel(X, S), (1, 0))
                self.assertIs(b.disposition, D.NONIDENTIFIABLE_CERTIFIED)

    def test_raw_information_grows_while_identified_information_stays_zero(self):
        q_raw = [nuisance_identifiability(eye(n), tuple((1,) for _ in range(n))).q_raw for n in (1, 4, 16)]
        self.assertEqual(q_raw, [1, 4, 16])

    def test_partial_overlap_is_exact(self):
        r = nuisance_identifiability(eye(3), ((0,), (1,), (2,)))  # drift h_i = i, not parallel to 1
        self.assertIs(r.disposition, D.IDENTIFIABLE_CERTIFIED)
        self.assertEqual((r.q_raw, r.q_id, r.kappa_id, r.variance), (3, F(6, 5), F(2, 5), F(5, 6)))
        self.assertEqual(blue(LinearModel(((1, 0), (1, 1), (1, 2)), eye(3)), (1, 0)).variance, F(5, 6))
        self.assertEqual(r.estimate((F(1), F(2), F(3))), 1)  # z = 1 + 1*h exactly: mu = 1

    def test_governor_refuses_with_witness_however_much_evidence(self):
        bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS)
        bn.apply(AddPartition("field"))
        for t in range(10):
            blk = EvidenceBlock(f"z{t}", "field", ((1, 1),), ((1,),), (F(t % 3),))
            self.assertIs(bn.apply(AddEvidence("field", blk, BlockProvenance(clean=True))).disposition, D.COMMITTED)
        rep = bn.assess(AdmissionQuery("identity", (1, 0), F(10**6), CoverageSpec("CHEBYSHEV", F(1, 20))))
        self.assertIs(rep.disposition, D.NONIDENTIFIABLE_CERTIFIED)
        self.assertEqual(rep.witness[0] + rep.witness[1], 0)
        self.assertNotEqual(rep.witness[0], 0)


class CalibrationAnchorsRestoreIdentifiability(unittest.TestCase):
    def test_single_anchor(self):
        for n in (1, 3, 10):
            for s_c in (F(1, 4), F(1), F(9)):
                X = tuple((1, 1) for _ in range(n)) + ((0, 1),)
                S = diag(*([1] * n + [s_c]))
                self.assertIs(linear_identifiability(X, (1, 0)).disposition, D.IDENTIFIABLE_CERTIFIED)
                r = blue(LinearModel(X, S), (1, 0))
                self.assertEqual(r.variance, F(1, n) + s_c)  # mean of the field minus the anchor's bias reading

    def test_anchor_without_known_truth_does_not_help(self):
        # an "anchor" that reads mu + b like every other source is just another biased reading
        X = ((1, 1), (1, 1), (1, 1))
        self.assertIs(linear_identifiability(X, (1, 0)).disposition, D.NONIDENTIFIABLE_CERTIFIED)

    def test_governor_admits_after_anchor(self):
        bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS)
        bn.apply(AddPartition("field"))
        bn.apply(AddPartition("anchor"))
        for t in range(4):
            bn.apply(AddEvidence("field", EvidenceBlock(f"z{t}", "field", ((1, 1),), ((1,),), (F(7),)),
                                 BlockProvenance(clean=True)))
        query = AdmissionQuery("identity", (1, 0), F(4), CoverageSpec("CHEBYSHEV", F(1, 4)))
        self.assertIs(bn.assess(query).disposition, D.NONIDENTIFIABLE_CERTIFIED)
        mu_ref = F(2)
        anchor = EvidenceBlock("c0", "anchor", ((0, 1),), ((F(1, 4),),), (F(5) - mu_ref,))  # reads mu_ref + b = 5
        self.assertIs(bn.apply(AddEvidence("anchor", anchor, BlockProvenance(clean=True))).disposition, D.COMMITTED)
        rep = bn.assess(query)
        self.assertIs(rep.identifiability, D.IDENTIFIABLE_CERTIFIED)
        self.assertEqual(rep.estimate, 4)  # field mean 7 minus bias reading 3
        self.assertEqual(rep.variance, F(1, 4) + F(1, 4))
        self.assertIs(rep.disposition, D.ADMITTED)  # k^2 V = 4 * 1/2 = 2 <= 16


if __name__ == "__main__":
    unittest.main()
