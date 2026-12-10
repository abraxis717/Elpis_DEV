"""BN-C09: historical revision. Exact recovery iff a lies in the row space of P; otherwise a
nullspace collision makes every reconstruction function fail on one of two histories.
Sufficient statistics collide for out-of-span features. The discarded-energy bound is
Euclidean; a supremum-norm substitute is wrong (control P_R = 0, a = z = (1, 1)).
Revision dispositions are typed, and forward-only extension never recovers history.
"""
import random
import unittest
from fractions import Fraction as F

from bn_fixtures import FULL_ASSUMPTIONS, eye, rand_int_matrix, rand_vec
from ralph.bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BlockProvenance, BunnyNet, CoverageSpec,
                            EvidenceBlock, ExtendDictionary, FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY,
                            ReviseModel)
from ralph.bunnynet.contracts import Disposition as D, LinearModel
from ralph.bunnynet.estimators import blue
from ralph.bunnynet.exact import SpecificationError, dot, matmul, matvec, orthogonal_projector, solve, transpose, zeros
from ralph.bunnynet.revision import (assess_revision, discarded_energy_bound_sq, discarded_energy_terms,
                                     historical_query, statistics_collision, validate_projector)
from ralph.bunnynet.sufficient_state import contribution

CHEB = CoverageSpec("CHEBYSHEV", F(1, 10))


class HistoricalRecovery(unittest.TestCase):
    def test_row_space_queries_are_exact(self):
        P = ((1, 0, 0), (0, 1, 1))
        r = historical_query(P, (2, 3, 3))
        self.assertIs(r.disposition, D.EXACT_REVISION)
        z = (F(5), F(-1), F(7))
        self.assertEqual(dot(r.coefficients, matvec(P, z)), 2 * 5 + 3 * 6)

    def test_out_of_row_space_collision_defeats_any_reconstruction(self):
        P = ((1, 0, 0), (0, 1, 1))
        r = historical_query(P, (0, 1, 0))
        self.assertIs(r.disposition, D.UNSUPPORTED_UNCERTIFIED)
        self.assertEqual(r.retained_a, r.retained_b)
        self.assertNotEqual(r.answer_a, r.answer_b)
        for reconstruct in (lambda s: s[1] / 2, lambda s: s[0] ** 2 - s[1], lambda s: F(42)):
            guess_a, guess_b = reconstruct(r.retained_a), reconstruct(r.retained_b)
            self.assertEqual(guess_a, guess_b)  # same input, same output
            self.assertTrue(guess_a != r.answer_a or guess_b != r.answer_b)

    def test_random_queries_match_the_row_space_criterion(self):
        rng = random.Random(3)
        for _ in range(50):
            P = rand_int_matrix(rng, rng.randint(1, 3), 4)
            a = rand_vec(rng, 4)
            r = historical_query(P, a)
            in_rowspace = solve(transpose(P), a) is not None
            self.assertEqual(r.disposition is D.EXACT_REVISION, in_rowspace)

    def test_sufficient_statistics_collide_for_out_of_span_features(self):
        X = ((1,), (1,), (1,))
        S = ((2, 0, 0), (0, 1, 0), (0, 0, 1))
        new_feature = (0, 1, -1)
        r = statistics_collision(X, S, new_feature)
        self.assertIs(r.disposition, D.UNSUPPORTED_UNCERTIFIED)
        ca, cb = contribution(X, S, r.history_a), contribution(X, S, r.history_b)
        self.assertEqual((ca.W, ca.c, ca.q), (cb.W, cb.c, cb.q))  # identical retained (G, h, q)
        self.assertNotEqual(r.answer_a, r.answer_b)  # different scores for the revised model
        self.assertIs(statistics_collision(X, S, (2, 2, 2)).disposition, D.EXACT_REVISION)


class DiscardedEnergy(unittest.TestCase):
    def test_counter_control_sup_norm_is_wrong(self):
        t = discarded_energy_terms(zeros(2, 2), (1, 1), (1, 1))
        self.assertEqual(t["error"], 2)
        self.assertEqual(t["euclidean_bound_sq"], 4)  # (r_z^T r_z)(r_a^T r_a) = 2 * 2: tight
        self.assertLessEqual(t["error_sq"], t["euclidean_bound_sq"])
        self.assertEqual(t["sup_norm_product"], 1)
        self.assertGreater(abs(t["error"]), t["sup_norm_product"])  # the sup-norm "bound" fails

    def test_euclidean_bound_for_random_projectors(self):
        rng = random.Random(5)
        for _ in range(40):
            B = rand_int_matrix(rng, 4, rng.randint(1, 3))
            PR = orthogonal_projector(B)
            a, z = rand_vec(rng, 4), rand_vec(rng, 4)
            t = discarded_energy_terms(PR, a, z)
            self.assertLessEqual(t["error_sq"], t["euclidean_bound_sq"])
            self.assertEqual(discarded_energy_bound_sq(PR, a, t["r_z_sq"]), t["euclidean_bound_sq"])

    def test_projector_validation(self):
        with self.assertRaises(SpecificationError):
            validate_projector(((1, 1), (0, 0)))  # idempotent, not symmetric
        with self.assertRaises(SpecificationError):
            validate_projector(((2, 0), (0, 0)))  # symmetric, not idempotent
        with self.assertRaises(SpecificationError):
            discarded_energy_bound_sq(eye(2), (1, 1), F(-1))


class RevisionDispositions(unittest.TestCase):
    def test_classification(self):
        cases = [
            (dict(dictionary_dim=2, new_model_map=((1,), (1,))), D.EXACT_REVISION),
            (dict(dictionary_dim=2, new_model_map=((1,), (1,)), identifiable=False), D.UNIDENTIFIABLE),
            (dict(dictionary_dim=2, new_model_map=((1,), (1,), (0,))), D.UNSUPPORTED_UNCERTIFIED),
            (dict(dictionary_dim=2, new_feature_coords=(1, 0, 0), raw_retained=True), D.REPLAY_REQUIRED),
            (dict(dictionary_dim=2, new_feature_coords=(1, 0, 0), approx_bound_sq=F(1, 9)), D.APPROXIMATE_REVISION),
            (dict(dictionary_dim=2, new_feature_coords=(1, 0, 0), forward_only=True), D.FORWARD_ONLY_EXTENSION),
            (dict(dictionary_dim=2, new_feature_coords=(1, 0, 0)), D.UNSUPPORTED_UNCERTIFIED),
        ]
        for kwargs, expected in cases:
            self.assertIs(assess_revision(**kwargs).disposition, expected, kwargs)

    def test_model_revision_is_exact_against_raw_evidence(self):
        bn = BunnyNet(3, assumptions=FULL_ASSUMPTIONS)
        bn.apply(AddPartition("p", retain_raw=True))
        blocks = [EvidenceBlock("b0", "s", ((1, 0, 0), (0, 1, 0)), ((2, 1), (1, 2)), (F(3), F(1))),
                  EvidenceBlock("b1", "s", ((1, 1, 1),), ((1,),), (F(4),)),
                  EvidenceBlock("b2", "s", ((0, 0, 1), (1, 0, 1)), eye(2), (F(2), F(-1)))]
        for b in blocks:
            bn.apply(AddEvidence("p", b, BlockProvenance(clean=True)))
        L = ((1, 0), (1, 0), (0, 1))  # revised model: xi_1 = xi_2 = theta_1, xi_3 = theta_2
        self.assertIs(bn.apply(ReviseModel("tied", L)).disposition, D.COMMITTED)
        rep = bn.assess(AdmissionQuery("tied", (1, 1), F(100), CHEB))
        # direct GLS on the raw evidence with X_t = D_t L
        X = tuple(r for b in blocks for r in matmul(b.design, L))
        S = ((2, 1, 0, 0, 0), (1, 2, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1))
        z = tuple(v for b in blocks for v in b.observations)
        ref = blue(LinearModel(X, S), (1, 1))
        self.assertEqual(rep.variance, ref.variance)
        self.assertEqual(rep.estimate, dot(ref.weights, z))


class ForwardOnlyExtension(unittest.TestCase):
    def _net(self, extra_assumptions=()):
        bn = BunnyNet(1, assumptions=FULL_ASSUMPTIONS | set(extra_assumptions))
        bn.apply(AddPartition("p"))
        bn.apply(AddEvidence("p", EvidenceBlock("h0", "s", ((1,), (1,)), eye(2), (F(2), F(4))),
                             BlockProvenance(clean=True)))
        return bn

    def test_requires_declared_assumption(self):
        bn = self._net()
        before = bn.state.digest()
        out = bn.apply(ExtendDictionary(1))
        self.assertIs(out.disposition, D.UNSUPPORTED_ASSUMPTION)
        self.assertEqual(bn.state.digest(), before)

    def test_history_carries_no_information_on_new_coordinates(self):
        bn = self._net((FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY,))
        old = bn.assess(AdmissionQuery("identity", (1,), F(100), CHEB))
        self.assertIs(bn.apply(ExtendDictionary(1)).disposition, D.COMMITTED)
        self.assertEqual(bn.state.d, 2)
        same = bn.assess(AdmissionQuery("identity", (1, 0), F(100), CHEB))
        self.assertEqual((same.estimate, same.variance), (old.estimate, old.variance))
        new = bn.assess(AdmissionQuery("identity", (0, 1), F(100), CHEB))
        self.assertIs(new.disposition, D.NONIDENTIFIABLE_CERTIFIED)
        bn.apply(AddEvidence("p", EvidenceBlock("f0", "s", ((0, 1),), ((1,),), (F(5),)), BlockProvenance(clean=True)))
        later = bn.assess(AdmissionQuery("identity", (0, 1), F(100), CHEB))
        self.assertEqual((later.identifiability, later.estimate), (D.IDENTIFIABLE_CERTIFIED, 5))


if __name__ == "__main__":
    unittest.main()
