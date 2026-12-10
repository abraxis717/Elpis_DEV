"""BN-C01: model validation. Dimensions, symmetry, positive definiteness, scalar types,
no silent regularization, explicit zero-target and zero-variance handling."""
import unittest
from fractions import Fraction as F

from bn_fixtures import eye
from ralph.bunnynet.contracts import (BiasModel, Disposition as D, LinearModel, NuisanceUncertainty, assumptions,
                                      validate_covariance)
from ralph.bunnynet.estimators import blue, effective_precision
from ralph.bunnynet.exact import SpecificationError, as_mat, as_vec, q
from ralph.bunnynet.identifiability import linear_identifiability
from ralph.bunnynet.resources import ResourcePolicy
from ralph.bunnynet.sufficient_state import EvidenceBlock, joint_system
from ralph.bunnynet.uncertainty import CoverageSpec


class ScalarTypes(unittest.TestCase):
    def test_floats_are_refused_everywhere(self):
        for bad in (0.5, float("nan"), float("inf"), 1e-300):
            with self.assertRaises(SpecificationError):
                q(bad)
        with self.assertRaises(SpecificationError):
            LinearModel(((1.0,),), ((1,),))
        with self.assertRaises(SpecificationError):
            LinearModel(((1,),), ((1.0,),))

    def test_bools_are_not_numbers(self):
        with self.assertRaises(SpecificationError):
            q(True)
        with self.assertRaises(SpecificationError):
            as_vec((1, False))

    def test_exact_inputs_are_kept_exact(self):
        self.assertEqual(q("3/4"), F(3, 4))
        self.assertEqual(q("0.1"), F(1, 10))  # decimal strings are exact rationals
        self.assertEqual(q(7), F(7))
        with self.assertRaises(SpecificationError):
            q("1/0")
        with self.assertRaises(SpecificationError):
            q("abc")


class Shapes(unittest.TestCase):
    def test_empty_and_ragged(self):
        for bad in ((), ((),), ((1, 2), (3,))):
            with self.assertRaises(SpecificationError):
                as_mat(bad)
        with self.assertRaises(SpecificationError):
            as_vec(())

    def test_design_covariance_mismatch(self):
        with self.assertRaises(SpecificationError):
            LinearModel(((1, 0), (0, 1)), ((1,),))
        with self.assertRaises(SpecificationError):
            LinearModel(((1, 0), (0, 1), (1, 1)), eye(2))

    def test_target_length(self):
        r = blue(LinearModel(((1, 0), (0, 1)), eye(2)), (1,))
        self.assertIs(r.disposition, D.INVALID_SPECIFICATION)
        r = linear_identifiability(((1, 0),), (1, 0, 0))
        self.assertIs(r.disposition, D.INVALID_SPECIFICATION)


class Covariance(unittest.TestCase):
    def test_exact_symmetry_required(self):
        with self.assertRaises(SpecificationError):
            LinearModel(((1,), (1,)), ((2, 1), (F(1, 2), 2)))
        with self.assertRaises(SpecificationError):
            validate_covariance(((2, F(1, 3)), (F(1, 3) + F(1, 10**30), 2)))

    def test_singular_covariance_refused_without_regularization(self):
        for S in (((1, 1), (1, 1)), ((1, 0), (0, 0)), ((0, 0), (0, 0))):
            with self.assertRaises(SpecificationError) as ctx:
                LinearModel(((1,), (1,)), S)
            self.assertIn("no regularization", str(ctx.exception))

    def test_indefinite_and_negative_refused(self):
        for S in (((-1,),), ((1, 2), (2, 1)), ((1, 0, 0), (0, 1, 0), (0, 0, -F(1, 10**9)))):
            with self.assertRaises(SpecificationError):
                validate_covariance(as_mat(S))

    def test_nearly_singular_but_positive_definite_is_accepted_exactly(self):
        eps = F(1, 10**40)
        S = ((1, 1), (1, 1 + eps))
        m = LinearModel(((1,), (0,)), S)
        r = blue(m, (1,))
        self.assertIs(r.disposition, D.IDENTIFIABLE_CERTIFIED)
        # exact: the BLUE uses the second, strongly correlated coordinate to cancel noise
        self.assertEqual(r.variance, eps / (1 + eps))


class ZeroTargetAndZeroVariance(unittest.TestCase):
    def test_zero_target_is_explicit(self):
        r = blue(LinearModel(((1, 0), (0, 1)), eye(2)), (0, 0))
        self.assertIs(r.disposition, D.IDENTIFIABLE_CERTIFIED)
        self.assertTrue(r.zero_target)
        self.assertEqual(r.variance, 0)
        self.assertEqual(r.weights, (0, 0))
        self.assertIsNone(r.effective_precision)  # never infinity, never a division by zero

    def test_zero_target_is_identifiable_even_for_rank_deficient_designs(self):
        r = blue(LinearModel(((1, 1),), ((1,),)), (0, 0))
        self.assertIs(r.disposition, D.IDENTIFIABLE_CERTIFIED)
        self.assertTrue(r.zero_target)

    def test_effective_precision_of_variances(self):
        self.assertIsNone(effective_precision(F(0)))
        self.assertEqual(effective_precision(F(2, 3)), F(3, 2))
        with self.assertRaises(SpecificationError):
            effective_precision(F(-1))


class DeclaredBoundsAndTokens(unittest.TestCase):
    def test_bias_bound_needs_justification_and_nonnegative_radius(self):
        with self.assertRaises(SpecificationError):
            BiasModel(((1,),), 1, "")
        with self.assertRaises(SpecificationError):
            BiasModel(((1,),), 1, "   ")
        with self.assertRaises(SpecificationError):
            BiasModel(((1,),), -1, "spec")
        self.assertEqual(BiasModel(((1,),), "1/2", "spec").radius, F(1, 2))

    def test_nuisance_bound_needs_justification(self):
        with self.assertRaises(SpecificationError):
            NuisanceUncertainty(1, 1, "")

    def test_unknown_assumption_tokens(self):
        with self.assertRaises(SpecificationError):
            assumptions("LINEAR_MODEL", "TRUST_ME")
        self.assertEqual(assumptions("LINEAR_MODEL"), frozenset({"LINEAR_MODEL"}))

    def test_resource_policy_fields(self):
        for bad in ({"max_dimension": 0}, {"max_dimension": True}, {"max_operations": 1.5}):
            with self.assertRaises(ValueError):
                ResourcePolicy(**bad)

    def test_coverage_spec(self):
        for bad in ({"kind": "CHEBYSHEV", "alpha": 0}, {"kind": "CHEBYSHEV", "alpha": 1},
                    {"kind": "GAUSSIAN", "alpha": F(1, 20)}, {"kind": "CHEBYSHEV", "alpha": F(1, 20), "gaussian_k": 2},
                    {"kind": "CHEBYSHEV", "alpha": F(1, 20), "monitoring": "ANYTIME"},
                    {"kind": "CHEBYSHEV", "alpha": F(1, 20), "look": 0}, {"kind": "BAYES", "alpha": F(1, 20)},
                    {"kind": "CHEBYSHEV", "alpha": 0.05}):
            with self.assertRaises(SpecificationError):
                CoverageSpec(**bad)


class EvidenceBlocks(unittest.TestCase):
    def test_block_fields(self):
        with self.assertRaises(SpecificationError):
            EvidenceBlock("", "s", ((1,),), ((1,),), (1,))
        with self.assertRaises(SpecificationError):
            EvidenceBlock("b", "s", ((1,),), ((1,),), (1, 2))
        with self.assertRaises(SpecificationError):
            EvidenceBlock("b", "s", ((1,),), ((1,),), (1,), cross_covariance=(("b", ((0,),)),))
        with self.assertRaises(SpecificationError):
            EvidenceBlock("b", "s", ((1,), (1,)), eye(2), (1, 1), cross_covariance=(("a", ((0, 0, 0),)),))

    def test_joint_covariance_is_validated(self):
        a = EvidenceBlock("a", "s", ((1,),), ((1,),), (1,))
        b = EvidenceBlock("b", "t", ((1,),), ((1,),), (1,), cross_covariance=(("a", ((2,),)),))
        with self.assertRaises(SpecificationError):
            joint_system((a, b))  # |cov| > sqrt(var_a var_b): not positive definite

    def test_conflicting_cross_declarations_refused(self):
        a = EvidenceBlock("a", "s", ((1,),), ((2,),), (1,), cross_covariance=(("b", ((F(1, 2),),)),))
        b = EvidenceBlock("b", "t", ((1,),), ((2,),), (1,), cross_covariance=(("a", ((F(1, 3),),)),))
        with self.assertRaises(SpecificationError):
            joint_system((a, b))
        b_same = EvidenceBlock("b", "t", ((1,),), ((2,),), (1,), cross_covariance=(("a", ((F(1, 2),),)),))
        joint_system((a, b_same))  # consistent duplicate declaration is accepted


if __name__ == "__main__":
    unittest.main()
