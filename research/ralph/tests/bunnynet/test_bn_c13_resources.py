"""BN-C13: resource exhaustion is a typed disposition, never a feasibility verdict, and it
never leaves a partial state behind."""
import unittest
from fractions import Fraction as F

from bn_fixtures import FULL_ASSUMPTIONS, eye
from ralph.bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BlockProvenance, BunnyNet, CoverageSpec,
                            EvidenceBlock, ExtendDictionary, FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY,
                            ResourceExhausted, ResourcePolicy, ReviseModel)
from ralph.bunnynet.contracts import Disposition as D, LinearModel
from ralph.bunnynet.estimators import blue
from ralph.bunnynet.identifiability import linear_identifiability
from ralph.bunnynet.resources import Meter
from ralph.bunnynet.uncertainty import admit_radius

CHEB = CoverageSpec("CHEBYSHEV", F(1, 4))
CLEAN = BlockProvenance(clean=True)


def block(i, z=1, src="s"):
    return EvidenceBlock(i, src, ((1, 0),), ((1,),), (F(z),))


class StructuralBounds(unittest.TestCase):
    def check_exhausted(self, bn, transition, resource):
        before = bn.state.digest()
        out = bn.apply(transition)
        self.assertIs(out.disposition, D.RESOURCE_EXHAUSTED)
        self.assertIn(resource, out.obligation)
        self.assertEqual(bn.state.digest(), before)

    def test_dimension(self):
        with self.assertRaises(ResourceExhausted):
            BunnyNet(5, policy=ResourcePolicy(max_dimension=4))
        bn = BunnyNet(4, assumptions=FULL_ASSUMPTIONS | {FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY},
                      policy=ResourcePolicy(max_dimension=4))
        self.check_exhausted(bn, ExtendDictionary(1), "dimension")

    def test_partitions_models_retained_observations(self):
        pol = ResourcePolicy(max_partitions=1, max_models=1, max_retained_blocks=1, max_observations=2)
        bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS, policy=pol)
        self.assertIs(bn.apply(AddPartition("p", retain_raw=True)).disposition, D.COMMITTED)
        self.check_exhausted(bn, AddPartition("q"), "partitions")
        self.check_exhausted(bn, ReviseModel("second", ((1,), (0,))), "models")
        self.assertIs(bn.apply(ReviseModel("identity", eye(2))).disposition, D.COMMITTED)  # replacement fits
        self.assertIs(bn.apply(AddEvidence("p", block("b0"), CLEAN)).disposition, D.COMMITTED)
        self.check_exhausted(bn, AddEvidence("p", block("b1"), CLEAN), "retained_blocks")

    def test_observations(self):
        bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS, policy=ResourcePolicy(max_observations=2))
        bn.apply(AddPartition("p"))
        bn.apply(AddEvidence("p", block("b0"), CLEAN))
        bn.apply(AddEvidence("p", block("b1"), CLEAN))
        self.check_exhausted(bn, AddEvidence("p", block("b2"), CLEAN), "observations")

    def test_representation_bytes(self):
        bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS, policy=ResourcePolicy(max_representation_bytes=650))
        bn.apply(AddPartition("p"))
        self.check_exhausted(bn, AddEvidence("p", EvidenceBlock("b0", "s", ((F(1, 3), F(2, 7)),), ((F(5, 11),),),
                                                                (F(10**20, 3),)), CLEAN), "representation_bytes")

    def test_rational_bit_growth(self):
        bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS, policy=ResourcePolicy(max_rational_bits=12))
        bn.apply(AddPartition("p"))
        big = EvidenceBlock("b0", "s", ((F(1), F(1, 3)),), ((F(7, 5),),), (F(10**6, 7),))
        self.check_exhausted(bn, AddEvidence("p", big, CLEAN), "rational_bits")


class EpistemicBounds(unittest.TestCase):
    def test_operations_bound_in_admission(self):
        bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS, policy=ResourcePolicy(max_operations=60))
        bn.apply(AddPartition("p"))
        bn.apply(AddEvidence("p", EvidenceBlock("b0", "s", eye(2), eye(2), (F(1), F(2))), CLEAN))
        rep = bn.assess(AdmissionQuery("identity", (1, 1), F(100), CHEB))
        self.assertIs(rep.disposition, D.RESOURCE_EXHAUSTED)  # not NOT_ADMITTED, not NONIDENTIFIABLE
        roomy = BunnyNet(2, assumptions=FULL_ASSUMPTIONS)
        roomy.apply(AddPartition("p"))
        roomy.apply(AddEvidence("p", EvidenceBlock("b0", "s", eye(2), eye(2), (F(1), F(2))), CLEAN))
        self.assertIs(roomy.assess(AdmissionQuery("identity", (1, 1), F(100), CHEB)).disposition, D.ADMITTED)

    def test_estimators_report_exhaustion(self):
        tight = Meter(ResourcePolicy(max_dimension=2))
        r = linear_identifiability(((1, 0, 0), (0, 1, 0), (0, 0, 1)), (1, 0, 0), tight)
        self.assertIs(r.disposition, D.RESOURCE_EXHAUSTED)
        r = blue(LinearModel(eye(3), eye(3)), (1, 0, 0), Meter(ResourcePolicy(max_operations=5)))
        self.assertIs(r.disposition, D.RESOURCE_EXHAUSTED)

    def test_refinement_budget_yields_unresolved_not_a_verdict(self):
        # U = sqrt(2) + sqrt(3) + sqrt(5) vs u_max just above it: decided with budget, unresolved without
        u_max = F(5383, 1000)  # sqrt2 + sqrt3 + sqrt5 = 5.38233...
        decided = admit_radius(u_max, F(0), (F(2), F(3)), F(1), F(5))
        self.assertIs(decided.disposition, D.ADMITTED)
        near = admit_radius(F(5382332347, 10**9), F(0), (F(2), F(3)), F(1), F(5),
                            Meter(ResourcePolicy(max_sqrt_refinements=1)))
        self.assertIs(near.disposition, D.SEARCH_UNRESOLVED)
        self.assertLessEqual(near.radius_lower, near.radius_upper)
        resolved = admit_radius(F(5382332347, 10**9), F(0), (F(2), F(3)), F(1), F(5))
        self.assertIs(resolved.disposition, D.NOT_ADMITTED)  # 5.382332347 < sqrt2 + sqrt3 + sqrt5


if __name__ == "__main__":
    unittest.main()
