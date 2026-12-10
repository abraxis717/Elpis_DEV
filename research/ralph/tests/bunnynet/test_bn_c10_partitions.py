"""BN-C10: provenance partitions, merging and revocation.

Merging preserves nominal inference exactly, keeps DIRECTIONS terms, may only enlarge the
RHO term (certified exactly) and can flip an admission; the loss of individual
revocability is reported at proposal time. Revocation is exact for sole-source partitions
and for fully retained partitions (replay), including correlated evidence, and is refused
otherwise.
"""
import unittest
from fractions import Fraction as F

from bn_fixtures import FULL_ASSUMPTIONS, eye
from ralph.bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BiasModel, BlockProvenance, BunnyNet,
                            CoverageSpec, EvidenceBlock, MergePartitions, RevokeSource, UNBOUNDED)
from ralph.bunnynet.contracts import Disposition as D
from ralph.bunnynet.provenance import merge_resolution_certificate, partition_bias_terms
from ralph.bunnynet.sufficient_state import batch_reference, contribution
from ralph.bunnynet.uncertainty import sqrt_interval

CHEB = CoverageSpec("CHEBYSHEV", F(1, 4))


def blk(i, src, design, cov, z, cross=()):
    return EvidenceBlock(i, src, design, cov, z, cross)


def build(retain=False):
    bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS)
    bn.apply(AddPartition("a", retain_raw=retain))
    bn.apply(AddPartition("b", retain_raw=retain))
    bn.apply(AddEvidence("a", blk("a0", "sa", eye(2), eye(2), (F(1), F(2))), BlockProvenance(rho_sq=F(1, 16))))
    bn.apply(AddEvidence("b", blk("b0", "sb", ((1, 1),), ((1,),), (F(3),)), BlockProvenance(rho_sq=F(9, 16))))
    bn.apply(AddEvidence("b", blk("b1", "sb", ((1, -1),), ((2,),), (F(-1),)),
                         BlockProvenance(bias=BiasModel(((1,),), F(1, 8), "declared offset spec"))))
    return bn


class Merge(unittest.TestCase):
    def test_nominal_inference_is_preserved_exactly(self):
        bn = build()
        q = AdmissionQuery("identity", (1, 0), F(100), CHEB)
        before = bn.assess(q)
        self.assertIs(bn.apply(MergePartitions("a", "b", "ab")).disposition, D.COMMITTED)
        after = bn.assess(q)
        self.assertEqual((before.estimate, before.variance), (after.estimate, after.variance))
        self.assertEqual(before.bias_rational, after.bias_rational)  # DIRECTIONS terms unchanged

    def test_rho_term_can_only_grow_and_growth_is_certified(self):
        bn = build()
        q = AdmissionQuery("identity", (1, 0), F(100), CHEB)
        before = bn.assess(q)
        beta = before.dictionary_estimator
        pa, pb = bn.state.partition("a"), bn.state.partition("b")
        (_, sa, xa), (_, sb, xb) = partition_bias_terms(pa, beta)[:3], partition_bias_terms(pb, beta)[:3]
        self.assertTrue(merge_resolution_certificate(pa.rho_sq, xa, pb.rho_sq, xb))
        bn.apply(MergePartitions("a", "b", "ab"))
        (sab,) = bn.assess(q).bias_sqrt_terms
        self.assertEqual(sab, (pa.rho_sq + pb.rho_sq) * (xa + xb))
        lo_sep = sqrt_interval(sa, 64)[0] + sqrt_interval(sb, 64)[0]
        self.assertGreater(sqrt_interval(sab, 64)[0], lo_sep)  # strictly coarser for this target

    def test_merge_can_flip_admission(self):
        bn = build()
        rep = bn.assess(AdmissionQuery("identity", (1, 0), F(10), CHEB))
        u = rep.radius_upper + F(1, 10**6)  # admitted before the merge
        self.assertIs(bn.assess(AdmissionQuery("identity", (1, 0), u, CHEB)).disposition, D.ADMITTED)
        bn.apply(MergePartitions("a", "b", "ab"))
        self.assertIs(bn.assess(AdmissionQuery("identity", (1, 0), u, CHEB)).disposition, D.NOT_ADMITTED)

    def test_revocation_loss_is_reported_before_commit(self):
        bn = build(retain=False)
        prop = bn.propose(MergePartitions("a", "b", "ab"))
        self.assertEqual(dict(prop.outcome.details)["revocation_lost"], ("sa", "sb"))
        bn_r = build(retain=True)
        prop_r = bn_r.propose(MergePartitions("a", "b", "ab"))
        self.assertEqual(dict(prop_r.outcome.details)["revocation_lost"], ())


class Revocation(unittest.TestCase):
    def test_sole_source_partition_is_dropped_exactly(self):
        bn = build()
        self.assertIs(bn.apply(RevokeSource("sa")).disposition, D.COMMITTED)
        ref = BunnyNet(2, assumptions=FULL_ASSUMPTIONS)
        ref.apply(AddPartition("b"))
        ref.apply(AddEvidence("b", blk("b0", "sb", ((1, 1),), ((1,),), (F(3),)), BlockProvenance(rho_sq=F(9, 16))))
        ref.apply(AddEvidence("b", blk("b1", "sb", ((1, -1),), ((2,),), (F(-1),)),
                              BlockProvenance(bias=BiasModel(((1,),), F(1, 8), "declared offset spec"))))
        self.assertEqual(bn.state.combined(), ref.state.combined())

    def test_merged_without_raw_evidence_cannot_revoke(self):
        bn = build(retain=False)
        bn.apply(MergePartitions("a", "b", "ab"))
        before = bn.state.digest()
        out = bn.apply(RevokeSource("sa"))
        self.assertIs(out.disposition, D.UNSUPPORTED_UNCERTIFIED)
        self.assertEqual(bn.state.digest(), before)
        self.assertEqual(bn.audit_log()[-1][2:], ("UNSUPPORTED_UNCERTIFIED", out.obligation))

    def test_merged_with_raw_evidence_replays_exactly(self):
        bn = build(retain=True)
        bn.apply(MergePartitions("a", "b", "ab"))
        self.assertIs(bn.apply(RevokeSource("sb")).disposition, D.COMMITTED)
        self.assertEqual(bn.state.combined().W, contribution(eye(2), eye(2), (F(1), F(2))).W)
        self.assertEqual(bn.state.combined(), batch_reference([blk("a0", "sa", eye(2), eye(2), (F(1), F(2)))]))

    def test_correlated_revocation_uses_the_marginal_of_kept_evidence(self):
        bn = BunnyNet(1, assumptions=FULL_ASSUMPTIONS)
        bn.apply(AddPartition("p", retain_raw=True))
        x = blk("x", "s1", ((1,),), ((2,),), (F(3),))
        y = blk("y", "s2", ((1,),), ((1,),), (F(5),), cross=(("x", ((1,),)),))
        w = blk("w", "s3", ((1,),), ((3,),), (F(4),), cross=(("y", ((F(1, 2),),)),))
        for b in (x, y, w):
            self.assertIs(bn.apply(AddEvidence("p", b, BlockProvenance(clean=True))).disposition, D.COMMITTED)
        self.assertEqual(bn.state.combined(), batch_reference([x, y, w]))
        self.assertIs(bn.apply(RevokeSource("s2")).disposition, D.COMMITTED)
        # x and w were only correlated through y's declarations: their marginal is independent
        self.assertEqual(bn.state.combined(), batch_reference([x, blk("w", "s3", ((1,),), ((3,),), (F(4),))]))


class UnboundedProvenance(unittest.TestCase):
    def test_unbounded_partition_blocks_only_when_used(self):
        bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS)
        bn.apply(AddPartition("clean"))
        bn.apply(AddPartition("wild"))
        bn.apply(AddEvidence("clean", blk("c", "sc", ((1, 0),), ((1,),), (F(2),)), BlockProvenance(clean=True)))
        bn.apply(AddEvidence("wild", blk("w", "sw", ((0, 1),), ((1,),), (F(9),)), UNBOUNDED))
        ok = bn.assess(AdmissionQuery("identity", (1, 0), F(10), CHEB))
        self.assertIs(ok.disposition, D.ADMITTED)  # the estimator puts zero weight on the wild partition
        self.assertIn(("wild", 0, 0, 0, True), ok.partition_terms)
        bad = bn.assess(AdmissionQuery("identity", (0, 1), F(10), CHEB))
        self.assertIs(bad.disposition, D.UNCERTIFIED_EVIDENCE)
        self.assertIn("wild", bad.obligation)


class CorrelatedGroupProvenance(unittest.TestCase):
    """Bias terms inside a jointly whitened group use y = Sigma_g^{-1} X_g beta, not the block's own whitening."""

    def build(self, z_y, prov_y):
        bn = BunnyNet(1, assumptions=FULL_ASSUMPTIONS)
        bn.apply(AddPartition("p", retain_raw=True))
        bn.apply(AddEvidence("p", blk("x", "sx", ((1,),), ((1,),), (F(2),)), BlockProvenance(clean=True)))
        y = blk("y", "sy", ((1,),), ((2,),), (z_y,), cross=(("x", ((F(9, 10),),)),))
        self.assertIs(bn.apply(AddEvidence("p", y, prov_y)).disposition, D.COMMITTED)
        return bn

    def test_directions_bound_is_attained_by_the_actual_response(self):
        r = F(1, 4)
        prov = BlockProvenance(bias=BiasModel(((1,),), r, "declared offset on y"))
        q = AdmissionQuery("identity", (1,), F(100), CHEB)
        base = self.build(F(3), prov).assess(q)
        shifted = self.build(F(3) + r, prov).assess(q)
        response = abs(shifted.estimate - base.estimate)
        self.assertEqual(base.bias_rational, response)  # exact and tight
        # the per-block formula (block covariance only) would report a different, wrong value
        naive = r * abs(F(1, 2) * base.dictionary_estimator[0])
        self.assertNotEqual(naive, response)

    def test_rho_bound_covers_the_worst_whitened_perturbation(self):
        rho_sq = F(1, 9)
        q = AdmissionQuery("identity", (1,), F(100), CHEB)
        base = self.build(F(3), BlockProvenance(rho_sq=rho_sq)).assess(q)
        unit = self.build(F(4), BlockProvenance(rho_sq=rho_sq)).assess(q)
        g = unit.estimate - base.estimate  # response of tau_hat to a unit shift of z_y
        # worst eta_y with eta^2 / 2 <= rho^2 gives response^2 = rho^2 * 2 * g^2
        worst_sq = rho_sq * 2 * g * g
        (sq,) = base.bias_sqrt_terms
        self.assertGreaterEqual(sq, worst_sq)


if __name__ == "__main__":
    unittest.main()
