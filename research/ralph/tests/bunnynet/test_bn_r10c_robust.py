"""R10C: intervals certified under a bounded declared family of models (``bunnynet.robust``).

The hull over plausible hypotheses, elimination with its own budget, the dispositions, the binding
to one evidence authority, replay, and the adversarial controls of R10 section 10 that concern model
families: unsupported elimination, omission of the true model, common-mode agreement with falsehood,
colluding faults, forged and stale reports, identity collisions and resource exhaustion."""
import random
import unittest
from dataclasses import replace
from fractions import Fraction as F

from ralph.bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BunnyNet, CoverageSpec, Disposition as D,
                            EvidenceBlock, RevokeSource)
from ralph.bunnynet.contracts import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE,
                                      LINEAR_MODEL, NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, BiasModel)
from ralph.bunnynet.provenance import UNBOUNDED, BlockProvenance
from ralph.bunnynet.resources import ResourcePolicy
from ralph.bunnynet.robust import (WIDE, Hypothesis, ModelFamily, elimination_test, robust_assess,
                                   single_partition_stats, verify_robust)

ASSUMPTIONS = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
               BOUNDED_SYSTEMATIC_PERTURBATION)
DECL = {"CA": (4, None), "CB": (4, None), "FS": (1, 2), "FB": (1, 2), "AN": (1, 1), "UX": (1, "unbounded")}
GROUP = ("CA", "CB", "FS", "FB")
ALPHA, DELTA = F(1, 5), F(1, 20)


def prov(bias):
    if bias is None:
        return BlockProvenance(clean=True)
    if bias == "unbounded":
        return UNBOUNDED
    return BlockProvenance(bias=BiasModel(((1,),), bias, "test declaration"))


def make(readings, assumptions=ASSUMPTIONS, policy=None) -> BunnyNet:
    bn = BunnyNet(1, assumptions=assumptions, **({"policy": policy} if policy else {}))
    for s in sorted({s for s, _ in readings}):
        assert bn.apply(AddPartition(s)).disposition is D.COMMITTED
    for i, (s, v) in enumerate(readings):
        var, bias = DECL[s]
        out = bn.apply(AddEvidence(s, EvidenceBlock(f"{s}{i}", s, ((1,),), ((var,),), (v,)), prov(bias)))
        assert out.disposition is D.COMMITTED, out
    return bn


def leave_out(state, sets, delta=DELTA, scope="AT_MOST_ONE_SOURCE_VIOLATES", name="F") -> ModelFamily:
    hyps = [Hypothesis("all" if not S else "-" + "-".join(S), tuple(RevokeSource(s) for s in S)) for S in sets]
    return ModelFamily(name, scope, state.digest(), hyps, delta)


def f1(state, sources, delta=DELTA) -> ModelFamily:
    return leave_out(state, [()] + [(s,) for s in sources], delta)


def sources_of(readings) -> tuple:
    return tuple(sorted({s for s, _ in readings}))


HONEST = [("CA", 10), ("CA", 11), ("CA", 9), ("CB", 10), ("CB", 12), ("FS", 11), ("FB", 10)]
ONE_FAULT = [("CA", 10), ("CA", 11), ("CA", 9), ("CB", 10), ("CB", 12), ("FS", 11), ("FB", 35)]
COLLUDING = [("CA", 0), ("CA", 1), ("CA", -1), ("FS", 20), ("FB", 20)]  # truth 0; FS and FB agree on 20
COMMON = [("CA", 6), ("CB", 7), ("FS", 6), ("FB", 5)]  # truth 0; the whole group is off by about +6


def direct_radius(readings, transitions, alpha):
    bn = make(readings)
    for t in transitions:
        assert bn.apply(t).disposition is D.COMMITTED
    rep, _ = bn.admit(AdmissionQuery("identity", (1,), WIDE, CoverageSpec("CHEBYSHEV", alpha)))
    return rep.estimate, rep.radius_upper


class Hull(unittest.TestCase):
    def test_hull_is_the_union_of_the_surviving_intervals(self):
        bn = make(HONEST)
        rep = robust_assess(bn.state, f1(bn.state, sources_of(HONEST)), alpha=ALPHA, u_max=6)
        self.assertEqual(rep.disposition, "CERTIFIED_UNDER_BOUNDED_FAMILY")
        self.assertEqual(rep.consistency, "CONSISTENT")
        self.assertEqual(rep.lower, min(r.interval[0] for r in rep.results))
        self.assertEqual(rep.upper, max(r.interval[1] for r in rep.results))
        for r in rep.results:
            self.assertLessEqual(rep.lower, r.interval[0])
            self.assertGreaterEqual(rep.upper, r.interval[1])

    def test_no_multiplicity_penalty(self):
        # each hypothesis's interval is exactly its own fixed-time interval at alpha, whatever the family size
        bn = make(HONEST)
        big = robust_assess(bn.state, f1(bn.state, sources_of(HONEST)), alpha=ALPHA, u_max=6)
        small = robust_assess(bn.state, leave_out(bn.state, [()]), alpha=ALPHA, u_max=6)
        self.assertEqual(big.result("all").radius, small.result("all").radius)
        for r in big.results:
            S = () if r.name == "all" else (r.name[1:],)
            est, rad = direct_radius(HONEST, [RevokeSource(s) for s in S], ALPHA)
            self.assertEqual((r.estimate, r.radius), (est, rad))

    def test_elimination_does_not_spend_the_answer_budget(self):
        bn = make(ONE_FAULT)
        reps = {d: robust_assess(bn.state, f1(bn.state, sources_of(ONE_FAULT), d), alpha=ALPHA, u_max=6)
                for d in (F(0), F(1, 20), F(1, 10))}
        radii = {d: [r.radius for r in rep.results] for d, rep in reps.items()}
        self.assertEqual(radii[F(0)], radii[F(1, 20)])
        self.assertEqual(radii[F(0)], radii[F(1, 10)])
        self.assertEqual(reps[F(0)].eliminated(), ())
        self.assertEqual(reps[F(0)].consistency, "NOT_TESTED")
        self.assertEqual(reps[F(1, 20)].surviving(), ("-FB",))
        self.assertIn("alpha+delta=1/5+1/20", reps[F(1, 20)].claim)
        # without elimination the fault stays in the hull: wider, never narrower
        self.assertGreater(reps[F(0)].radius, reps[F(1, 20)].radius)

    def test_alpha_plus_delta_must_stay_below_one(self):
        bn = make(HONEST)
        fam = f1(bn.state, sources_of(HONEST), F(1, 2))
        self.assertEqual(robust_assess(bn.state, fam, alpha=F(1, 2), u_max=6).disposition, "INVALID_SPECIFICATION")
        self.assertEqual(robust_assess(bn.state, fam, alpha=F(0), u_max=6).disposition, "INVALID_SPECIFICATION")


class Elimination(unittest.TestCase):
    def test_exact_threshold(self):
        # CA, CB: V = 4 each, no bias; one pair, k^2 = 1/delta = 20: edge iff |t1 - t2|^2 > 20 * 8 = 160
        for gap, edge in ((12, False), (13, True)):
            st = make([("CA", 0), ("CB", gap)]).state
            self.assertEqual(elimination_test(st, "identity", (F(1),), DELTA)[0], edge)
        # FS, FB: V = 1 each, bias 2 each: edge iff (|t1 - t2| - 4)^2 > 40
        for gap, edge in ((10, False), (11, True)):
            st = make([("FS", 0), ("FB", gap)]).state
            self.assertEqual(elimination_test(st, "identity", (F(1),), DELTA)[0], edge)

    def test_bonferroni_over_testable_pairs(self):
        st = make(HONEST).state
        _, pairs, _ = elimination_test(st, "identity", (F(1),), DELTA)
        self.assertEqual(pairs, 6)  # four single-source partitions
        st = make([("CA", 0), ("CB", 12), ("FS", 0)]).state  # three pairs: k^2 = 60, the CA-CB gap of 12 passes
        self.assertEqual(elimination_test(st, "identity", (F(1),), DELTA)[:2], (False, 3))

    def test_unsupported_elimination_is_refused(self):
        # delta = 0: nothing is eliminated and the gross fault stays in the hull
        bn = make(ONE_FAULT)
        rep = robust_assess(bn.state, f1(bn.state, sources_of(ONE_FAULT), F(0)), alpha=ALPHA, u_max=6)
        self.assertEqual(rep.eliminated(), ())
        self.assertEqual(rep.consistency, "NOT_TESTED")
        self.assertNotEqual(rep.disposition, "CERTIFIED_UNDER_BOUNDED_FAMILY")  # the fault keeps the hull wide

    def test_the_test_premise_is_the_substrates_independence_declaration(self):
        # Var(t_i - t_j) = V_i + V_j needs INDEPENDENT_BLOCKS; without it BunnyNet admits no evidence block at
        # all, so no pair exists to test and nothing can be eliminated (robust.py also refuses to test then)
        no_ind = tuple(a for a in ASSUMPTIONS if a != INDEPENDENT_BLOCKS)
        bn = BunnyNet(1, assumptions=no_ind)
        bn.apply(AddPartition("CA"))
        out = bn.apply(AddEvidence("CA", EvidenceBlock("CA0", "CA", ((1,),), ((4,),), (10,)), prov(None)))
        self.assertIs(out.disposition, D.UNSUPPORTED_ASSUMPTION)
        rep = robust_assess(bn.state, leave_out(bn.state, [()]), alpha=ALPHA, u_max=60)
        self.assertEqual((rep.disposition, rep.eliminated(), rep.consistency), ("UNIDENTIFIABLE", (), "NOT_TESTED"))

    def test_false_elimination_rate_is_bounded_by_delta(self):
        # honest data at the declared variances (+-2 / +-1 with equal probability) and offsets at the bound
        rng, eliminated, trials = random.Random(11), 0, 300
        for _ in range(trials):
            readings = [(s, (2 if s == "FS" else -2 if s == "FB" else 0) + rng.choice((-1, 1)) * (2 if DECL[s][0] == 4
                                                                                            else 1))
                        for s in GROUP for _ in range(rng.randint(1, 3))]
            st = make(readings).state
            eliminated += elimination_test(st, "identity", (F(1),), DELTA)[0]
        self.assertLessEqual(eliminated, trials * DELTA)

    def test_partitions_that_cannot_identify_alone_are_not_tested(self):
        st = make([("CA", 0), ("UX", 100)]).state  # the unbounded partition is never a test witness
        stats = single_partition_stats(st, "identity", (F(1),))
        self.assertEqual(set(stats), {"CA"})
        self.assertEqual(elimination_test(st, "identity", (F(1),), DELTA), (False, 0, ()))


class Dispositions(unittest.TestCase):
    def test_single_fault_is_isolated(self):
        bn = make(ONE_FAULT)
        rep = robust_assess(bn.state, f1(bn.state, sources_of(ONE_FAULT)), alpha=ALPHA, u_max=3)
        self.assertEqual(rep.disposition, "CERTIFIED_UNDER_BOUNDED_FAMILY")
        self.assertEqual(rep.consistency, "INCONSISTENT")
        self.assertEqual(rep.surviving(), ("-FB",))
        self.assertTrue(rep.lower <= 10 <= rep.upper)

    def test_family_refuted(self):
        bn = make(ONE_FAULT)
        rep = robust_assess(bn.state, leave_out(bn.state, [()]), alpha=ALPHA, u_max=6)
        self.assertEqual((rep.disposition, rep.consistency), ("FAMILY_REFUTED", "FAMILY_REFUTED"))
        self.assertIsNone(rep.lower)
        self.assertEqual(rep.claim, "")

    def test_insufficient_evidence_reports_the_hull_without_a_claim(self):
        bn = make(HONEST)
        rep = robust_assess(bn.state, f1(bn.state, sources_of(HONEST)), alpha=ALPHA, u_max=2)
        self.assertEqual(rep.disposition, "INSUFFICIENT_EVIDENCE")
        self.assertIsNotNone(rep.lower)
        self.assertEqual(rep.claim, "")

    def test_unresolved_when_a_survivor_has_unbounded_influential_evidence(self):
        readings = [("CA", 0), ("CB", 1), ("UX", 0)]
        bn = make(readings)
        rep = robust_assess(bn.state, f1(bn.state, sources_of(readings)), alpha=ALPHA, u_max=6)
        self.assertEqual(rep.disposition, "UNRESOLVED")
        self.assertEqual(rep.result("all").status, D.UNCERTIFIED_EVIDENCE.value)
        self.assertEqual(rep.result("-UX").status, "BOUNDED")

    def test_resource_exhaustion_without_partial_mutation(self):
        bn = make(HONEST, policy=ResourcePolicy(max_operations=20))
        before, log = bn.state.digest(), bn.audit_log()
        rep = robust_assess(bn.state, f1(bn.state, sources_of(HONEST)), alpha=ALPHA, u_max=6)
        self.assertEqual(rep.disposition, "UNRESOLVED")
        self.assertTrue(all(r.status == D.RESOURCE_EXHAUSTED.value for r in rep.results))
        self.assertEqual((bn.state.digest(), bn.audit_log()), (before, log))


class ModelOmissionAndCommonMode(unittest.TestCase):
    def test_colluding_faults_defeat_a_family_that_omits_the_true_model(self):
        bn = make(COLLUDING)
        srcs = sources_of(COLLUDING)
        one = robust_assess(bn.state, f1(bn.state, srcs), alpha=ALPHA, u_max=6)
        # the documented hazard: under a false scope the only survivor is the colluders' model
        self.assertEqual(one.surviving(), ("-CA",))
        self.assertEqual(one.disposition, "CERTIFIED_UNDER_BOUNDED_FAMILY")
        self.assertFalse(one.lower <= 0 <= one.upper)
        self.assertIn("CONDITIONAL_ON_SCOPE[AT_MOST_ONE_SOURCE_VIOLATES]", one.claim)
        two = robust_assess(bn.state, leave_out(bn.state, [()] + [(s,) for s in srcs] +
                                                [("CA", "FB"), ("CA", "FS"), ("FB", "FS")], scope="AT_MOST_TWO"),
                            alpha=ALPHA, u_max=6)
        self.assertIn("-FB-FS", two.surviving())  # the true model (CA alone) cannot be eliminated
        self.assertNotEqual(two.disposition, "CERTIFIED_UNDER_BOUNDED_FAMILY")

    def test_common_mode_agreement_with_falsehood(self):
        # consistency is not a reliability certificate: the group agrees, the test sees nothing, the claim is false
        bn = make(COMMON)
        rep = robust_assess(bn.state, f1(bn.state, GROUP), alpha=ALPHA, u_max=6)
        self.assertEqual(rep.consistency, "CONSISTENT")
        self.assertEqual(rep.disposition, "CERTIFIED_UNDER_BOUNDED_FAMILY")
        self.assertFalse(rep.lower <= 0 <= rep.upper)
        for word in ("RELIABLE", "VERIFIED", "VALIDATED"):
            self.assertNotIn(word, rep.claim)

    def test_common_mode_hypothesis_without_an_anchor_is_unidentifiable(self):
        bn = make(COMMON)
        fam = leave_out(bn.state, [()] + [(s,) for s in GROUP] + [GROUP], scope="ONE_VIOLATOR_OR_COMMON_MODE")
        rep = robust_assess(bn.state, fam, alpha=ALPHA, u_max=6)
        self.assertEqual(rep.disposition, "UNIDENTIFIABLE")
        self.assertEqual(rep.result("-" + "-".join(GROUP)).status, "UNIDENTIFIABLE")
        self.assertIsNone(rep.lower)

    def test_an_independent_anchor_restores_a_valid_hull(self):
        readings = COMMON + [("AN", 0), ("AN", 1)]
        bn = make(readings)
        fam = leave_out(bn.state, [()] + [(s,) for s in sources_of(readings)] + [GROUP], scope="ONE_OR_COMMON")
        rep = robust_assess(bn.state, fam, alpha=ALPHA, u_max=8)
        self.assertEqual(rep.disposition, "CERTIFIED_UNDER_BOUNDED_FAMILY")
        self.assertTrue(rep.lower <= 0 <= rep.upper)

    def test_a_free_common_offset_is_the_group_revoked(self):
        # (theta, c) with the group on rows (1, 1) and the anchor on (1, 0): theta's BLUE ignores the group
        def two_dim(with_anchor):
            bn = BunnyNet(2, assumptions=ASSUMPTIONS)
            rows = [(s, v, (1, 1)) for s, v in COMMON] + ([("AN", 0, (1, 0)), ("AN", 1, (1, 0))] if with_anchor else [])
            for s in sorted({s for s, _, _ in rows}):
                bn.apply(AddPartition(s))
            for i, (s, v, row) in enumerate(rows):
                var, bias = DECL[s]
                out = bn.apply(AddEvidence(s, EvidenceBlock(f"{s}{i}", s, (row,), ((var,),), (v,)), prov(bias)))
                self.assertIs(out.disposition, D.COMMITTED)
            return bn.admit(AdmissionQuery("identity", (1, 0), WIDE, CoverageSpec("CHEBYSHEV", ALPHA)))[0]

        d2 = two_dim(True)
        est, rad = direct_radius(COMMON + [("AN", 0), ("AN", 1)], [RevokeSource(s) for s in GROUP], ALPHA)
        self.assertEqual((d2.estimate, d2.radius_upper), (est, rad))
        self.assertIs(two_dim(False).disposition, D.NONIDENTIFIABLE_CERTIFIED)


class Integrity(unittest.TestCase):
    def setUp(self):
        self.bn = make(ONE_FAULT)
        self.fam = f1(self.bn.state, sources_of(ONE_FAULT))
        self.rep = robust_assess(self.bn.state, self.fam, alpha=ALPHA, u_max=3)

    def test_replay(self):
        self.assertEqual(verify_robust(self.rep, self.bn.state, self.fam, alpha=ALPHA, u_max=3), ())

    def test_forged_reports_fail_replay(self):
        forged = [replace(self.rep, lower=self.rep.lower + 1), replace(self.rep, disposition="INSUFFICIENT_EVIDENCE"),
                  replace(self.rep, results=tuple(replace(r, eliminated=False) for r in self.rep.results)),
                  replace(self.rep, delta=F(1, 2))]
        for f in forged:
            self.assertNotEqual(verify_robust(f, self.bn.state, self.fam, alpha=ALPHA, u_max=3), ())

    def test_stale_base_is_rejected(self):
        self.bn.apply(AddEvidence("CA", EvidenceBlock("CA99", "CA", ((1,),), ((4,),), (10,)), prov(None)))
        again = robust_assess(self.bn.state, self.fam, alpha=ALPHA, u_max=3)
        self.assertEqual(again.disposition, "REJECTED_STALE")
        self.assertIn("another base state", " ".join(verify_robust(self.rep, self.bn.state, self.fam, alpha=ALPHA,
                                                                   u_max=3)))

    def test_another_evidence_authority_is_rejected(self):
        other = make(HONEST)
        self.assertEqual(robust_assess(other.state, self.fam, alpha=ALPHA, u_max=3).disposition, "REJECTED_STALE")

    def test_identity_collision_is_refused(self):
        st = self.bn.state
        for hyps in ([Hypothesis("-CA", (RevokeSource("CA"),)), Hypothesis("-CA'", (RevokeSource("CA"),))],
                     [Hypothesis("a", (RevokeSource("CA"), RevokeSource("FS"))),
                      Hypothesis("b", (RevokeSource("FS"), RevokeSource("CA")))]):
            rep = robust_assess(st, ModelFamily("F", "S", st.digest(), hyps, DELTA), alpha=ALPHA, u_max=3)
            self.assertEqual(rep.disposition, "INVALID_SPECIFICATION")
            self.assertIn("identity collision", rep.detail)

    def test_underivable_hypothesis_is_refused(self):
        st = self.bn.state
        fam = ModelFamily("F", "S", st.digest(), [Hypothesis("-AN", (RevokeSource("AN"),))], DELTA)
        rep = robust_assess(st, fam, alpha=ALPHA, u_max=3)
        self.assertEqual(rep.disposition, "INVALID_SPECIFICATION")
        self.assertIn("cannot be derived", rep.detail)

    def test_malformed_families(self):
        st = self.bn.state
        h = Hypothesis("all")
        bad = [ModelFamily("F", "S", st.digest(), [], DELTA), ModelFamily("F", "S", st.digest(), [h, h], DELTA),
               ModelFamily("F", "S", st.digest(), [h], F(1)), ModelFamily("F", " ", st.digest(), [h], DELTA),
               ModelFamily("F", "S", "xyz", [h], DELTA),
               ModelFamily("F", "S", st.digest(), [h], DELTA, verifier_version="other"),
               ModelFamily("F", "S", st.digest(), ["all"], DELTA)]
        for fam in bad:
            self.assertEqual(robust_assess(st, fam, alpha=ALPHA, u_max=3).disposition, "INVALID_SPECIFICATION")

    def test_assessment_is_pure(self):
        before, log = self.bn.state.digest(), self.bn.audit_log()
        robust_assess(self.bn.state, self.fam, alpha=ALPHA, u_max=3)
        self.assertEqual((self.bn.state.digest(), self.bn.audit_log()), (before, log))


if __name__ == "__main__":
    unittest.main()
