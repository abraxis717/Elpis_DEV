"""R10B: finite-family coverage contracts and allocation.

The contract arithmetic, its binding to the live state, replay of the allocation, value-blindness,
the typed exclusion statuses, zero allowances, parity of the infinite-schedule allocation with
UNION_SCHEDULE, and the adversarial controls of R10 section 10 that concern allocation."""
import unittest
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as F

from ralph.bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BunnyNet, CoverageSpec, Disposition as D,
                            EvidenceBlock, RevokeSource)
from ralph.bunnynet.contracts import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE,
                                      LINEAR_MODEL, NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, BiasModel)
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.family import (OK, allocate, build_family, family_query, member_designs, required_alpha,
                                   verify_family)
from ralph.bunnynet.family_contract import ALLOCATED, ZERO_VARIANCE, FamilyContract, FamilyMember
from ralph.bunnynet.provenance import BlockProvenance
from ralph.bunnynet.resources import ResourcePolicy
from ralph.bunnynet.uncertainty import PI_SQUARED_UPPER

ASSUMPTIONS = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
               BOUNDED_SYSTEMATIC_PERTURBATION)
DECL = {"CA": (4, None), "CB": (4, None), "FS": (1, 2), "FB": (1, 2)}  # the R9F registry
FAMILY = (("all", ()), ("-FB", (RevokeSource("FB"),)), ("-FS", (RevokeSource("FS"),)), ("-CA", (RevokeSource("CA"),)))
RICH = [("CA", 500), ("CA", 503), ("CA", 498), ("CA", 501), ("CB", 499), ("CB", 502), ("CB", 500), ("CB", 497),
        ("FS", 501), ("FB", 530)]  # FB contradicts the rest


def make(readings, assumptions=ASSUMPTIONS) -> BunnyNet:
    bn = BunnyNet(1, assumptions=assumptions)
    for s in sorted({s for s, _ in readings}):
        assert bn.apply(AddPartition(s)).disposition is D.COMMITTED
    for i, (s, v) in enumerate(readings):
        var, bias = DECL[s]
        prov = BlockProvenance(clean=True) if bias is None else BlockProvenance(bias=BiasModel(((1,),), bias, "test"))
        out = bn.apply(AddEvidence(s, EvidenceBlock(f"{s}{i}", s, ((1,),), ((var,),), (v,)), prov))
        assert out.disposition is D.COMMITTED, out
    return bn


def member_bn(readings, transitions) -> BunnyNet:
    bn = make(readings)
    for t in transitions:
        assert bn.apply(t).disposition is D.COMMITTED
    return bn


def admit_member(readings, contract, name):
    transitions = dict(FAMILY)[name] if name in dict(FAMILY) else ()
    bn = member_bn(readings, transitions)
    query = family_query(contract, name)
    rep, cert = bn.admit(query)
    return bn, query, rep, cert


class RequiredAllocation(unittest.TestCase):
    def test_rational_geometry(self):
        # U_j = B + sqrt(V / alpha) <= U  <=>  alpha >= V / (U - B)^2
        self.assertEqual(required_alpha(F(1, 4), F(1), (), 3), (OK, F(1, 16), True))
        self.assertEqual(required_alpha(F(1, 4), F(3), (), 3)[0], "BIAS_EXCEEDS_TOLERANCE")
        self.assertEqual(required_alpha(F(1, 4), F(4), (), 3)[0], "BIAS_EXCEEDS_TOLERANCE")
        self.assertEqual(required_alpha(F(4), F(0), (), 1)[0], "INADMISSIBLE_AT_ANY_ALLOCATION")
        self.assertEqual(required_alpha(F(0), F(3), (), 3), (ZERO_VARIANCE, F(0), True))
        self.assertEqual(required_alpha(F(0), F(7, 2), (), 3)[0], "BIAS_EXCEEDS_TOLERANCE")

    def test_sqrt_terms_give_a_certified_sufficient_allocation(self):
        status, need, exact = required_alpha(F(1, 4), F(1, 2), (F(2),), 3)
        self.assertEqual(status, OK)
        self.assertFalse(exact)
        with localcontext() as ctx:
            ctx.prec = 80  # B + sqrt(2) + sqrt(V / need) <= U, checked well beyond float precision
            radius = Decimal(1) / 2 + Decimal(2).sqrt() + (Decimal(1) / 4 / (Decimal(need.numerator) /
                                                                           Decimal(need.denominator))).sqrt()
            self.assertLessEqual(radius, 3)
            self.assertGreater(radius, 3 - Decimal(10) ** -15)  # sufficient, and not wastefully so

    def test_negative_inputs_are_refused(self):
        with self.assertRaises(SpecificationError):
            required_alpha(F(-1), F(0), (), 3)

    def test_exactly_the_required_allocation_is_admitted_and_less_is_not(self):
        readings = RICH[:8] + [("FS", 501)]
        (d,) = member_designs(make(readings).state, (("all", ()),), model="identity", target=(1,), u_max=3)
        self.assertEqual(d.status, OK)
        self.assertTrue(d.required_exact)
        contract, _ = build_family(make(readings).state, (("all", ()),), u_max=3, alpha_total=d.required,
                                   rule="GEOMETRY")
        self.assertEqual(contract.members[0].alpha, d.required)
        rep, cert = make(readings).admit(family_query(contract, "all"))
        self.assertIs(rep.disposition, D.ADMITTED)
        self.assertEqual(rep.radius_upper, 3)  # B + sqrt(V / alpha_req) = U exactly
        less = FamilyContract(**{**contract.__dict__, "alpha_total": d.required,
                                 "members": (replace(contract.members[0], alpha=d.required * F(999, 1000)),)})
        self.assertIs(make(readings).assess(family_query(less, "all")).disposition, D.NOT_ADMITTED)


class Allocation(unittest.TestCase):
    def designs(self, readings=RICH, u=3):
        return member_designs(make(readings).state, FAMILY, model="identity", target=(1,), u_max=u)

    def test_designs_carry_no_estimate(self):
        for d in self.designs():
            self.assertFalse(hasattr(d, "estimate"))

    def test_rules_respect_the_budget_exactly(self):
        designs = self.designs()
        for rule, kw in (("INFINITE_SCHEDULE", {}), ("EQUAL", {}), ("GEOMETRY", {}),
                         ("UTILITY", {"weights": {"all": 5, "-FB": 2, "-FS": 2, "-CA": 0}}), ("SINGLE", {"single": "-FB"})):
            alloc = allocate(designs, rule, F(1, 5), **kw)
            total = sum(a for a, _ in alloc.values())
            self.assertLessEqual(total, F(1, 5), rule)
            for name, (a, status) in alloc.items():
                self.assertEqual(a > 0, status == ALLOCATED, (rule, name))
        self.assertLess(sum(a for a, _ in allocate(designs, "INFINITE_SCHEDULE", F(1, 5)).values()), F(1, 5))

    def test_infinite_schedule_is_the_union_schedule_by_position(self):
        alloc = allocate(self.designs(), "INFINITE_SCHEDULE", F(1, 5))
        for j, (name, _) in enumerate(FAMILY, start=1):
            a, status = alloc[name]
            if status == ALLOCATED:
                self.assertEqual(a, 6 * F(1, 5) / (PI_SQUARED_UPPER * j * j))

    def test_geometry_covers_every_feasible_member_when_the_budget_allows(self):
        designs = self.designs()
        need = {d.name: d.required for d in designs if d.status == OK}
        self.assertEqual(len(need), 4)
        total = sum(need.values()) * F(11, 10)  # feasible: sum of the required allocations <= alpha_total
        alloc = allocate(designs, "GEOMETRY", total)
        for name, r in need.items():
            self.assertGreaterEqual(alloc[name][0], r)
            self.assertEqual(alloc[name][1], ALLOCATED)
        self.assertEqual(sum(a for a, _ in alloc.values()), total)
        # at a budget below the sum, the declared priority decides and the shortfall is recorded
        short = allocate(designs, "GEOMETRY", F(1, 5))
        self.assertEqual(short["-CA"][1], "BUDGET_EXHAUSTED")
        self.assertEqual(sum(a for a, _ in short.values()), F(1, 5))

    def test_geometry_reports_budget_exhaustion(self):
        designs = self.designs()
        tight = min(d.required for d in designs if d.status == OK) * F(3, 2)
        alloc = allocate(designs, "GEOMETRY", tight, priority=[n for n, _ in FAMILY])
        self.assertIn("BUDGET_EXHAUSTED", {s for _, s in alloc.values()})

    def test_utility_maximizes_declared_weight_among_feasible_subsets(self):
        designs = self.designs()
        by = {d.name: d for d in designs}
        total = by["-FB"].required + by["-FS"].required  # room for two leave-one-out members, not more
        alloc = allocate(designs, "UTILITY", total, weights={"all": 1, "-FB": 3, "-FS": 3, "-CA": 0})
        chosen = {n for n, (a, s) in alloc.items() if s == ALLOCATED}
        self.assertIn("-FB", chosen)
        self.assertIn("-FS", chosen)

    def test_typed_exclusions(self):
        # bias above the tolerance: only fast (biased) sources
        designs = member_designs(make([("FS", 500), ("FB", 501)]).state, (("all", ()),), model="identity",
                                 target=(1,), u_max=2)
        self.assertEqual(designs[0].status, "BIAS_EXCEEDS_TOLERANCE")
        # unidentifiable: every source revoked
        both = (("none", (RevokeSource("FS"), RevokeSource("FB"))),)
        self.assertEqual(member_designs(make([("FS", 500), ("FB", 501)]).state, both, model="identity", target=(1,),
                                        u_max=3)[0].status, "UNIDENTIFIABLE")
        # refused transition: revoking a source that is not there
        refused = member_designs(make(RICH).state, (("-ZZ", (RevokeSource("ZZ"),)),), model="identity", target=(1,),
                                 u_max=3)[0]
        self.assertEqual(refused.status, "TRANSITION_REFUSED")
        # unsupported assumptions: no zero-mean-noise declaration
        weak = tuple(a for a in ASSUMPTIONS if a != ZERO_MEAN_NOISE)
        self.assertEqual(member_designs(make(RICH, weak).state, (("all", ()),), model="identity", target=(1,),
                                        u_max=3)[0].status, D.UNSUPPORTED_ASSUMPTION.value)
        # zero target: zero variance, no allocation needed
        z = member_designs(make(RICH).state, (("all", ()),), model="identity", target=(0,), u_max=3)[0]
        self.assertEqual((z.status, z.required), (ZERO_VARIANCE, 0))

    def test_resource_exhaustion_is_typed_and_mutates_nothing(self):
        base = make(RICH).state
        tight = replace(base, policy=ResourcePolicy(max_operations=20))
        before = tight.digest()
        designs = member_designs(tight, FAMILY, model="identity", target=(1,), u_max=3)
        self.assertEqual(tight.digest(), before)
        for d in designs:
            self.assertIn(d.status, (D.RESOURCE_EXHAUSTED.value, "TRANSITION_REFUSED"), d)
            if d.status == "TRANSITION_REFUSED":
                self.assertIn("ResourceExhausted", d.detail)
        self.assertIn(D.RESOURCE_EXHAUSTED.value, {d.status for d in designs})
        alloc = allocate(designs, "GEOMETRY", F(1, 5))
        self.assertEqual({a for a, _ in alloc.values()}, {0})  # nothing allocated to an unresolved member

    def test_unknown_rule_and_bad_priority_are_refused(self):
        with self.assertRaises(SpecificationError):
            allocate(self.designs(), "BEST_LOOKING", F(1, 5))
        with self.assertRaises(SpecificationError):
            allocate(self.designs(), "GEOMETRY", F(1, 5), priority=["all"])
        with self.assertRaises(SpecificationError):
            member_designs(make(RICH).state, (("a", ()), ("a", ())), model="identity", target=(1,), u_max=3)


class ValueBlindness(unittest.TestCase):
    def test_allocation_does_not_depend_on_the_values(self):
        shifted = [(s, v + (37 if s == "FB" else -11)) for s, v in RICH]
        for rule in ("INFINITE_SCHEDULE", "EQUAL", "GEOMETRY"):
            a, _ = build_family(make(RICH).state, FAMILY, u_max=3, alpha_total=F(1, 5), rule=rule)
            b, _ = build_family(make(shifted).state, FAMILY, u_max=3, alpha_total=F(1, 5), rule=rule)
            self.assertEqual([(m.name, m.alpha, m.status) for m in a.members],
                             [(m.name, m.alpha, m.status) for m in b.members], rule)
            self.assertNotEqual(a.base_digest, b.base_digest)  # the contract still binds the evidence itself

    def test_member_designs_do_not_read_values(self):
        shifted = [(s, v * 3 + 1) for s, v in RICH]
        strip = lambda ds: [(d.name, d.status, d.variance, d.bias_rational, d.required) for d in ds]
        self.assertEqual(strip(member_designs(make(RICH).state, FAMILY, model="identity", target=(1,), u_max=3)),
                         strip(member_designs(make(shifted).state, FAMILY, model="identity", target=(1,), u_max=3)))


class Admission(unittest.TestCase):
    def setUp(self):
        self.contract, self.designs = build_family(make(RICH).state, FAMILY, u_max=3, alpha_total=F(1, 5),
                                                   rule="GEOMETRY")

    def test_every_allocated_member_is_admitted_on_its_own_state_and_commits(self):
        for m in self.contract.members:
            bn, query, rep, cert = admit_member(RICH, self.contract, m.name)
            if m.status == ALLOCATED:
                self.assertIs(rep.disposition, D.ADMITTED, m.name)
                self.assertIn("FINITE_FAMILY_UNION_CONDITIONAL_ON_MEMBER_VALIDITY:GEOMETRY:" + m.name,
                              rep.coverage_claim)
                self.assertEqual(rep.k_squared, 1 / m.alpha)
                self.assertIs(bn.commit_answer(query, cert).disposition, D.COMMITTED)

    def test_member_evaluated_on_another_state_is_stale(self):
        # the "-FB" member's query on the all-sources state: a different evidence state
        rep = make(RICH).assess(family_query(self.contract, "-FB"))
        self.assertIs(rep.disposition, D.REJECTED_STALE)
        self.assertIn("live state", rep.obligation)

    def test_stale_certificate_after_new_evidence(self):
        bn, query, rep, cert = admit_member(RICH, self.contract, "-FB")
        self.assertIs(rep.disposition, D.ADMITTED)
        bn.apply(AddEvidence("CA", EvidenceBlock("late", "CA", ((1,),), ((4,),), (500,)), BlockProvenance(clean=True)))
        self.assertIs(bn.commit_answer(query, cert).disposition, D.REJECTED_STALE)
        self.assertIs(bn.assess(query).disposition, D.REJECTED_STALE)  # and no fresh admission either

    def test_forged_contract_cannot_reuse_a_certificate(self):
        bn, query, rep, cert = admit_member(RICH, self.contract, "-FB")
        members = tuple(replace(m, alpha=m.alpha * 2) if m.name == "-FB" else
                        (replace(m, alpha=m.alpha / 4) if m.status == ALLOCATED else m) for m in self.contract.members)
        forged = replace(self.contract, members=members)
        out = bn.commit_answer(family_query(forged, "-FB"), cert)
        self.assertIs(out.disposition, D.REJECTED_CERTIFICATE)

    def test_over_budget_contract_is_invalid(self):
        members = tuple(replace(m, alpha=m.alpha * 2) if m.status == ALLOCATED else m for m in self.contract.members)
        over = replace(self.contract, members=members)
        self.assertTrue(any("alpha_total" in v for v in over.violations()))
        _, _, rep, cert = admit_member(RICH, over, "all")
        self.assertIs(rep.disposition, D.INVALID_SPECIFICATION)
        self.assertIsNone(cert)

    def test_status_and_allocation_must_agree(self):
        m0 = self.contract.members[0]
        for bad in (replace(m0, alpha=F(0)), replace(m0, status="BIAS_EXCEEDS_TOLERANCE")):
            c = replace(self.contract, members=(bad,) + self.contract.members[1:])
            self.assertTrue(c.violations())

    def test_zero_allowance_admits_only_zero_variance(self):
        m0 = self.contract.members[0]
        zero = replace(self.contract, members=(replace(m0, alpha=F(0), status=ZERO_VARIANCE),)
                       + self.contract.members[1:])
        self.assertEqual(zero.violations(), ())
        rep = make(RICH).assess(family_query(zero, "all"))
        self.assertIs(rep.disposition, D.NOT_ADMITTED)
        self.assertIn("zero allowance", rep.obligation)
        zc, _ = build_family(make(RICH).state, (("all", ()),), target=(0,), u_max=3, alpha_total=F(1, 5),
                             rule="EQUAL")
        self.assertEqual((zc.members[0].alpha, zc.members[0].status), (0, ZERO_VARIANCE))
        self.assertIs(make(RICH).assess(AdmissionQuery("identity", (0,), 3, family_query(zc, "all").coverage))
                      .disposition, D.ADMITTED)

    def test_excluded_member_is_not_admitted(self):
        c, _ = build_family(make(RICH).state, FAMILY, u_max=3, alpha_total=F(1, 5), rule="SINGLE", single="all")
        self.assertEqual(c.member("-FB").status, "EXCLUDED_BY_RULE")
        _, _, rep, _ = admit_member(RICH, c, "-FB")
        self.assertIs(rep.disposition, D.NOT_ADMITTED)
        self.assertIn("excluded", rep.obligation)

    def test_query_must_be_the_contracts(self):
        q = family_query(self.contract, "all")
        rep = make(RICH).assess(AdmissionQuery("identity", (1,), F(7, 2), q.coverage))
        self.assertIs(rep.disposition, D.INVALID_SPECIFICATION)
        rep = make(RICH).assess(AdmissionQuery("identity", (2,), 3, q.coverage))
        self.assertIs(rep.disposition, D.INVALID_SPECIFICATION)

    def test_contract_assumptions_must_be_declared_by_the_live_state(self):
        c = replace(self.contract, assumptions=tuple(sorted(ASSUMPTIONS + ("EXTRA_DECLARATION",))))
        rep = make(RICH).assess(family_query(c, "all"))
        self.assertIs(rep.disposition, D.INVALID_SPECIFICATION)
        self.assertIn("assumptions", rep.obligation)

    def test_data_dependent_scope_and_other_verifiers_are_refused(self):
        honest = replace(self.contract, observation_scope="ALLOCATION_CHOSEN_AFTER_THE_DATA_LOOK")
        self.assertIs(make(RICH).assess(family_query(honest, "all")).disposition, D.INVALID_SPECIFICATION)
        other = replace(self.contract, verifier_version="some-other-verifier/9")
        self.assertIs(make(RICH).assess(family_query(other, "all")).disposition, D.INVALID_SPECIFICATION)

    def test_spec_shape(self):
        with self.assertRaises(SpecificationError):
            CoverageSpec("CHEBYSHEV", F(1, 5), "FINITE_FAMILY")  # no contract
        with self.assertRaises(SpecificationError):
            CoverageSpec("CHEBYSHEV", F(1, 4), "FINITE_FAMILY", family=self.contract, member="all")  # alpha differs
        with self.assertRaises(SpecificationError):
            CoverageSpec("CHEBYSHEV", F(1, 5), "FINITE_FAMILY", 2, family=self.contract, member="all")
        with self.assertRaises(SpecificationError):
            CoverageSpec("CHEBYSHEV", F(1, 5), "UNION_SCHEDULE", 2, family=self.contract, member="all")
        with self.assertRaises(SpecificationError):
            CoverageSpec("GAUSSIAN", F(1, 5), "FINITE_FAMILY", family=self.contract, member="all")


class Replay(unittest.TestCase):
    def setUp(self):
        self.base = make(RICH).state
        self.contract, _ = build_family(self.base, FAMILY, u_max=3, alpha_total=F(1, 5), rule="GEOMETRY")

    def test_honest_contract_replays(self):
        self.assertEqual(verify_family(self.contract, self.base, FAMILY), ())
        u, _ = build_family(self.base, FAMILY, u_max=3, alpha_total=F(1, 5), rule="UTILITY",
                            weights={"all": 5, "-FB": 2, "-FS": 2}, provenance="development seeds")
        self.assertEqual(verify_family(u, self.base, FAMILY), ())

    def test_allocation_moved_after_the_data_look_is_detected(self):
        # internally valid (same total), admitted by BunnyNet, but not the declared rule's output
        a = {m.name: m.alpha for m in self.contract.members}
        moved = tuple(replace(m, alpha=a["all"] + a["-FB"] - F(1, 1000)) if m.name == "-FB" else
                      (replace(m, alpha=F(1, 1000)) if m.name == "all" else m) for m in self.contract.members)
        forged = replace(self.contract, members=moved)
        self.assertEqual(forged.violations(), ())
        _, _, rep, _ = admit_member(RICH, forged, "-FB")
        self.assertIs(rep.disposition, D.ADMITTED)  # BunnyNet alone cannot see the leakage
        bad = verify_family(forged, self.base, FAMILY)
        self.assertTrue(any("not the rule's" in v for v in bad), bad)

    def test_rule_inputs_changed_after_the_look_are_detected(self):
        relabelled = replace(self.contract, allocation_rule="EQUAL")
        self.assertTrue(verify_family(relabelled, self.base, FAMILY))

    def test_member_from_another_evidence_authority_is_detected(self):
        other = make(RICH + [("CB", 501)])
        alien = other.state
        for t in dict(FAMILY)["-FB"]:
            other.apply(t)
        members = tuple(replace(m, state_digest=other.state.digest()) if m.name == "-FB" else m
                        for m in self.contract.members)
        spliced = replace(self.contract, members=members)
        rep, _ = other.admit(family_query(spliced, "-FB"))
        self.assertIs(rep.disposition, D.ADMITTED)  # the binding check sees only the selected member
        self.assertTrue(any("does not derive" in v for v in verify_family(spliced, self.base, FAMILY)))
        self.assertTrue(any("different evidence authority" in v for v in verify_family(self.contract, alien, FAMILY)))

    def test_duplicate_member_states_are_refused(self):
        m0 = self.contract.members[0]
        dup = replace(self.contract, members=self.contract.members + (replace(m0, name="all-again", alpha=F(0),
                                                                              status="EXCLUDED_BY_RULE"),))
        self.assertTrue(any("share one evidence state" in v for v in dup.violations()))


class R9Parity(unittest.TestCase):
    def test_r9_canonical_encodings_are_unchanged(self):
        self.assertEqual(CoverageSpec("CHEBYSHEV", F(1, 4)).canonical(), "Coverage(CHEBYSHEV,1/4,FIXED_TIME,1,False,None)")
        self.assertEqual(CoverageSpec("CHEBYSHEV", F(1, 4), "UNION_SCHEDULE", 3, True).canonical(),
                         "Coverage(CHEBYSHEV,1/4,UNION_SCHEDULE,3,True,None)")

    def test_infinite_schedule_family_admits_exactly_as_union_schedule(self):
        for readings in (RICH, RICH[:6] + [("FS", 500), ("FB", 502)], RICH[2:] + [("FS", 499)]):
            for u in (3, 6, F(5, 2)):
                contract, designs = build_family(make(readings).state, FAMILY, u_max=u, alpha_total=F(1, 5),
                                                 rule="INFINITE_SCHEDULE")
                for j, (name, transitions) in enumerate(FAMILY, start=1):
                    bn = member_bn(readings, transitions)
                    union = bn.assess(AdmissionQuery("identity", (1,), u,
                                                     CoverageSpec("CHEBYSHEV", F(1, 5), "UNION_SCHEDULE", j, True)))
                    fam = bn.assess(family_query(contract, name))
                    self.assertIs(fam.disposition, union.disposition, (name, u))
                    if fam.disposition is D.ADMITTED:
                        self.assertEqual((fam.k_squared, fam.radius_upper, fam.estimate),
                                         (union.k_squared, union.radius_upper, union.estimate))


if __name__ == "__main__":
    unittest.main()
