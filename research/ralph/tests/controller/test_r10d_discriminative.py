"""R10D: discriminative acquisition (``ralph.discriminative``; torch-free).

The design evaluator against general BunnyNet (its oracle), the ten-correlated-versus-one-calibration
case, complementarity seen by the exact recursion and missed by the myopic J rule, minimax exclusion of
undeclared availability (checked against a brute-force minimax recursion), the nonidentifiability of an
absolute common-mode offset from observations that share it, the declaration ledger's statuses, the
indistinguishable pair, the entropy and round-robin baselines, and the validation of every input."""
import random
import unittest
from fractions import Fraction as F

from ralph.bunnynet.contracts import Disposition as D
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.governor import AdmissionQuery, EpistemicGovernor
from ralph.bunnynet.resources import Meter
from ralph.bunnynet.robust import derive_states, robust_assess
from ralph.bunnynet.uncertainty import CoverageSpec
from ralph.contracts import TerminalRewards
from ralph.controller import ExactPolicy, LookaheadPolicy, NoAcquisitionPolicy
from ralph.decision import evaluate_policy, one_step_values, plan
from ralph.discriminative import (CM_MODEL, CM_TARGET, EXCLUDED_UNDECLARED, FAMILY_KINDS, INDEPENDENT_FIELD,
                                  NC_MODEL, NC_TARGET, OFFSET_TARGET, SHARED_CHAIN, SHARED_FIELD, STANDARD,
                                  CalibrationProblem, DesignBelief, DesignEvaluator, EntropyPolicy, Instrument,
                                  RoundRobinPolicy, availability_ledger, binomial_tail, build_family, bundle_value,
                                  declaration_ledger, design_state, explanations, information, present_sources,
                                  run_design_episode, statuses)

G = SHARED_CHAIN
INST = (
    Instrument("CA", SHARED_FIELD, G, 4, None, 1, 1),
    Instrument("CB", SHARED_FIELD, G, 4, None, 1, 1),
    Instrument("FS", SHARED_FIELD, G, 1, 2, 1, 1),
    Instrument("FB", SHARED_FIELD, G, 1, 2, 1, 1),
    Instrument("AN", INDEPENDENT_FIELD, "AN", 1, 1, 3, F(4, 5)),
    Instrument("ST", STANDARD, G, 1, 1, 2, 1),
)
ALPHA, DELTA = F(1, 5), F(1, 20)
REWARDS = TerminalRewards(12, 0)
CANON = {"CA": 2, "CB": 2, "FS": 2, "FB": 2}


def problem(u, *, instruments=INST, kind="F1_CM", budget=10, delta=DELTA):
    ev = DesignEvaluator(instruments, kind, alpha=ALPHA, u_max=u, delta=delta)
    return CalibrationProblem(ev, REWARDS, budget)


def readings(spec):
    """{instrument: (value, ...)} -> ((instrument, index, value), ...)."""
    return tuple((s, k, v) for s, vs in spec.items() for k, v in enumerate(vs))


def assess(state, model, target, u, alpha=ALPHA):
    return EpistemicGovernor().assess(state, AdmissionQuery(model, target, u, CoverageSpec("CHEBYSHEV", alpha)),
                                      Meter(state.policy))


class Differential(unittest.TestCase):
    """The design evaluator is a specialization of BunnyNet's assessment; general BunnyNet is its oracle."""

    def test_evaluator_matches_bunnynet(self):
        rng = random.Random(20)
        checked = 0
        for _ in range(70):
            counts = {i.name: rng.choice((0, 0, 1, 2, 3)) for i in INST}
            if not any(counts.values()):
                continue
            u = rng.choice((2, 3, 4, 6))
            kind = rng.choice(sorted(FAMILY_KINDS))
            ev = DesignEvaluator(INST, kind, alpha=ALPHA, u_max=u, delta=DELTA)
            views = {v.name: v for v in ev.explain(ev.counts(counts))}
            bn = design_state(tuple((s, k, rng.randint(-5, 5)) for s, n in counts.items() for k in range(n)), INST)
            fam = build_family(bn.state, kind, INST, DELTA)
            self.assertEqual({h.name for h in fam.hypotheses}, set(views))
            states, failures = derive_states(bn.state, fam)
            self.assertEqual(failures, ())
            for h in fam.hypotheses:
                v, st = views[h.name], states[h.name]
                rep = assess(st, h.model, h.target, u)
                self.assertEqual(v.identifiable, rep.disposition is not D.NONIDENTIFIABLE_CERTIFIED, (counts, h.name))
                self.assertEqual(v.pinned, rep.disposition is D.ADMITTED, (counts, u, h.name, rep.obligation))
                if v.identifiable:
                    self.assertEqual(v.variance, rep.variance)
                    self.assertEqual(v.bias, rep.bias_rational or 0)
                    self.assertEqual(rep.bias_sqrt_terms, ())
                checked += 1
        self.assertGreater(checked, 150)

    def test_values_never_enter_the_evaluator(self):
        ev = DesignEvaluator(INST, "F1_CM", alpha=ALPHA, u_max=6, delta=DELTA)
        c = ev.counts(CANON)
        self.assertEqual(ev.explain(c), ev.explain(tuple(c)))
        # the same design with different values gives the same BunnyNet variance and bias
        a = design_state(readings({"CA": (1, 2), "FS": (3, 4)}), INST)
        b = design_state(readings({"CA": (90, -7), "FS": (0, 55)}), INST)
        for st in (a.state, b.state):
            rep = assess(st, NC_MODEL, NC_TARGET, 6)
            self.assertEqual(rep.variance, F(2, 5))  # precision 2/4 + 2/1

    def test_design_state_is_delivery_order_invariant(self):
        r = readings({"FS": (3, 4), "AN": (1,), "CA": (9, 8, 7)})
        a = design_state(r, INST)
        b = design_state(tuple(reversed(r)), INST)
        self.assertEqual(a.state.digest(), b.state.digest())
        self.assertEqual(present_sources(a.state), ("AN", "CA", "FS"))
        with self.assertRaises(SpecificationError):
            design_state((("ZZ", 0, 1),), INST)
        with self.assertRaises(SpecificationError):  # duplicate reading identity
            design_state((("FS", 0, 1), ("FS", 0, 2)), INST)


class CorrelatedVersusCalibration(unittest.TestCase):
    """Ten readings that share the chain offset are worth less than one independent calibration reading."""

    def test_ten_correlated_worth_less_than_one_calibration(self):
        pr = problem(6)
        b = pr.start(CANON)
        self.assertEqual(pr.evaluator.unpinned(b.counts), ("CM",))
        voi10, j10 = bundle_value(pr, b, ("FS",) * 10)
        voi1, j1 = bundle_value(pr, b, ("AN",))
        self.assertEqual((voi10, j10), (0, -10))
        self.assertEqual((voi1, j1), (F(48, 5), F(33, 5)))  # 4/5 * 12, minus the cost 3
        # ... although the ten carry ten times the information about theta under "no common offset"
        nc10 = information(INST, pr.evaluator.counts({**CANON, "FS": 12}), "NC", F(1, 10000))
        nc1 = information(INST, pr.evaluator.counts({**CANON, "AN": 1}), "NC", F(1, 10000))
        self.assertGreater(nc10, nc1)
        # no number of chain readings identifies theta under a common offset
        for n in (1, 10, 100):
            view = {v.name: v for v in pr.evaluator.explain(pr.evaluator.counts({**CANON, "FS": n}))}
            self.assertFalse(view["CM"].identifiable)

    def test_bundle_value_matches_the_outcome_model(self):
        pr = problem(6)
        b = pr.start(CANON)
        voi, j = bundle_value(pr, b, ("AN", "AN"))
        self.assertEqual(voi, (1 - F(1, 5) ** 2) * 12)
        self.assertEqual(j, voi - 6)
        self.assertEqual(bundle_value(pr, b, ()), (0, 0))


class Complementarity(unittest.TestCase):
    def test_exact_sees_what_myopic_misses(self):
        pr = problem(3)
        b = pr.start(CANON)
        self.assertEqual(pr.terminal(b), (0, "ABSTAIN"))
        js = dict(one_step_values(pr, b))
        self.assertTrue(js and all(j < 0 for j in js.values()), js)
        p = plan(pr, b)
        self.assertEqual(p.value, F(474, 125))
        self.assertEqual(p.choice, "AN")
        self.assertIsNone(plan(pr, b, depth=1).choice)  # the myopic rule stops at value 0
        value, _ = evaluate_policy(pr, b, ExactPolicy())
        self.assertEqual(value, p.value)
        self.assertEqual(evaluate_policy(pr, b, LookaheadPolicy(1))[0], 0)

    def test_myopic_suffices_when_one_reading_pins(self):
        pr = problem(6)
        b = pr.start(CANON)
        p = plan(pr, b)
        self.assertEqual(p.value, 10)  # ST pins the offset for a cost of 2
        self.assertEqual(p.choice, "ST")
        js = dict(one_step_values(pr, b))
        self.assertEqual(js["ST"], 10)
        self.assertEqual(js["AN"], F(33, 5))
        self.assertEqual(plan(pr, b, depth=1).choice, "ST")


class MinimaxAvailability(unittest.TestCase):
    """An instrument without a declared success probability is excluded from planning. Checked against a
    brute-force recursion in which an adversary decides every attempt on such an instrument."""

    UNDECLARED = tuple(Instrument(i.name, i.row, i.chain, i.variance, i.bias_bound, i.cost,
                                  None if i.name == "AN" else i.success) for i in INST)

    def minimax(self, pr, b, memo):
        k = pr.key(b)
        if k in memo:
            return memo[k]
        best = pr.terminal(b)[0]
        for i in pr.instruments:
            if b.spent + i.cost > pr.budget:
                continue
            if i.success is None:  # the adversary picks the outcome of the attempt
                v = min(self.minimax(pr, pr.advance(b, i.name, ok), memo) for ok in (True, False)) - i.cost
            else:
                v = -i.cost + sum((p * self.minimax(pr, nb, memo) for p, nb in pr.outcomes(b, i.name)), F(0))
            best = max(best, v)
        memo[k] = best
        return best

    def test_excluded_with_reason(self):
        pr = problem(3, instruments=self.UNDECLARED)
        self.assertNotIn("AN", pr.plannable)
        self.assertEqual(pr.excluded, (("AN", EXCLUDED_UNDECLARED),))
        b = pr.start(CANON)
        self.assertNotIn("AN", pr.actions(b))
        with self.assertRaises(SpecificationError):
            pr.outcomes(b, "AN")

    def test_brute_force_minimax_equals_the_plan_without_it(self):
        for u, start in ((3, CANON), (6, CANON), (3, {"CA": 1, "FS": 1}), (6, {"FS": 2, "FB": 1})):
            pr = problem(u, instruments=self.UNDECLARED, budget=7)
            b = pr.start(start)
            self.assertEqual(self.minimax(pr, b, {}), plan(pr, b).value, (u, start))
        # declared, the same instrument would have value at u3: exclusion is a consequence of the minimax
        declared, undeclared = problem(3, budget=7), problem(3, instruments=self.UNDECLARED, budget=7)
        self.assertGreater(plan(declared, declared.start(CANON)).value,
                           plan(undeclared, undeclared.start(CANON)).value)


class CommonModeNonidentifiability(unittest.TestCase):
    def test_chain_only_designs_carry_a_witness_at_every_count(self):
        for n in (1, 3, 25):
            bn = design_state(readings({"FS": tuple(range(n)), "CA": (0, 1)}), INST)
            for target in (CM_TARGET, OFFSET_TARGET):
                rep = assess(bn.state, CM_MODEL, target, 10 ** 6)
                self.assertIs(rep.disposition, D.NONIDENTIFIABLE_CERTIFIED)
                w = rep.witness
                self.assertEqual(w[0] + w[1], 0)  # orthogonal to the shared row (1, 1)
                self.assertNotEqual(target[0] * w[0] + target[1] * w[1], 0)
            ev = DesignEvaluator(INST, "F1_CM", alpha=ALPHA, u_max=10 ** 6, delta=DELTA)
            cm = [v for v in ev.explain(ev.counts({"FS": n, "CA": 2})) if v.name == "CM"][0]
            self.assertFalse(cm.identifiable)
            fam = build_family(bn.state, "F1_CM", INST, DELTA)
            rep = robust_assess(bn.state, fam, alpha=ALPHA, u_max=10 ** 6)
            self.assertFalse(rep.certified)
            self.assertEqual(rep.result("CM").status, "UNIDENTIFIABLE")
            chain = declaration_ledger(bn.state, fam, rep, INST, alpha=ALPHA)[-1]
            self.assertEqual((chain.subject, chain.status), ("CHAIN:" + G, "UNVERIFIED"))
            self.assertTrue(chain.witness)
            self.assertIsNone(chain.interval)

    def test_common_mode_agreement_with_falsehood(self):
        # every chain reading agrees on theta + 30; no data from the chain can reveal the 30
        bn = design_state(readings({"CA": (130, 130), "CB": (130,), "FS": (130,), "FB": (130,)}), INST)
        fam = build_family(bn.state, "F1", INST, DELTA)  # a family that omits the common offset
        rep = robust_assess(bn.state, fam, alpha=ALPHA, u_max=6)
        self.assertTrue(rep.certified)
        self.assertFalse(rep.lower <= 100 <= rep.upper)  # certified, consistent and false: the scope failed
        fam_cm = build_family(bn.state, "F1_CM", INST, DELTA)
        rep_cm = robust_assess(bn.state, fam_cm, alpha=ALPHA, u_max=6)
        self.assertFalse(rep_cm.certified)  # the family with the offset declines


class Ledger(unittest.TestCase):
    def ledger(self, spec, kind="F1_CM", u=6):
        bn = design_state(readings(spec), INST)
        fam = build_family(bn.state, kind, INST, DELTA)
        rep = robust_assess(bn.state, fam, alpha=ALPHA, u_max=u)
        return bn, fam, rep, declaration_ledger(bn.state, fam, rep, INST, alpha=ALPHA)

    def test_within_chain_agreement_is_evidence_backed_only(self):
        _, _, _, led = self.ledger({"CA": (10, 11), "FS": (10, 10), "FB": (11,)})
        st = statuses(led)
        self.assertEqual(st["CA"], "EVIDENCE_BACKED")
        self.assertEqual(st["FS"], "EVIDENCE_BACKED")
        self.assertEqual(st["CB"], "CALLER_DECLARED")
        self.assertEqual(st["AN"], "CALLER_DECLARED")
        self.assertEqual(st["ST"], "CALLER_DECLARED")
        self.assertEqual(st["CHAIN:" + G], "UNVERIFIED")
        fs = [d for d in led if d.subject == "FS"][0]
        self.assertEqual(fs.partners, ("CA", "FB"))

    def test_external_reference_calibrates(self):
        _, _, _, led = self.ledger({"CA": (10, 11), "FS": (10, 10), "AN": (10,)})
        st = statuses(led)
        self.assertEqual(st["FS"], "EXTERNALLY_CALIBRATED")
        self.assertEqual(st["AN"], "EXTERNALLY_CALIBRATED")
        chain = led[-1]
        self.assertEqual(chain.status, "EXTERNALLY_CALIBRATED")
        self.assertEqual(chain.partners, ("AN",))
        lo, hi = chain.interval
        self.assertTrue(lo <= 0 <= hi)

    def test_standard_is_never_tested_and_bounds_the_offset(self):
        _, _, _, led = self.ledger({"FS": (10, 10), "FB": (10,), "ST": (0,)})
        st = statuses(led)
        self.assertEqual(st["ST"], "UNVERIFIED")
        self.assertIn("NOT_TESTED", [d for d in led if d.subject == "ST"][0].basis)
        self.assertEqual(st["CHAIN:" + G], "EXTERNALLY_CALIBRATED")

    def test_offset_refuted_by_reference(self):
        _, _, _, led = self.ledger({"FS": (40, 40), "FB": (40,), "ST": (30, 30)})
        chain = led[-1]
        self.assertEqual(chain.status, "REFUTED")
        self.assertGreater(chain.interval[0], 0)
        self.assertIn("jointly contradicted", chain.basis)  # it does not say which declaration failed

    def test_availability_audit(self):
        self.assertEqual(binomial_tail(3, 2, F(1, 5)), F(13, 125))
        self.assertEqual(binomial_tail(2, 0, F(1, 5)), 1)
        led = statuses(availability_ledger((("AN", False), ("AN", False), ("FS", True)), INST, level=DELTA))
        self.assertEqual(led["AVAILABILITY:AN"], "REFUTED")  # (1/5)^2 = 1/25 <= 1/20
        self.assertEqual(led["AVAILABILITY:FS"], "EVIDENCE_BACKED")
        self.assertEqual(led["AVAILABILITY:CA"], "CALLER_DECLARED")
        once = statuses(availability_ledger((("AN", False),), INST, level=DELTA))
        self.assertEqual(once["AVAILABILITY:AN"], "EVIDENCE_BACKED")  # 1/5 > 1/20: one failure is not evidence
        undeclared = MinimaxAvailability.UNDECLARED
        self.assertEqual(statuses(availability_ledger((), undeclared, level=DELTA))["AVAILABILITY:AN"], "UNVERIFIED")
        with self.assertRaises(SpecificationError):
            availability_ledger((("ZZ", True),), INST, level=DELTA)
        with self.assertRaises(SpecificationError):
            availability_ledger((), INST, level=1)

    def test_violator_refuted_without_common_offset_and_contested_with_it(self):
        spec = {"CA": (10, 10), "FS": (90,), "FB": (10, 11), "AN": (10,)}
        _, _, rep, led = self.ledger(spec, kind="F1")
        self.assertEqual(statuses(led)["FS"], "REFUTED")
        self.assertEqual(rep.surviving(), ("NC-FS",))
        _, _, rep_cm, led_cm = self.ledger(spec, kind="F1_CM")
        self.assertIn("CM", rep_cm.surviving())  # CM cannot test chain instruments against each other
        fs = [d for d in led_cm if d.subject == "FS"][0]
        self.assertEqual(fs.status, "UNVERIFIED")
        self.assertIn("CONTESTED", fs.basis)

    def test_stale_or_foreign_reports_rejected(self):
        bn, fam, rep, _ = self.ledger({"CA": (10, 11), "FS": (10,)})
        other = design_state(readings({"CA": (10, 11), "FS": (12,)}), INST)
        with self.assertRaises(SpecificationError):
            declaration_ledger(other.state, fam, rep, INST, alpha=ALPHA)
        fam2 = build_family(bn.state, "F1", INST, DELTA)
        with self.assertRaises(SpecificationError):
            declaration_ledger(bn.state, fam2, rep, INST, alpha=ALPHA)
        with self.assertRaises(SpecificationError):
            declaration_ledger(bn.state, fam, "certified", INST, alpha=ALPHA)


class Indistinguishable(unittest.TestCase):
    def test_reference_without_a_test_between_explanations(self):
        ev = DesignEvaluator(INST, "F1_CM", alpha=ALPHA, u_max=6, delta=DELTA)
        c = ev.counts({**CANON, "AN": 1})
        self.assertEqual(ev.indistinguishable(c), (("NC-AN", "CM"),))
        self.assertTrue(ev.pinned(c))  # pinned (best case over the data) but not guaranteed
        # data on which both survive: the chain reads theta + 30, the reference reads theta
        spec = {"CA": (130, 130), "CB": (130, 130), "FS": (130, 130), "FB": (130, 130), "AN": (100,)}
        bn = design_state(readings(spec), INST)
        fam = build_family(bn.state, "F1_CM", INST, DELTA)
        rep = robust_assess(bn.state, fam, alpha=ALPHA, u_max=6)
        self.assertIn("NC-AN", rep.surviving())
        self.assertIn("CM", rep.surviving())
        self.assertFalse(rep.certified)
        self.assertGreater(rep.upper - rep.lower, 30)
        # A standard pins the offset in the ledger, but the elimination test compares estimates of theta, and a
        # standard's readings alone estimate no theta: CM stays unlinked to every no-common-offset explanation.
        for extra in ({"ST": 1}, {"ST": 2, "AN": 1}):
            pairs = ev.indistinguishable(ev.counts({**CANON, **extra}))
            self.assertTrue(pairs and all(b == "CM" for _, b in pairs), pairs)
        st = ev.indistinguishable(ev.counts({**CANON, "ST": 1}))
        self.assertEqual(st, (("NC", "CM"), ("NC-CA", "CM"), ("NC-CB", "CM"), ("NC-FS", "CM"), ("NC-FB", "CM")))

    def test_no_test_without_delta(self):
        ev = DesignEvaluator(INST, "F1", alpha=ALPHA, u_max=6, delta=0)
        self.assertTrue(ev.indistinguishable(ev.counts({"CA": 1, "FS": 1})))
        ev = DesignEvaluator(INST, "F1", alpha=ALPHA, u_max=6, delta=DELTA)
        self.assertEqual(ev.indistinguishable(ev.counts({"CA": 1, "FS": 1, "FB": 1})), ())


class Baselines(unittest.TestCase):
    def run_policy(self, policy, u=6, start=CANON, deliver=lambda s: True):
        pr = problem(u)
        return run_design_episode(pr, policy, pr.start(start), deliver)

    def test_entropy_policies_ignore_tolerance_and_cost(self):
        for name, view, first in (("entropy_nc", "NC", "FS"), ("entropy_joint", "JOINT", "AN")):
            pol = EntropyPolicy(view, F(1, 10000))
            self.assertEqual(pol.name, name)
            eps = [self.run_policy(EntropyPolicy(view, F(1, 10000)), u=u) for u in (3, 6)]
            self.assertEqual(eps[0].steps, eps[1].steps)
            self.assertEqual(eps[0].steps[0][0], first)
            self.assertEqual(eps[0].stop, "NO_AFFORDABLE_ACTION")
            self.assertLessEqual(eps[0].final.spent, 10)

    def test_round_robin_cycles_in_declared_order(self):
        ep = self.run_policy(RoundRobinPolicy())
        self.assertEqual([s for s, _ in ep.steps], ["CA", "CB", "FS", "FB", "AN", "ST", "CA"])
        self.assertEqual(ep.final.spent, 10)
        self.assertEqual(ep.stop, "NO_AFFORDABLE_ACTION")

    def test_exact_policy_episode_and_failures(self):
        ep = self.run_policy(ExactPolicy(), u=6)
        self.assertEqual(ep.steps, (("ST", True),))
        self.assertEqual(ep.stop, "STOPPED")
        self.assertGreater(ep.planning_nodes, 0)
        # the anchor fails every time: exact keeps trying while the declared model says it pays
        ep = self.run_policy(ExactPolicy(), u=3, deliver=lambda s: s != "AN")
        self.assertTrue(all(s == "AN" or ok for s, ok in ep.steps))
        self.assertLessEqual(ep.final.spent, 10)
        self.assertEqual(self.run_policy(NoAcquisitionPolicy()).steps, ())

    def test_resource_exhaustion_stops_without_mutation(self):
        pr = problem(3)
        b = pr.start(CANON)
        ep = run_design_episode(pr, ExactPolicy(max_nodes=5), b, lambda s: self.fail("no acquisition expected"))
        self.assertTrue(ep.stop.startswith("RESOURCE_EXHAUSTED"))
        self.assertEqual((ep.steps, ep.final), ((), b))
        self.assertEqual(plan(pr, b).value, F(474, 125))  # the problem is unchanged

    def test_infeasible_choice_rejected(self):
        class Bad:
            name, nodes = "bad", 0

            def choose(self, problem, b):
                return "ZZ"

        with self.assertRaises(SpecificationError):
            self.run_policy(Bad())

    def test_beliefs_hold_no_values(self):
        seen = []

        class Spy:
            name, nodes = "spy", 0

            def choose(self, problem, b):
                seen.append(b)
                return None if b.attempts else "FS"

        self.run_policy(Spy())
        self.assertTrue(all(isinstance(b, DesignBelief) for b in seen))
        self.assertEqual({k for b in seen for k in vars(b)}, {"counts", "spent", "attempts"})


class Validation(unittest.TestCase):
    def test_instrument(self):
        ok = dict(name="AA", row=SHARED_FIELD, chain=G, variance=1, bias_bound=None, cost=1, success=1)
        Instrument(**ok)
        for bad in (dict(name="aa"), dict(name="AAA"), dict(row=(1, 2)), dict(chain="XX"), dict(variance=0),
                    dict(bias_bound=-1), dict(cost=0), dict(success=0), dict(success=F(3, 2)),
                    dict(row=INDEPENDENT_FIELD), dict(row=STANDARD, chain="XX")):
            with self.assertRaises(SpecificationError, msg=bad):
                Instrument(**{**ok, **bad})

    def test_instrument_sets(self):
        a = Instrument("AA", INDEPENDENT_FIELD, "X1", 1, 1, 1, 1)
        b = Instrument("AB", INDEPENDENT_FIELD, "X1", 1, 1, 1, 1)
        with self.assertRaises(SpecificationError):
            DesignEvaluator((a, b), "F1", alpha=ALPHA, u_max=1, delta=DELTA)  # a second chain shares X1
        with self.assertRaises(SpecificationError):
            DesignEvaluator((a, a), "F1", alpha=ALPHA, u_max=1, delta=DELTA)
        with self.assertRaises(SpecificationError):
            explanations("F9", (), INST)
        with self.assertRaises(SpecificationError):
            explanations("F1", ("ZZ",), INST)

    def test_levels_and_counts(self):
        for alpha, u, delta in ((0, 1, 0), (F(1, 2), 1, F(1, 2)), (F(1, 5), -1, 0), (F(1, 5), 1, -1)):
            with self.assertRaises(SpecificationError):
                DesignEvaluator(INST, "F1", alpha=alpha, u_max=u, delta=delta)
        ev = DesignEvaluator(INST, "F1", alpha=ALPHA, u_max=1, delta=DELTA)
        for bad in ((1,), (1, 1, 1, 1, 1, -1), (1, 1, 1, 1, 1, 1.0)):
            with self.assertRaises(SpecificationError):
                ev.explain(bad)
        with self.assertRaises(SpecificationError):
            ev.counts({"ZZ": 1})
        with self.assertRaises(SpecificationError):
            CalibrationProblem(ev, REWARDS, -1)
        with self.assertRaises(SpecificationError):
            EntropyPolicy("NC", 0)
        with self.assertRaises(SpecificationError):
            information(INST, ev.counts({}), "XY", 1)

    def test_budget_zero_has_no_actions(self):
        pr = problem(6, budget=0)
        b = pr.start(CANON)
        self.assertEqual(pr.actions(b), ())
        self.assertEqual(run_design_episode(pr, ExactPolicy(), b, lambda s: True).stop, "NO_AFFORDABLE_ACTION")


if __name__ == "__main__":
    unittest.main()
