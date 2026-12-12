"""R11D: the reasoning state, the declared outcome model, the admission replica, the planners and the runner
(``ralph.deliberation``).

Controls exercised here: R11-C12 (a diagnostic's outcome changes the best next action), R11-C13
(complementarity: no one-step value, positive multistep value), R11-C14 (the R10D design-necessary plan is
optimistic), R11-C15 (planned values are the exact expected consequences), R11-C17 (resource exhaustion is
an abstention, never an optimality claim; approximate plans carry bounds), R11-C18 (policies see reasoning
states only), R11-C19 (a forged certificate or an off-subject report is rejected), R11-C20 (a rejected
transition leaves the state unchanged), R11-C22 (masks prevent inadmissible operators) and the planning
key's sufficiency (states with equal keys have equal futures).
"""
import ast
import dataclasses
import random
import unittest
from fractions import Fraction as F
from pathlib import Path

from ralph import decision
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.robust import verify_robust
from ralph.decision import PlanningExhausted
from ralph.deliberation import (COARSE, NONE, PRECISE, Action, Admission, Context, DeclaredModel, Diagnostic,
                                DesignProblem, Noise, Objective, Observation, OutcomeProblem, ReasoningState,
                                RestrictedObjective, Scenario, Search, Source, TaskSpec, TransitionRejected,
                                canonical_state, commit_pair, committing_pairs, design_belief, initial_state,
                                initial_support, make_policy, pinned, rectangularity_check, run_episode,
                                transition)

SRC = Path(__file__).resolve().parents[2] / "src" / "ralph" / "deliberation.py"
LEVELS = dict(alpha=F(1, 5), delta=F(1, 20), u_max=F(3), ladder=(1, 2))


def task_c(cR=3, budget=4, pn=F(1, 2), f=5):
    return TaskSpec("C", "C_competing",
                    (Source("PA", 1, F(1, 2), PRECISE, suspect=True), Source("QB", 1, F(1, 2), PRECISE, suspect=True),
                     Source("RF", cR, F(1, 2), PRECISE)),
                    (), "AT_MOST_ONE", (-f, f), ((NONE, pn), ("PA", (1 - pn) / 2), ("QB", (1 - pn) / 2)),
                    reward=12, loss=12, abstain=0, budget=budget, initial=("PA", "QB"), **LEVELS)


def task_a(cE=2, cD=1, faults=(-5, 5)):
    return TaskSpec("A", "A_diagnostic",
                    (Source("E1", cE, F(1, 2), PRECISE, suspect=True), Source("E2", cE, F(1, 2), PRECISE, suspect=True)),
                    (Diagnostic("DG", cD, ("E1", "E2")),), "EXACTLY_ONE", faults, (("E1", F(1, 2)), ("E2", F(1, 2))),
                    reward=10, loss=10, abstain=0, budget=6, **LEVELS)


def task_b(cM=F(5, 2), pN=F(1)):
    return TaskSpec("B", "B_complementary",
                    (Source("CN", 1, F(2), COARSE, success=pN, persistent=pN < 1), Source("PM", cM, F(1, 2), PRECISE)),
                    (), "AT_MOST_ONE", (), ((NONE, F(1)),), reward=10, loss=10, abstain=0, budget=6, **LEVELS)


def task_d():
    return TaskSpec("D", "D_failure_aware",
                    (Source("XP", 1, F(1, 2), PRECISE, success=F(1, 3), persistent=True),
                     Source("WT", 1, F(1, 2), PRECISE, success=F(1, 4)), Source("YR", 3, F(1, 2), PRECISE),
                     Source("AR", 1, F(1, 2), PRECISE, capacity=1, op="RETRIEVE"),
                     Source("UN", 1, F(1, 2), PRECISE, success=None)),
                    (), "AT_MOST_ONE", (), ((NONE, F(1)),), reward=10, loss=10, abstain=0, budget=6, **LEVELS)


def task_e(stale=F(1, 4), loss=40):
    return TaskSpec("E", "E_irreversible",
                    (Source("ST", 1, F(1, 2), PRECISE, suspect=True), Source("FR", 4, F(1, 2), PRECISE)),
                    (Diagnostic("RC", 1, ("ST",), op="REQUEST_CALIBRATION"),), "DECLARATIONS_ACCEPTED", (-4, 4),
                    ((NONE, 1 - stale), ("ST", stale)), reward=10, loss=loss, abstain=0, budget=6, initial=("ST",),
                    **LEVELS)


class Scripted:
    """A host replaying fixed observations (no truth)."""

    def __init__(self, initial, script):
        self.initial, self.script = tuple(initial), list(script)

    def initial_values(self):
        return self.initial

    def execute(self, action):
        return self.script.pop(0)


class Declarations(unittest.TestCase):
    def test_noise_and_sources_are_validated(self):
        with self.assertRaises(SpecificationError):
            Noise(((-1, F(1, 2)), (2, F(1, 2))))  # mean 1/2
        with self.assertRaises(SpecificationError):
            Noise(((0, F(1, 2)),))  # does not sum to 1
        with self.assertRaises(SpecificationError):
            Source("PA", 1, F(1, 4), PRECISE)  # declared variance below the noise variance
        with self.assertRaises(SpecificationError):
            Source("P", 1, F(1, 2), PRECISE)  # name too short
        with self.assertRaises(SpecificationError):
            Source("PA", 0, F(1, 2), PRECISE)  # free action
        self.assertEqual(PRECISE.variance, F(1, 2))
        self.assertEqual(COARSE.variance, 2)

    def test_task_is_validated(self):
        with self.assertRaises(SpecificationError):  # prior not aligned with the possible violators
            dataclasses.replace(task_c(), prior=(("PA", F(1, 2)), (NONE, F(1, 2))))
        with self.assertRaises(SpecificationError):
            dataclasses.replace(task_c(), ladder=(2, 4))
        with self.assertRaises(SpecificationError):
            dataclasses.replace(task_c(), reward=0)
        with self.assertRaises(SpecificationError):  # diagnostics may only test suspects
            dataclasses.replace(task_a(), diagnostics=(Diagnostic("DG", 1, ("E1", "XX")),))
        t = task_c()
        self.assertEqual(t.digest(), task_c().digest())
        self.assertNotEqual(t.digest(), task_c(cR=4).digest())


class ModelAndAdmission(unittest.TestCase):
    def test_probabilities_are_normalized(self):
        t = task_c()
        m = DeclaredModel(t)
        for z in m.scenarios:
            dist = m.configurations((("PA", 1), ("QB", 1)), z)
            self.assertEqual(sum(dist.values()), 1)
        s = ReasoningState(t, (("PA", 0), ("QB", 3)))
        self.assertEqual(sum(m.posterior(s.readings, ()).values()), 1)
        for a in s.actions():
            self.assertEqual(sum(p for p, _ in m.outcomes(s, a)), 1)

    def test_replica_matches_bunnynet(self):
        """The planner's scalar replica of robust_assess agrees with BunnyNet's own on every field."""
        rng = random.Random(1)
        tasks = (task_c(), task_a(faults=(-2, 2)), task_e(), task_b(),
                 TaskSpec("F", "F", (Source("LV", 1, F(2), COARSE, capacity=1),
                                     Source("R1", 1, F(1, 2), PRECISE, suspect=True, capacity=1, op="RETRIEVE"),
                                     Source("R2", 1, F(1, 2), PRECISE, suspect=True, capacity=1, op="RETRIEVE"),
                                     Source("R3", 1, F(2), COARSE, suspect=True, capacity=1, op="RETRIEVE")),
                          (Diagnostic("CA", 1, ("R1", "R2"), op="REQUEST_CALIBRATION"),), "AT_MOST_ONE", (-4, 4),
                          ((NONE, F(1, 2)), ("R1", F(1, 6)), ("R2", F(1, 6)), ("R3", F(1, 6))), reward=10, loss=10,
                          abstain=0, budget=4, initial=("LV",), **LEVELS))
        checked = 0
        for t in tasks:
            rep, ora = Admission(t), Admission(t, engine="BUNNYNET")
            names = [s.name for s in t.sources]
            for _ in range(60):
                readings = tuple((rng.choice(names), rng.randint(-7, 7)) for _ in range(rng.randint(1, 5)))
                reports = ()
                if t.diagnostics and rng.random() < 0.4:
                    d = t.diagnostics[0]
                    reports = ((d.name, rng.choice(d.subjects + (NONE,))),)
                st = ReasoningState(t, readings, reports)
                for K in (1, 2):
                    self.assertEqual(rep.assess(st, K), ora.assess(st, K), (t.name, readings, reports, K))
                    checked += 1
        self.assertGreater(checked, 500)
        self.assertGreater(ora.bunnynet_calls, 0)

    def test_certification_is_translation_invariant(self):
        t = task_c(cR=3, budget=5)
        adm = Admission(t)
        base = ReasoningState(t, (("PA", 4), ("QB", 5), ("RF", 4)))
        v0 = adm.certify(base, 1)[0]
        for shift in (-1000003, -7, 0, 12, 987654):
            st = ReasoningState(t, tuple((s, y + shift) for s, y in base.readings))
            v, rep, problems = adm.certify(st, 1)
            self.assertEqual(problems, ())
            self.assertEqual((v.disposition, v.survivors), (v0.disposition, v0.survivors))
            self.assertEqual((v.lower - shift, v.upper - shift), (v0.lower, v0.upper))
            m = min(y for _, y in st.readings)
            canon = adm.assess(st, 1)
            self.assertEqual((canon.lower + m, canon.upper + m), (v.lower, v.upper))

    def test_forged_certificate_and_off_subject_report_are_rejected(self):
        """R11-C19: a tampered robust report fails BunnyNet's verification; a report naming a source the diagnostic
        does not cover, or a repeated diagnostic, never enters the state."""
        t = task_c(cR=3, budget=5)
        adm = Admission(t)
        st = ReasoningState(t, (("PA", 10), ("QB", 11), ("RF", 10)))
        rep, bn, family = adm._report(st, st.readings, 1)
        self.assertTrue(rep.certified)
        self.assertEqual(verify_robust(rep, bn.state, family, alpha=t.alpha, u_max=t.u_max), ())
        forged = dataclasses.replace(rep, lower=rep.lower - 5)
        self.assertNotEqual(tuple(verify_robust(forged, bn.state, family, alpha=t.alpha, u_max=t.u_max)), ())
        ta = task_a()
        s0 = ReasoningState(ta)
        with self.assertRaises(TransitionRejected):
            transition(s0, Action("DIAGNOSE", "DG"), Observation("REPORT", "XX"))
        s1 = transition(s0, Action("DIAGNOSE", "DG"), Observation("REPORT", "E1"))
        with self.assertRaises(TransitionRejected):
            transition(s1, Action("DIAGNOSE", "DG"), Observation("REPORT", "E2"))
        self.assertIn((Action("DIAGNOSE", "DG"), False, "ALREADY_REPORTED"), s1.masked())


class StateAndTransitions(unittest.TestCase):
    def test_rejected_transition_preserves_the_state(self):
        """R11-C20."""
        t = task_d()
        s = ReasoningState(t)
        key, digest = s.key(), repr(s)
        for action, obs in ((Action("ACQUIRE", "UN"), Observation("DELIVERED", 1)),  # availability undeclared
                            (Action("ACQUIRE", "XP"), Observation("REPORT", NONE)),  # wrong observation kind
                            (Action("ACQUIRE", "XP"), Observation("DELIVERED", "1")),  # not an int
                            (Action("ACQUIRE", "ZZ"), Observation("FAILED"))):  # undeclared action
            with self.assertRaises(TransitionRejected):
                transition(s, action, obs)
            self.assertEqual((s.key(), repr(s)), (key, digest))

    def test_masks(self):
        """R11-C22: known-unavailable, exhausted, undeclared and over-budget actions are masked."""
        t = task_d()
        s = ReasoningState(t)
        reasons = {a.target: r for a, ok, r in s.masked()}
        self.assertEqual(reasons["UN"], "AVAILABILITY_UNDECLARED")
        self.assertEqual(s.availability("XP"), "UNKNOWN")
        s = transition(s, Action("ACQUIRE", "XP"), Observation("FAILED"))
        self.assertEqual(s.availability("XP"), "KNOWN_UNAVAILABLE")
        self.assertNotIn(Action("ACQUIRE", "XP"), s.actions())
        s = transition(s, Action("ACQUIRE", "WT"), Observation("FAILED"))
        self.assertEqual(s.availability("WT"), "FAILED_TRANSIENT")
        self.assertIn(Action("ACQUIRE", "WT"), s.actions())  # transient: a retry is admissible
        s = transition(s, Action("RETRIEVE", "AR"), Observation("DELIVERED", 3))
        self.assertEqual(s.availability("AR"), "EXHAUSTED")
        s = transition(s, Action("ACQUIRE", "WT"), Observation("FAILED"))
        s = transition(s, Action("ACQUIRE", "WT"), Observation("FAILED"))
        reasons = {a.target: r for a, ok, r in s.masked()}
        self.assertEqual(s.spent, 5)
        self.assertEqual(reasons, {"XP": "KNOWN_UNAVAILABLE", "WT": "", "YR": "OVER_BUDGET", "AR": "EXHAUSTED",
                                   "UN": "AVAILABILITY_UNDECLARED"})

    def test_runner_refuses_a_masked_choice(self):
        t = task_d()

        class Stubborn(make_policy("no_acquisition", Context(t)).__class__):
            name = "stubborn"

            def choose(self, state):
                return Action("ACQUIRE", "XP")

        res = run_episode(t, Stubborn(Context(t)), Scripted((), [Observation("FAILED")]))
        self.assertTrue(res.reason.startswith("MASK_REFUSED:KNOWN_UNAVAILABLE"), res.reason)
        self.assertEqual(len(res.steps), 1)
        self.assertEqual(res.decision, "ABSTAIN")

    def test_state_contract(self):
        t = task_d()
        s = transition(ReasoningState(t), Action("ACQUIRE", "XP"), Observation("FAILED"))
        s = transition(s, Action("ACQUIRE", "YR"), Observation("DELIVERED", 41))
        c = s.contract()
        self.assertEqual([f.name for f in dataclasses.fields(c)],
                         ["task", "retained_evidence", "plausible_models", "authority_state", "uncertainty",
                          "outstanding_obligations", "available_actions", "remaining_budget"])
        status = {name: avail for name, _, avail in c.authority_state}
        self.assertEqual(status["XP"], "KNOWN_UNAVAILABLE")
        self.assertEqual(status["WT"], "UNKNOWN")
        self.assertEqual(c.retained_evidence, (("YR", 41),))
        self.assertEqual(c.uncertainty[0], "CERTIFIED_UNDER_BOUNDED_FAMILY")
        self.assertEqual(c.remaining_budget, 2)
        self.assertEqual(c.outstanding_obligations, ("NONE",))

    def test_key_sufficiency(self):
        """States with equal planning keys (translated values, other acquisition orders, other transient failures)
        have the same actions, the same outcome distribution over successor keys and the same terminal value."""
        t = task_c(cR=3, budget=6)
        model, adm = DeclaredModel(t), Admission(t)
        prob = OutcomeProblem(Objective(t, model, adm, 1, "BAYES"))
        a = ReasoningState(t, (("PA", 3), ("QB", 9)))
        a = transition(a, Action("ACQUIRE", "PA"), Observation("DELIVERED", 4))
        b = ReasoningState(t, (("QB", 1009), ("PA", 1003)))
        b = transition(b, Action("ACQUIRE", "PA"), Observation("DELIVERED", 1004))
        pairs = [(canonical_state(a), canonical_state(b))]
        d = task_d()
        dm, da = DeclaredModel(d), Admission(d)
        dprob = OutcomeProblem(Objective(d, dm, da, 1, "BAYES"))
        x = transition(ReasoningState(d), Action("ACQUIRE", "WT"), Observation("FAILED"))
        x = transition(x, Action("ACQUIRE", "YR"), Observation("DELIVERED", 0))
        y = transition(ReasoningState(d), Action("RETRIEVE", "AR"), Observation("FAILED"))
        y = transition(y, Action("ACQUIRE", "YR"), Observation("DELIVERED", 0))
        self.assertNotEqual(x.key(), y.key())  # AR's failure is not equivalent: AR has a capacity
        y2 = transition(ReasoningState(d), Action("ACQUIRE", "WT"), Observation("FAILED"))
        y2 = transition(y2, Action("ACQUIRE", "YR"), Observation("DELIVERED", 7))
        for (u, v), p in ((pairs[0], prob), ((canonical_state(x), canonical_state(y2)), dprob)):
            self.assertEqual(u.key(), v.key())
            self.assertEqual(u.actions(), v.actions())
            self.assertEqual(p.terminal(u), p.terminal(v))
            for act in u.actions():
                self.assertEqual([(q, c.key()) for q, c in p.outcomes(u, act)],
                                 [(q, c.key()) for q, c in OutcomeProblem(p.objective).outcomes(v, act)])


class Planning(unittest.TestCase):
    def test_search_matches_the_r9d_operator(self):
        t = task_c(cR=3, budget=4)
        model, adm = DeclaredModel(t), Admission(t)
        prob = OutcomeProblem(Objective(t, model, adm, 1, "BAYES"))
        for root in (ReasoningState(t, (("PA", 0), ("QB", 1))), ReasoningState(t, (("PA", 0), ("QB", 4)))):
            s = Search(prob)
            ref = decision.plan(prob, root, max_nodes=100000)
            self.assertEqual(s.value(root), ref.value)
            self.assertEqual(s.choice(root), ref.choice)
            val, _ = decision.evaluate_policy(prob, root, lambda p, b: s.choice(b), max_nodes=100000)
            self.assertEqual(val, ref.value)
        dprob = DesignProblem(Objective(t, model, adm, 1, "BAYES"))
        root = design_belief(ReasoningState(t, (("PA", 0), ("QB", 1))))
        self.assertEqual(Search(dprob).value(root), decision.plan(dprob, root, max_nodes=100000).value)

    def test_planned_value_is_the_exact_expected_consequence(self):
        """R11-C15: the exact planners' planned values equal the policies' exact expected utility under the declared
        model (computed independently of the planner's search); lookahead and robust values are lower bounds."""
        from ralph.integration.deliberation_bench import model_value
        for t in (task_c(cR=3, budget=4), task_a(cD=2, faults=(-2, 2, -6, 6)), task_e(), task_b(pN=F(3, 4)), task_d()):
            for name in ("design_exact", "oc_exact", "robust", "greedy", "bounded"):
                pol = make_policy(name, Context(t))
                values = (0,) * len(t.initial)
                pol.prepare(initial_state(t, values))
                v = model_value(t, pol)
                with self.subTest(task=t.name, policy=name):
                    if name in ("design_exact", "oc_exact"):
                        self.assertEqual(pol.planned, v)
                    else:
                        self.assertLessEqual(pol.planned, v)

    def test_adaptive_plans_commit_at_no_more_than_K_pairs(self):
        """With a dear discriminator the outcome-conditioned plan wins at K = 2; its committing set, fixed over every
        initial configuration before any value is read, has at most K pairs."""
        t = task_c(cR=4, budget=5)
        pol = make_policy("oc_exact", Context(t))
        pol.prepare(initial_state(t, (0, 0)))
        self.assertEqual((pol.route[0], pol.K), ("ADAPTIVE", 2))
        self.assertGreater(pol.planned, pol.notes["blind_value"])
        self.assertLessEqual(len(pol.pairs), pol.K)
        roots = [st for items in initial_support(t, pol.ctx.model).values() for _, st in items]
        self.assertEqual(committing_pairs(pol.route[2], pol.route[4], roots), pol.pairs)
        for K, value, n, valid, kind in pol.notes["ladder"]:
            self.assertEqual(valid, n <= K)

    def test_restricted_objective_commits_only_at_allowed_pairs(self):
        t = task_c(cR=3, budget=4)
        model, adm = DeclaredModel(t), Admission(t)
        st = ReasoningState(t, (("PA", 0), ("QB", 1)))
        free = Objective(t, model, adm, 1, "BAYES")
        self.assertEqual(free.terminal(st)[1], "COMMIT")
        self.assertEqual(RestrictedObjective(t, model, adm, 1, "BAYES", frozenset()).terminal(st), (0, "ABSTAIN"))
        self.assertEqual(RestrictedObjective(t, model, adm, 1, "BAYES", {commit_pair(st)}).terminal(st),
                         free.terminal(st))

    def test_online_commitment_outside_the_declared_pairs_is_refused(self):
        t = task_c(cR=4, budget=5)
        pol = make_policy("greedy", Context(t))
        pol.prepare(initial_state(t, (10, 11)))
        self.assertEqual((pol.route[0], pol.K), ("ADAPTIVE", 2))
        ok = run_episode(t, pol, Scripted((10, 11), []))
        self.assertEqual((ok.decision, ok.reason), ("COMMIT", "CERTIFIED"))
        pol.pairs = frozenset()  # as if the plan had declared no pair
        res = run_episode(t, pol, Scripted((10, 11), []))
        self.assertEqual((res.decision, res.reason), ("ABSTAIN", "ADAPTIVITY_SET_EXCEEDED"))

    def test_bounded_planner_bounds(self):
        """R11-C17: the depth-2 planner's root bounds contain the exact value of its level's objective."""
        t = task_c(cR=4, budget=6)
        pol = make_policy("bounded", Context(t))
        res = run_episode(t, pol, Scripted((0, 4), [Observation("DELIVERED", 1)] * 3))
        lo, hi = res.bounds
        obj = Objective(t, pol.ctx.model, pol.ctx.admission, res.K, "BAYES")
        exact = Search(OutcomeProblem(obj)).value(ReasoningState(t, (("PA", 0), ("QB", 4))))
        self.assertLessEqual(lo, exact)
        self.assertLessEqual(exact, hi)
        claim = dict(res.notes)["claim"]
        self.assertEqual(claim == "EXACT", lo == hi)

    def test_resource_exhaustion_is_an_abstention(self):
        """R11-C17: a node budget too small for the plan ends the episode with RESOURCE_EXHAUSTED and no commitment."""
        t = task_c(cR=3, budget=5)
        for name in ("oc_exact", "robust", "design_exact", "bounded"):
            pol = make_policy(name, Context(t), max_nodes=10)
            res = run_episode(t, pol, Scripted((0, 1), []))
            with self.subTest(policy=name):
                self.assertTrue(res.reason.startswith("RESOURCE_EXHAUSTED"), res.reason)
                self.assertEqual(res.decision, "ABSTAIN")
                self.assertEqual(res.steps, ())
                # the exhausted plan is charged once, as plan units, and is not repeated in the next episode
                self.assertGreater(res.plan_units, 10)
                again = run_episode(t, pol, Scripted((0, 1), []))
                self.assertTrue(again.reason.startswith("RESOURCE_EXHAUSTED"), again.reason)
                self.assertEqual((again.plan_nodes, again.plan_requests), (res.plan_nodes, res.plan_requests))
                self.assertEqual((again.nodes, again.requests, again.steps), (0, 0, ()))

    def test_policy_tree_walks_are_metered(self):
        """The walks that fix the committing set (committing_pairs, reach_probabilities) are charged as plan nodes,
        and the walk counter restarts with each episode."""
        t = task_c(cR=4, budget=5)
        state = initial_state(t, (0, 1))
        probe = make_policy("oc_exact", Context(t))
        probe.plan(design_belief(state))
        expansions = sum(s.nodes for s in probe.searches)
        self.assertGreater(probe.walks[0], 0)
        self.assertEqual(probe.nodes, expansions + probe.walks[0])
        pol = make_policy("oc_exact", Context(t))
        pol.prepare(state)
        self.assertEqual(pol.plan_nodes, probe.nodes)
        self.assertEqual(pol.walks[0], 0)

    def test_rectangular_chain(self):
        """V_R <= V_P <= V_B: the rectangular recursion is a lower bound on the fixed-scenario max-min value, which
        the Bayes value bounds above."""
        for t in (task_e(), task_c(cR=3, budget=4), task_a(cE=1, cD=2, faults=(-2, 6))):
            out = rectangularity_check(t, max_nodes=20000, max_front=4000)
            with self.subTest(task=t.name):
                self.assertEqual(out["status"], "EXACT")
                self.assertTrue(out["chain_holds"], out)

    def test_single_scenario_chain_is_an_equality(self):
        """With one scenario the three values coincide. In family B the first reading's outcomes all collapse to the
        same canonical child (translation invariance), so the oracle must add their probabilities, not overwrite
        them (a dev-preview regression: V_P came out below V_R)."""
        for t in (task_b(), task_b(cM=F(7, 2), pN=F(3, 4))):
            self.assertEqual(len(DeclaredModel(t).scenarios), 1)
            out = rectangularity_check(t, max_nodes=20000, max_front=4000)
            with self.subTest(task=t.name, cM=t.source("PM").cost):
                self.assertEqual(out["status"], "EXACT")
                self.assertEqual(out["v_rectangular"], out["v_pareto"])
                self.assertEqual(out["v_pareto"], out["v_bayes"])


class Controls(unittest.TestCase):
    def test_c12_diagnostic_outcome_changes_the_next_action(self):
        t = task_a(cE=2, cD=1)
        pol = make_policy("design_exact", Context(t))
        pol.prepare(ReasoningState(t))
        root = ReasoningState(t)
        self.assertEqual(pol.choose(root), Action("DIAGNOSE", "DG"))
        nxt = {r: pol.choose(transition(root, Action("DIAGNOSE", "DG"), Observation("REPORT", r))) for r in ("E1", "E2")}
        self.assertEqual(nxt, {"E1": Action("ACQUIRE", "E2"), "E2": Action("ACQUIRE", "E1")})

    def test_c13_complementarity(self):
        t = task_b(cM=F(5, 2))
        model, adm = DeclaredModel(t), Admission(t)
        prob = OutcomeProblem(Objective(t, model, adm, 1, "BAYES"))
        root = ReasoningState(t)
        one = dict(decision.one_step_values(prob, root))
        self.assertLess(one[Action("ACQUIRE", "CN")], 0)  # one coarse reading has no value on its own
        self.assertGreater(one[Action("ACQUIRE", "PM")], 0)
        ref = decision.plan(prob, root, max_nodes=100000)
        self.assertEqual(ref.choice, Action("ACQUIRE", "CN"))  # two coarse readings are the best plan
        self.assertEqual(ref.value, 8)
        self.assertEqual(Search(prob).value(root, 1), F(15, 2))  # the myopic value sees only PM

    def test_c14_design_necessary_plan_is_optimistic(self):
        from ralph.integration.deliberation_bench import model_value
        for t in (task_a(), task_c(cR=3, budget=4), task_e()):
            pol = make_policy("r10d_design_necessary", Context(t))
            pol.prepare(initial_state(t, (0,) * len(t.initial)))
            with self.subTest(task=t.name):
                self.assertGreater(pol.planned, model_value(t, pol))
        p = make_policy("r10d_design_necessary", Context(task_a()))
        p.prepare(ReasoningState(task_a()))
        self.assertEqual(p.notes["excluded"], (("DG", "NOT_REPRESENTABLE_IN_R10D_DESIGN_MODEL"),))

    def test_pinned_is_the_design_criterion(self):
        t = task_c()
        self.assertTrue(pinned(ReasoningState(t, (("PA", 0), ("QB", 9)))))  # pinned, however much they disagree
        self.assertFalse(Admission(t).assess(ReasoningState(t, (("PA", 0), ("QB", 9))), 1).certified)

    def test_c18_policies_see_states_only(self):
        """The runner is the only code that touches the host, and only through its two observation calls; the module
        imports nothing from the benches."""
        tree = ast.parse(SRC.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn("integration", node.module or "")
                self.assertNotIn("torch", node.module or "")
        uses = []
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            for node in ast.walk(fn):
                if isinstance(node, ast.Name) and node.id == "host":
                    uses.append(fn.name)
        self.assertEqual(set(uses), {"run_episode"})
        run = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_episode")
        calls = {n.func.attr for n in ast.walk(run) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "host"}
        self.assertEqual(calls, {"initial_values", "execute"})
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
                self.assertFalse({a.arg for a in fn.args.args} & {"host", "episode", "theta", "world"}, fn.name)

    def test_deterministic_replay(self):
        """R11-C23 at the unit level: the same plan and the same observations give the same episode."""
        t = task_c(cR=4, budget=6)
        outs = []
        for _ in range(2):
            res = run_episode(t, make_policy("oc_exact", Context(t)), Scripted((5, 11), [Observation("DELIVERED", 6)]))
            outs.append((res.decision, res.reason, res.lower, res.upper, res.steps, res.K, res.planned, res.plan_nodes,
                         res.plan_requests, res.nodes, res.requests, res.notes))
        self.assertEqual(outs[0], outs[1])

    def test_scenario_labels(self):
        self.assertEqual(Scenario(None).label, NONE)
        self.assertEqual(Scenario("PA", -5).label, "PA-5")


if __name__ == "__main__":
    unittest.main()
