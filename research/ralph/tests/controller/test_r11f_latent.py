"""R11F: latent controller foundations (``ralph.latent``): encoders, state sufficiency, constructed decision pairs and
the trainless prototype loop with its contracts.

Controls exercised here: R11-C18 (no controller input carries evaluator truth; the module imports no generator),
R11-C19 (a controller's own certificate claims are recorded and ignored), R11-C20 (a rejected transition keeps the
state), R11-C21 (compact-state collisions are detected), R11-C22 (masked and undeclared actions are refused) and
R11-C23 (deterministic replay).
"""
import ast
import unittest
from fractions import Fraction as F
from pathlib import Path

from ralph import latent as L
from ralph.bunnynet.exact import SpecificationError
from ralph.decision import PlanningExhausted
from ralph.deliberation import Admission, Observation, ReasoningState, commit_pair, initial_state, transition
from ralph.integration.deliberation_bench import make_task

SRC = Path(__file__).resolve().parents[2] / "src" / "ralph" / "latent.py"


def A():
    return make_task("A_diagnostic", 1004)  # 57 reachable states


def E():
    return make_task("E_irreversible", 1000)  # 201 reachable states


def act(state, label, kind, value=None):
    a = next(a for a, _, _ in state.masked() if a.label == label)
    return transition(state, a, Observation(kind, value))


class Scripted(L.Controller):
    """A test controller: returns its scripted decisions in order (STOP when they run out) and records its inputs."""

    name = "scripted"
    kind = "TEST_SCRIPTED"

    def __init__(self, decisions, *, pairs=None, adaptive=False):
        self.decisions = list(decisions)
        self._pairs = pairs
        self.adaptive = adaptive
        self.seen = []

    @property
    def pairs(self):
        return self._pairs

    def decide(self, inp, exact=None):
        self.seen.append((inp, exact))
        return self.decisions.pop(0) if self.decisions else L.Decision("STOP")


class ScriptHost:
    """Scripted observations: a list (in order) or a function of the action."""

    def __init__(self, initial, outcomes=()):
        self.initial, self.calls = tuple(initial), []
        self.outcomes = outcomes if callable(outcomes) else list(outcomes)

    def initial_values(self):
        return self.initial

    def execute(self, action):
        self.calls.append(action.label)
        return self.outcomes(action) if callable(self.outcomes) else self.outcomes.pop(0)


class Representation(unittest.TestCase):
    def test_hand_designed_and_not_learned(self):
        self.assertEqual(L.REPRESENTATION, "HAND_DESIGNED")
        self.assertIs(L.LEARNED, False)
        self.assertIn("not a learned latent reasoning model", L.LABEL)
        self.assertEqual(L.ENCODERS[-1], "EXACT")
        self.assertNotIn("EXACT", L.COMPACT)
        self.assertEqual(L.VALUE_BLIND_ENCODERS, ("DESIGN_FEATURES",))

    def test_layouts_and_value_blindness(self):
        task = A()
        s0 = initial_state(task, ())
        a = act(act(s0, "ACQUIRE(E1)", "DELIVERED", 0), "ACQUIRE(E2)", "DELIVERED", 3)
        b = act(act(s0, "ACQUIRE(E1)", "DELIVERED", 0), "ACQUIRE(E2)", "DELIVERED", 9)
        adm = Admission(task)
        self.assertEqual(len(L.design_features(a)), len(L.DESIGN_LAYOUT))
        self.assertEqual(len(L.DESIGN_LAYOUT), 13)
        self.assertEqual(len(L.fixed_features(a, adm.assess(a, 1))), len(L.FIXED_LAYOUT))
        self.assertEqual(len(L.FIXED_LAYOUT), 17)
        self.assertEqual(L.encode("DESIGN_FEATURES", a, adm), L.encode("DESIGN_FEATURES", b, adm))
        self.assertNotEqual(L.encode("ESTIMATE", a, adm), L.encode("ESTIMATE", b, adm))
        self.assertNotEqual(L.encode("EXACT", a, adm), L.encode("EXACT", b, adm))
        with self.assertRaises(SpecificationError):
            L.encode("LEARNED_VECTOR", a, adm)

    def test_mask_lists_every_declared_action(self):
        task = A()
        mask = L.mask_of(initial_state(task, ()))
        self.assertEqual([m[0] for m in mask], ["ACQUIRE(E1)", "ACQUIRE(E2)", "DIAGNOSE(DG)"])
        self.assertTrue(all(ok for _, ok, _ in mask))


class Sufficiency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = L.sufficiency(A())
        cls.e = L.sufficiency(E())

    def loss(self, r, enc):
        return r["encoders"][enc].summary(r["v_star"])["information_loss"]

    def test_exact_key_is_the_reference(self):
        for r in (self.a, self.e):
            ex = r["encoders"]["EXACT"]
            self.assertEqual((ex.decision_collisions, ex.value_aliased, ex.predictive_violations), (0, 0, 0))
            self.assertEqual(ex.v_obs, r["v_star"])
            for enc in L.ENCODERS:
                self.assertLessEqual(r["encoders"][enc].v_obs, r["v_star"])
            for aspect, x in r["aspects"].items():
                self.assertEqual(x["encoders"]["EXACT"], {"collides": 0, "mask_only": 0}, aspect)

    def test_compact_encodings_lose_information(self):  # C21
        self.assertEqual(self.a["v_star"], 5)
        self.assertEqual(self.loss(self.a, "ESTIMATE"), 3)
        self.assertEqual(self.loss(self.a, "ESTIMATE_INTERVAL"), F(3, 2))
        for enc in ("SUFFICIENT_STATISTICS", "CONTRACT_SUMMARY", "DESIGN_FEATURES", "FIXED_FEATURES"):
            self.assertEqual(self.loss(self.a, enc), 0, enc)
        # R11D's contract summary does not carry the calibration report under accepted declarations
        self.assertEqual(self.loss(self.e, "CONTRACT_SUMMARY"), 3)
        self.assertGreater(self.a["encoders"]["ESTIMATE"].decision_collisions, 0)

    def test_aspect_pairs(self):
        a, e = self.a["aspects"], self.e["aspects"]
        self.assertEqual(set(a), set(L.ASPECTS))
        for r in (a, e):
            for aspect, x in r.items():
                for enc, c in x["encoders"].items():
                    self.assertLessEqual(c["collides"] + c["mask_only"], x["pairs"], (aspect, enc))
                if x["pairs"]:
                    self.assertIsNotNone(x["example"])
        # diagnostic outcomes: the point estimate cannot tell them apart; the statistics can
        self.assertEqual(a["MODEL_ALTERNATIVES"]["pairs"], 3)
        self.assertEqual(a["MODEL_ALTERNATIVES"]["encoders"]["ESTIMATE"]["collides"], 3)
        self.assertEqual(a["MODEL_ALTERNATIVES"]["encoders"]["SUFFICIENT_STATISTICS"]["collides"], 0)
        # a value-blind encoding collides on every pair that differs in the values only
        x = e["REMAINING_UNCERTAINTY"]
        self.assertGreater(x["pairs"], 0)
        self.assertEqual(x["encoders"]["DESIGN_FEATURES"]["collides"], x["pairs"])
        # the contract summary includes the task digest; the statistics do not
        t = e["TASK_TARGET"]
        self.assertGreater(t["pairs"], 0)
        self.assertEqual(t["encoders"]["CONTRACT_SUMMARY"]["collides"], 0)
        self.assertEqual(t["encoders"]["SUFFICIENT_STATISTICS"]["collides"], t["pairs"])
        self.assertEqual(e["MODEL_ALTERNATIVES"]["encoders"]["CONTRACT_SUMMARY"]["collides"], 1)

    def test_budgets_are_reported_not_faked(self):
        r = L.sufficiency(A(), encoders=("ESTIMATE",), belief_nodes=1, aspects=False)
        self.assertIsNone(r["encoders"]["ESTIMATE"].v_obs)
        self.assertIsNone(r["encoders"]["ESTIMATE"].summary(r["v_star"])["information_loss"])
        with self.assertRaises(PlanningExhausted):
            L.sufficiency(A(), encoders=("EXACT",), max_nodes=5, aspects=False)


class ConstructedPairs(unittest.TestCase):
    """Hand-constructed histories (brief 8.3): each pair requires different next decisions under the exact
    reference; the verdicts show which encodings tell the histories apart."""

    @classmethod
    def setUpClass(cls):
        cls.refs = {}

    def report(self, a, b):
        return L.pair_report(a, b, refs=self.refs)

    def test_model_alternatives(self):
        s0 = initial_state(A(), ())
        r = self.report(act(s0, "DIAGNOSE(DG)", "REPORT", "E1"), act(s0, "DIAGNOSE(DG)", "REPORT", "E2"))
        self.assertTrue(r["disjoint"])
        self.assertEqual((r["optimal_a"], r["optimal_b"]), (["ACQUIRE(E2)"], ["ACQUIRE(E1)"]))
        for enc in ("ESTIMATE", "ESTIMATE_INTERVAL", "ESTIMATE_INTERVAL_BUDGET"):
            self.assertEqual(r["encoders"][enc], "COLLIDES", enc)
        for enc in ("SUFFICIENT_STATISTICS", "CONTRACT_SUMMARY", "DESIGN_FEATURES", "FIXED_FEATURES", "EXACT"):
            self.assertEqual(r["encoders"][enc], "SEPARATED", enc)

    def test_identifiability(self):
        s1 = act(initial_state(A(), ()), "ACQUIRE(E1)", "DELIVERED", 0)
        a, b = act(s1, "DIAGNOSE(DG)", "REPORT", "E1"), act(s1, "DIAGNOSE(DG)", "REPORT", "E2")
        adm = Admission(A())
        self.assertEqual(adm.assess(a, 1).disposition, "UNIDENTIFIABLE")
        self.assertNotEqual(adm.assess(b, 1).disposition, "UNIDENTIFIABLE")
        r = self.report(a, b)
        self.assertEqual((r["optimal_a"], r["optimal_b"]), (["ACQUIRE(E2)"], ["STOP"]))
        self.assertEqual(r["encoders"]["ESTIMATE"], "COLLIDES")
        self.assertEqual(r["encoders"]["ESTIMATE_INTERVAL"], "SEPARATED")

    def test_outstanding_verification_obligation(self):
        s0 = initial_state(E(), (0,))
        r = self.report(s0, act(s0, "REQUEST_CALIBRATION(RC)", "REPORT", "NONE"))
        self.assertEqual((r["optimal_a"], r["optimal_b"]), (["REQUEST_CALIBRATION(RC)"], ["STOP"]))
        self.assertEqual(r["encoders"]["ESTIMATE"], "MASK_SEPARATES")
        self.assertEqual(r["encoders"]["FIXED_FEATURES"], "SEPARATED")

    def test_calibration_report_under_accepted_declarations(self):
        s = act(initial_state(E(), (0,)), "ACQUIRE(ST)", "DELIVERED", 0)
        clean = act(act(s, "REQUEST_CALIBRATION(RC)", "REPORT", "NONE"), "ACQUIRE(ST)", "DELIVERED", 0)
        faulty = act(act(s, "REQUEST_CALIBRATION(RC)", "REPORT", "ST"), "ACQUIRE(ST)", "DELIVERED", 0)
        r = self.report(clean, faulty)
        self.assertEqual((r["optimal_a"], r["optimal_b"]), (["ACQUIRE(ST)"], ["STOP"]))
        self.assertEqual(r["encoders"]["CONTRACT_SUMMARY"], "COLLIDES")
        self.assertEqual(r["encoders"]["SUFFICIENT_STATISTICS"], "SEPARATED")

    def test_task_target(self):
        import dataclasses
        e1 = E()
        e2 = dataclasses.replace(e1, name=e1.name + ":loss*2", loss=e1.loss * 2)

        def history(task):
            s = act(initial_state(task, (0,)), "ACQUIRE(ST)", "DELIVERED", 0)
            s = act(act(s, "REQUEST_CALIBRATION(RC)", "REPORT", "NONE"), "ACQUIRE(ST)", "DELIVERED", 0)
            return act(s, "ACQUIRE(ST)", "DELIVERED", 0)

        r = self.report(history(e1), history(e2))
        self.assertEqual((r["optimal_a"], r["optimal_b"]), (["STOP"], ["ACQUIRE(ST)"]))
        self.assertEqual(r["encoders"]["ESTIMATE"], "COLLIDES")
        self.assertEqual(r["encoders"]["SUFFICIENT_STATISTICS"], "COLLIDES")
        self.assertEqual(r["encoders"]["CONTRACT_SUMMARY"], "SEPARATED")
        self.assertEqual(r["encoders"]["EXACT"], "SEPARATED")

    def test_refuted_history_is_refused(self):
        refuted = act(initial_state(A(), ()), "DIAGNOSE(DG)", "REPORT", "NONE")  # EXACTLY_ONE: NONE is impossible
        with self.assertRaises(SpecificationError):
            self.report(refuted, initial_state(A(), ()))


class LoopContracts(unittest.TestCase):
    def test_masked_and_undeclared_actions_are_refused(self):  # C22
        task = E()
        rc = L.Decision("ACT", "REQUEST_CALIBRATION(RC)")
        host = ScriptHost((0,), [Observation("REPORT", "NONE")])
        ep = L.run_latent_episode(task, Scripted([rc, rc]), host)
        self.assertEqual((ep.disposition, ep.reason), ("MASK_REFUSED", "ALREADY_REPORTED"))
        self.assertEqual(host.calls, ["REQUEST_CALIBRATION(RC)"])  # the refused action never reached the host
        ep = L.run_latent_episode(task, Scripted([L.Decision("ACT", "ACQUIRE(ZZ)")]), ScriptHost((0,)))
        self.assertEqual((ep.disposition, ep.reason), ("MASK_REFUSED", "UNDECLARED"))
        self.assertIsNone(ep.lower)

    def test_rejected_transition_keeps_the_state(self):  # C20, C23
        task = E()
        host = ScriptHost((0,), [Observation("REPORT", "ST")])  # a report for an acquisition
        ctrl = Scripted([L.Decision("ACT", "ACQUIRE(ST)")])
        ep = L.run_latent_episode(task, ctrl, host)
        self.assertEqual((ep.disposition, ep.reason), ("ABSTAINED", "TRANSITION_REJECTED"))
        self.assertEqual(len(ep.states), 1)
        self.assertEqual(ep.final.key(), initial_state(task, (0,)).key())
        self.assertEqual(ep.steps[0].state_key_digest, L.digest_of(ep.final.key()))
        self.assertTrue(L.replay(task, ep, Scripted([L.Decision("ACT", "ACQUIRE(ST)")])))

    def test_claimed_certificates_are_ignored(self):  # C19
        forged = (("certificate", "CERTIFIED_UNDER_BOUNDED_FAMILY"), ("verified", True))
        ep = L.run_latent_episode(A(), Scripted([L.Decision("STOP", claims=forged)]), ScriptHost(()))
        self.assertEqual(ep.disposition, "ABSTAINED")
        self.assertTrue(ep.reason.startswith("NOT_CERTIFIED"))
        self.assertEqual(ep.steps[0].decision, ("STOP", None, forged))

    def test_adaptivity_rule(self):
        task = E()
        s0 = initial_state(task, (0,))
        self.assertTrue(Admission(task).assess(s0, 1).certified)
        stop = [L.Decision("STOP")]
        ep = L.run_latent_episode(task, Scripted(stop), ScriptHost((0,)), encoder="FIXED_FEATURES")
        self.assertEqual((ep.disposition, ep.reason, ep.value_blind), ("ABSTAINED", "ADAPTIVITY_UNDECLARED", False))
        ep = L.run_latent_episode(task, Scripted(stop), ScriptHost((0,)), encoder="DESIGN_FEATURES")
        self.assertEqual((ep.disposition, ep.reason, ep.value_blind), ("COMMITTED", "CERTIFIED", True))
        pair = commit_pair(s0)
        ep = L.run_latent_episode(task, Scripted(stop, pairs=frozenset({pair}), adaptive=True), ScriptHost((0,)),
                                  encoder="FIXED_FEATURES")
        self.assertEqual(ep.disposition, "COMMITTED")
        other = ((("ST", 2),), pair[1])
        ep = L.run_latent_episode(task, Scripted(stop, pairs=frozenset({other}), adaptive=True), ScriptHost((0,)),
                                  encoder="FIXED_FEATURES")
        self.assertEqual(ep.reason, "ADAPTIVITY_SET_EXCEEDED")
        ep = L.run_latent_episode(task, Scripted(stop, pairs=frozenset({pair, other}), adaptive=True),
                                  ScriptHost((0,)), encoder="FIXED_FEATURES")
        self.assertEqual(ep.reason, "INVALID_ADAPTIVITY_ALLOCATION")

    def test_resource_limits_and_malformed_decisions(self):
        task = E()
        go = [L.Decision("ACT", "ACQUIRE(ST)")] * 3
        ep = L.run_latent_episode(task, Scripted(go), ScriptHost((0,)), max_steps=0)
        self.assertEqual((ep.disposition, ep.reason), ("RESOURCE_EXHAUSTED", "STEP_OR_COMPUTE_LIMIT"))
        host = ScriptHost((0,), [Observation("DELIVERED", 1)] * 3)
        ep = L.run_latent_episode(task, Scripted(go), host, compute_limit=2)
        self.assertEqual((ep.disposition, len(ep.steps), ep.compute_units), ("RESOURCE_EXHAUSTED", 2, 2))

        class Bad(Scripted):
            def decide(self, inp, exact=None):
                return "STOP"

        ep = L.run_latent_episode(task, Bad([]), ScriptHost((0,)))
        self.assertEqual((ep.disposition, ep.reason), ("ABSTAINED", "NOT_A_DECISION"))
        ep = L.run_latent_episode(task, Scripted([L.Decision("ABSTAIN")]), ScriptHost((0,)))
        self.assertEqual((ep.disposition, ep.reason), ("ABSTAINED", "CONTROLLER_ABSTAINED"))
        for bad in (dict(kind="ACT"), dict(kind="STOP", action="ACQUIRE(ST)"), dict(kind="COMMIT")):
            with self.assertRaises(SpecificationError):
                L.Decision(**bad)

    def test_inputs_are_truth_free(self):  # C18
        task = A()
        ctrl = Scripted([L.Decision("ACT", "ACQUIRE(E1)")])
        L.run_latent_episode(task, ctrl, ScriptHost((), [Observation("DELIVERED", 4)]))
        for inp, exact in ctrl.seen:
            self.assertIsInstance(inp, L.LatentInput)
            self.assertIsNone(exact)
            self.assertEqual(set(vars(inp)), {"encoder", "vector", "mask", "remaining_compute"})
        planner = L.PlannerController(task, "design_exact")
        with self.assertRaises(SpecificationError):
            planner.decide(ctrl.seen[0][0])

    def test_feature_rule_runs_within_budget_and_replays(self):  # C23
        task = A()
        values = iter((3, 5, 4, 6, 2, 7, 5, 4))

        def world(action):
            return Observation("REPORT", "E2") if action.op == "DIAGNOSE" else Observation("DELIVERED", next(values))

        ep = L.run_latent_episode(task, L.FeatureController(task), ScriptHost((), world), encoder="DESIGN_FEATURES")
        self.assertLessEqual(ep.spent, task.budget)
        # one suspect's evidence splits the family in two: the rule runs the diagnostic next
        self.assertEqual([s.decision[1] for s in ep.steps[:2]], ["ACQUIRE(E1)", "DIAGNOSE(DG)"])
        self.assertIn(ep.disposition, ("COMMITTED", "ABSTAINED"))
        self.assertTrue(L.replay(task, ep, L.FeatureController(task)))
        with self.assertRaises(SpecificationError):
            L.run_latent_episode(task, L.FeatureController(task), ScriptHost((), world), encoder="ESTIMATE")


class Boundary(unittest.TestCase):
    def test_no_generator_or_neural_import(self):  # C18, C24
        tree = ast.parse(SRC.read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mods.add(("." * node.level) + (node.module or ""))
        self.assertFalse({m for m in mods if "integration" in m or "torch" in m or "numpy" in m or "elpis" in m
                          or "ersa" in m}, mods)
        self.assertLessEqual(mods, {"__future__", "hashlib", "heapq", "dataclasses", "fractions", "functools",
                                    ".bunnynet.exact", ".decision", ".deliberation"})

    def test_state_is_truth_free(self):
        self.assertEqual({f for f in ReasoningState.__dataclass_fields__},
                         {"task", "readings", "reports", "attempts", "spent"})


if __name__ == "__main__":
    unittest.main()
