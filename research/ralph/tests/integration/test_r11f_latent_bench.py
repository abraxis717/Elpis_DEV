"""R11F bench (``ralph.integration.latent_bench``): the latent loop in R11D's worlds, its parity with R11D's runner,
injected contract violations and the reference-trace specimen.

Controls exercised here: R11-C18 (traces keep the evaluator's truth out of every input), R11-C19 (forged claims
have no effect), R11-C20 (a foreign observation is refused and the state kept), R11-C22 (masked actions are
refused) and R11-C23 (replay reproduces every episode).
"""
import ast
import copy
import unittest
from pathlib import Path

from ralph import latent as L
from ralph.deliberation import Context
from ralph.integration import latent_bench as lb
from ralph.integration.deliberation_bench import make_task

QUAL = Path(__file__).resolve().parents[2] / "qualification" / "r11f_latent_matrix.py"
LIGHT = (("A_diagnostic", 1004), ("B_complementary", 1000), ("D_failure_aware", 1000), ("E_irreversible", 1000))


class LoopInWorlds(unittest.TestCase):
    def test_parity_with_the_r11d_runner(self):
        for fam, seed in LIGHT:
            task = make_task(fam, seed)
            ca, cb = Context(task), Context(task)  # one plan per side, reused across episodes
            for world in ("well_specified", "wrong_noise", "wrong_availability"):
                for i in range(3):
                    self.assertTrue(lb.parity(task, "oc_exact", world, f"R11F|t|{fam}|{world}|{i}", ctx_a=ca,
                                              ctx_b=cb), (fam, world, i))

    def test_replay_and_budget(self):  # C23
        for fam, seed in LIGHT:
            task = make_task(fam, seed)
            pc, pc2 = (L.PlannerController(task, "oc_exact", ctx=Context(task)) for _ in range(2))
            for i in range(3):
                for ctrl, again, enc in ((pc, pc2, "FIXED_FEATURES"),
                                         (L.FeatureController(task), L.FeatureController(task), "DESIGN_FEATURES")):
                    lat, ev = lb.latent_episode(task, ctrl, "well_specified", f"R11F|r|{fam}|{i}", encoder=enc)
                    self.assertTrue(L.replay(task, lat, again), (fam, ctrl.name, i))
                    self.assertLessEqual(lat.spent, task.budget)
                    self.assertEqual(ev["utility"], (ev["correct"] and task.reward) or
                                     (lat.disposition == "COMMITTED" and -task.loss) or task.abstain)

    def test_reference_policy_allocation(self):
        """The exact K = 1 policy commits at more than one pair where it is invalid: its commitments are refused."""
        task = make_task("D_failure_aware", 1001)
        ref = L.Reference(task)
        rc = L.ReferenceController(ref)
        self.assertGreater(len(rc.pairs), 1)
        self.assertFalse(rc.valid)
        reasons = set()
        for i in range(6):
            lat, _ = lb.latent_episode(task, rc, "well_specified", f"R11F|ref|{i}")
            self.assertNotEqual(lat.disposition, "COMMITTED")
            reasons.add(lat.reason.split(":")[0])
        self.assertIn("INVALID_ADAPTIVITY_ALLOCATION", reasons)

    def test_injected_violations_are_refused(self):  # C19, C20, C22
        for fam, seed in LIGHT:
            task = make_task(fam, seed)
            for v in lb.INJECTIONS:
                lat, ok, by_contract = lb.inject(task, v, "well_specified", f"R11F|inj|{fam}|{v}")
                self.assertTrue(ok, (fam, v, lat.disposition, lat.reason))
                if v not in ("FORGED_CERTIFICATE",):
                    self.assertNotEqual(lat.disposition, "COMMITTED")
        with self.assertRaises(ValueError):
            lb.Injected("SOMETHING_ELSE")


class Traces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = make_task("E_irreversible", 1000)
        cls.recs = lb.specimen(cls.task, ("R11F|tr|0", "R11F|tr|1", "R11F|tr|2"))

    def test_specimen_kinds_and_validation(self):
        kinds = [r["kind"] for r in self.recs]
        self.assertEqual(kinds, ["POLICY_OPTIMAL_DECLARED_MODEL", "MODEL_RELATIVE", "HEURISTIC"])
        for r in self.recs:
            self.assertEqual(L.validate_trace(r), ())
            self.assertIs(r["evaluation"]["EVALUATOR_ONLY"], True)
            self.assertIs(r["generator"]["learned"], False)
            for s in r["steps"]:
                self.assertEqual(set(s["input"]), set(L.INPUT_FIELDS))
                self.assertEqual(s["labels"]["reference"]["basis"], L.LABEL_BASIS)
        opt = self.recs[0]
        self.assertTrue(opt["generator"]["class_optimality"]["certified"])
        for s in opt["steps"]:
            chosen = L.STOP if s["decision"]["kind"] == "STOP" else s["decision"]["action"]
            self.assertIn(chosen, s["labels"]["generator"]["optimal"])
        self.assertIsNone(self.recs[2]["steps"][0]["labels"]["generator"])

    def test_validator_rejects_tampering(self):  # C18
        rec = self.recs[0]
        bad = copy.deepcopy(rec)
        bad["steps"][0]["input"]["theta"] = rec["evaluation"]["theta"]
        self.assertIn("EVALUATOR_FIELD_IN_INPUT:0", L.validate_trace(bad))
        self.assertIn("INPUT_FIELDS:0", L.validate_trace(bad))
        bad = copy.deepcopy(rec)
        bad["steps"][0]["input"]["history"] = {"nested": {"correct": True}}
        self.assertIn("EVALUATOR_FIELD_IN_INPUT:0", L.validate_trace(bad))
        bad = copy.deepcopy(rec)
        bad["evaluation"]["world"] = "wrong_noise"
        self.assertIn("POLICY_OPTIMAL_WORLD", L.validate_trace(bad))
        bad = copy.deepcopy(self.recs[2])
        bad["kind"] = "POLICY_OPTIMAL_DECLARED_MODEL"
        problems = L.validate_trace(bad)
        self.assertIn("POLICY_OPTIMAL_GENERATOR", problems)
        self.assertIn("NOT_OPTIMAL:0", problems)
        bad = copy.deepcopy(self.recs[1])
        bad["evaluation"]["world"] = "well_specified"
        self.assertIn("MODEL_RELATIVE_WORLD", L.validate_trace(bad))
        bad = copy.deepcopy(rec)
        bad["generator"]["learned"] = True
        self.assertIn("GENERATOR_LABEL", L.validate_trace(bad))
        bad = copy.deepcopy(rec)
        del bad["evaluation"]["theta"]
        self.assertIn("EVALUATION_FIELDS", L.validate_trace(bad))

    def test_uncertified_planner_is_not_policy_optimal(self):
        task = make_task("F_computational", 1001)
        pc = L.PlannerController(task, "oc_exact", ctx=Context(task))
        self.assertFalse(L.class_optimality(pc)["certified"])  # not prepared yet
        lb.latent_episode(task, pc, "well_specified", "R11F|F|0")
        opt = L.class_optimality(pc)
        self.assertFalse(opt["certified"])
        self.assertTrue(any(kind == "UNRESTRICTED_UPPER_BOUND" and b > opt["planned"] for _, b, kind in opt["bounds"]))
        self.assertEqual(L.trace_kind(pc, "well_specified", opt), "HEURISTIC")
        self.assertEqual(L.trace_kind(pc, "wrong_noise", opt), "MODEL_RELATIVE")
        self.assertEqual(L.trace_kind(L.FeatureController(task), "wrong_noise"), "HEURISTIC")


class SeedBanks(unittest.TestCase):
    def test_banks_are_disjoint_from_every_consumed_bank(self):
        tree = ast.parse(QUAL.read_text())
        consts = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in ("DEV_SEEDS", "EVAL_SEEDS", "TRACE_SEEDS"):
                    consts[name] = tuple(eval(compile(ast.Expression(node.value), "q", "eval")))
        self.assertEqual(consts["DEV_SEEDS"], tuple(range(1000, 1005)))
        self.assertEqual(consts["EVAL_SEEDS"], tuple(range(2200, 2220)))
        self.assertEqual(consts["TRACE_SEEDS"], (2250, 2251))
        consumed = set(range(9, 30)) | set(range(1100, 1620)) | set(range(1700, 1720)) | set(range(1800, 1820)) | \
            set(range(1900, 1940)) | set(range(2000, 2020)) | set(range(2100, 2120))
        for name, seeds in consts.items():
            self.assertFalse(set(seeds) & consumed, name)
        self.assertFalse(set(consts["TRACE_SEEDS"]) & set(consts["EVAL_SEEDS"]))
        self.assertFalse(set(consts["DEV_SEEDS"]) & set(consts["EVAL_SEEDS"]))


if __name__ == "__main__":
    unittest.main()
