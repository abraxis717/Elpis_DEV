"""R11A: the controls, the synthetic bank and the direct path on the retriever (torch-free).

The fake session (``archive_fixture.ArchiveSession``) returns exactly the Tower's evidence pages for
the R9F suite, so the direct and controller variants here see the retrieval results the Tower
produces. The real-Tower runs are in ``qualification/r11a_dispatch_matrix.py``; the subprocess test at
the end runs its development preview (skipped without torch).
"""
import ast
import importlib.util
import inspect
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as F

from archive_fixture import ArchiveSession, identity

from ralph import dispatch as dispatch_module
from ralph.dispatch import Mode
from ralph.integration import dispatch_bench, tower_host
from ralph.integration.active_bench import REGISTRY, make_suite
from ralph.integration.dispatch_bench import (STRATA, compare_traces, controls, evaluate_control, evaluate_spec,
                                              instance_seed, synthetic_spec, trace_record)
from ralph.integration.r10a_yield_table import TABLE
from ralph.integration.tower_active import Task
from ralph.integration.tower_host import (COUNTERPART, DIRECT_VARIANTS, VERIFICATION, dispatch_tower, run_controller,
                                          run_direct, run_dispatched, yield_model_from_table)

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
SRC = RALPH / "src" / "ralph"
PYTORCH_SRC = RALPH.parent / "pytorch" / "src"
COST = F(1, 20)
MODEL = yield_model_from_table(TABLE, COST, provenance="R10A yield table (development seeds)")
EPS = F(1, 2)


class Controls(unittest.TestCase):
    """M6 on the fixtures: the expected mode and certificate or diagnostic, values exact under the
    declared model, and no negative control DIRECT."""

    @classmethod
    def setUpClass(cls):
        cls.rows = {c.name: evaluate_control(c) for c in controls()}

    def test_every_control_is_as_expected_and_within_its_bound(self):
        self.assertEqual(len(self.rows), 16)
        for name, r in self.rows.items():
            with self.subTest(control=name):
                self.assertTrue(r["as_expected"], r)
                self.assertTrue(r["within_bound"], r)
                if r["kind"] == "negative":
                    self.assertNotEqual(r["mode"], "DIRECT")

    def test_both_kinds_of_control_are_present(self):
        kinds = {r["kind"] for r in self.rows.values()}
        self.assertEqual(kinds, {"positive", "negative"})
        self.assertGreaterEqual(sum(r["kind"] == "negative" for r in self.rows.values()), 8)

    def test_negative_controls_cost_the_always_direct_policy_value(self):
        """The cases the brief names: a dispatcher that always chose DIRECT would lose these values."""
        expect = {"N_diagnostic": ("29/40", "3/5"), "N_complementary": ("17/20", "-3/20"),
                  "N_cheapest_insufficient": ("9/10", "-1/20"),
                  "N_nuisance_cheapest_insufficient": ("3/4", "-3/20"), "N_failure_safe_first": ("17/20", "4/5"),
                  "N_stopping_value": ("0", "-101/80")}
        for name, (v_star, always) in expect.items():
            with self.subTest(control=name):
                r = self.rows[name]
                self.assertEqual((r["v_star"], r["v_always_direct"]), (v_star, always))
                self.assertEqual(r["v_dispatched"], r["v_star"])

    def test_obligations(self):
        self.assertEqual(self.rows["N_irreversible_unverifiable"]["mode"], "UNRESOLVED")
        self.assertIsNone(self.rows["N_irreversible_unverifiable"]["regret_bound"])
        v = self.rows["N_irreversible_verified"]
        self.assertEqual((v["mode"], v["verification"]), ("VERIFY", "INDEPENDENT_REFERENCE_CHECK"))


class Bank(unittest.TestCase):
    """M7 on development seed 1000: every DIRECT/VERIFY certificate within its bound, every UNRESOLVED
    certificate exact."""

    def test_instances_are_deterministic_and_named(self):
        self.assertEqual(instance_seed(1000, "reveal", 3), instance_seed(1000, "reveal", 3))
        self.assertNotEqual(instance_seed(1000, "reveal", 3), instance_seed(1001, "reveal", 3))
        self.assertEqual(synthetic_spec(1000, "nuisance", 2), synthetic_spec(1000, "nuisance", 2))
        with self.assertRaises(ValueError):
            synthetic_spec(1000, "other", 0)

    def test_certificates_are_sound_on_the_development_bank(self):
        certs = {}
        for stratum in STRATA:
            for i in range(6):
                r = evaluate_spec(synthetic_spec(1000, stratum, i))
                certs[r["certificate"]] = certs.get(r["certificate"], 0) + 1
                with self.subTest(instance=r["name"]):
                    self.assertIsNotNone(r["v_star"])
                    reg = F(r["regret_dispatched"])
                    if r["mode"] in ("DIRECT", "VERIFY"):
                        self.assertTrue(0 <= reg <= F(r["regret_bound"]))
                    elif r["mode"] == "UNRESOLVED":
                        self.assertEqual(F(r["v_star"]), 0)
                    else:
                        self.assertEqual(reg, 0)
                    self.assertGreaterEqual(F(r["regret_always_direct"]), 0)
        self.assertIn("PLANNER_REFERENCE", certs)
        self.assertTrue(set(certs) - {"PLANNER_REFERENCE"})


def twin(policy_runs):
    """Run ``policy_runs`` (name -> callable(session, task)) on one suite; return per-task traces."""
    suite = make_suite(1001, 40, u_max=3)
    session = ArchiveSession(suite.pages)
    out = {name: [] for name in policy_runs}
    for t in suite.truths:
        for name, fn in policy_runs.items():
            before = session.state()
            run = fn(session, t.task)
            assert session.state() == before, f"{name} changed the session"
            out[name].append(trace_record(run.outcome, dict(run.meta, planning_nodes=run.planning_nodes,
                                                            bank_views_new=run.bank_views_after -
                                                            run.bank_views_before), COST))
    return out


class DirectOnTheRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        caches = {c: {} for c in COUNTERPART.values()}
        runs = {}
        for d, c in COUNTERPART.items():
            runs[d] = lambda s, t, d=d: run_direct(d, s, identity, t, REGISTRY, cost=COST)
            runs[c] = lambda s, t, c=c: run_controller(c, s, identity, t, REGISTRY, model=MODEL, cache=caches[c])
        cls.traces = twin(runs)

    def test_the_theorem_holds_on_every_task(self):
        """M2-M5 on the fake session: prefix, same-evidence commitment, realized regret, one answer."""
        for d, c in COUNTERPART.items():
            for i, (a, b) in enumerate(zip(self.traces[d], self.traces[c])):
                cmp = compare_traces(a, b, COST)
                with self.subTest(pair=d, task=i):
                    for key in ("prefix", "commit_on_same_evidence", "verified_both", "regret_within"):
                        self.assertTrue(cmp[key], key)

    def test_the_direct_path_never_plans(self):
        for d in DIRECT_VARIANTS:
            for r in self.traces[d]:
                self.assertEqual((r["planning_nodes"], r["bank_views_new"]), (0, 0))
        self.assertGreater(sum(r["planning_nodes"] for r in self.traces["controller"]), 0)

    def test_identical_traces_at_the_base_cost(self):
        """Not a requirement: an observed fact the R11A report depends on, guarded against silent change."""
        for d, c in COUNTERPART.items():
            same = [compare_traces(a, b, COST) for a, b in zip(self.traces[d], self.traces[c])]
            with self.subTest(pair=d):
                for key in ("same_offers", "same_evidence", "same_state", "same_answer", "same_reason"):
                    self.assertEqual(sum(x[key] for x in same), 40, key)


class Routing(unittest.TestCase):
    TASK = Task("ENTAA", 3)

    def test_declared_dispatch_by_cost_and_variant(self):
        for variant in DIRECT_VARIANTS:
            low = dispatch_tower(self.TASK, variant, cost=COST, tolerance=EPS)
            expected = Mode.DIRECT if not VERIFICATION[variant] else Mode.VERIFY
            self.assertEqual((low.mode, low.certificate, low.regret_bound), (expected, "STOPPING_RULE", F(1, 5)))
            self.assertEqual(low.verification, VERIFICATION[variant])
            for high in (F(3, 5), F(4, 5)):
                self.assertIs(dispatch_tower(self.TASK, variant, cost=high, tolerance=EPS).mode, Mode.DELIBERATE)
        self.assertIs(dispatch_tower(Task("ENTAA", 3, select_budget=10), "direct", cost=COST, tolerance=EPS).mode,
                      Mode.DIRECT)
        self.assertIs(dispatch_tower(Task("ENTAA", 3, select_budget=11), "direct", cost=COST, tolerance=EPS).mode,
                      Mode.DELIBERATE)
        irr = dispatch_tower(self.TASK, "direct", cost=COST, tolerance=EPS, irreversible=True)
        self.assertEqual((irr.mode, irr.certificate), (Mode.UNRESOLVED, "IRREVERSIBLE_WITHOUT_VERIFICATION"))
        self.assertIs(dispatch_tower(self.TASK, "direct_check", cost=COST, tolerance=EPS, irreversible=True).mode,
                      Mode.VERIFY)
        supported = dispatch_tower(self.TASK, "direct_check", cost=COST, tolerance=EPS, authority_supported=True)
        self.assertIs(supported.mode, Mode.DIRECT)
        with self.assertRaises(Exception):
            dispatch_tower(self.TASK, "controller", cost=COST, tolerance=EPS)

    def test_run_dispatched_takes_the_decided_route(self):
        suite = make_suite(1002, 6, u_max=3)
        session = ArchiveSession(suite.pages)
        task = suite.truths[0].task
        run, d = run_dispatched("direct", session, identity, task, REGISTRY, cost=COST, tolerance=EPS)
        self.assertEqual((d.mode, run.planning_nodes, run.outcome.policy), (Mode.DIRECT, 0, "direct"))
        run, d = run_dispatched("direct_check", session, identity, task, REGISTRY, cost=COST, tolerance=EPS)
        self.assertEqual((d.mode, run.outcome.policy), (Mode.VERIFY, "direct_check"))
        high = yield_model_from_table(TABLE, F(3, 5), provenance="R10A yield table at cost 3/5")
        run, d = run_dispatched("direct", session, identity, task, REGISTRY, cost=F(3, 5), tolerance=EPS, model=high,
                                cache={})
        self.assertIs(d.mode, Mode.DELIBERATE)
        self.assertEqual(run.outcome.policy, "controller")
        self.assertGreater(run.planning_nodes, 0)
        with self.assertRaises(Exception):
            run_dispatched("direct", session, identity, task, REGISTRY, cost=F(3, 5), tolerance=EPS)
        selects = len(session.queries)
        run, d = run_dispatched("direct", session, identity, task, REGISTRY, cost=COST, tolerance=EPS,
                                irreversible=True)
        self.assertIs(d.mode, Mode.UNRESOLVED)
        self.assertEqual((run.outcome.decision, run.outcome.selects), ("ABSTAIN", 0))
        self.assertEqual(run.outcome.reason, "UNRESOLVED: IRREVERSIBLE_WITHOUT_VERIFICATION")
        self.assertEqual(len(session.queries), selects)


def imports(path: pathlib.Path) -> set:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(("." * node.level) + node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


class Boundaries(unittest.TestCase):
    def test_the_dispatcher_knows_no_host_and_no_truth(self):
        mods = imports(SRC / "dispatch.py")
        self.assertFalse({m for m in mods if "integration" in m or "tower" in m or "hosted" in m})
        text = (SRC / "dispatch.py").read_text()
        for word in ("Truth", "active_bench", "session", "Session"):
            self.assertNotIn(word, text)

    def test_the_bench_never_touches_a_session_and_takes_no_truth(self):
        text = (SRC / "integration" / "dispatch_bench.py").read_text()
        self.assertNotIn("active_bench", text)
        tree = ast.parse(text)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertNotIn("session", names)
        for fn in (run_direct, run_dispatched, dispatch_tower, dispatch_module.dispatch, evaluate_spec):
            self.assertNotIn("truth", inspect.signature(fn).parameters)

    def test_the_direct_path_imports_no_planner(self):
        src = (SRC / "hosted.py").read_text()
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_direct_episode")
        called = {n.func.id if isinstance(n.func, ast.Name) else n.func.attr for n in ast.walk(fn)
                  if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))}
        self.assertFalse(called & {"plan", "view", "DesignBank", "RetrievalProblem", "choose", "evaluate_policy"})


@unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
class TowerPreview(unittest.TestCase):
    def test_development_preview_on_a_real_session(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(RALPH / "src"), str(PYTORCH_SRC)]),
                   PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as work:
            out = os.path.join(work, "r11a.json")
            proc = subprocess.run([sys.executable, "-B", "qualification/r11a_dispatch_matrix.py", "--dev", "--work",
                                   work, "--tower-tasks", "10", "--bank-per-stratum", "3", "--jobs", "2", "--out", out,
                                   "--markdown", os.path.join(work, "r11a.md")],
                                  cwd=RALPH, env=env, capture_output=True, text=True, timeout=1200)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            with open(out) as fh:
                report = json.load(fh)
        self.assertEqual(report["mode"], "development_preview")
        self.assertEqual(report["seeds"], [1000, 1001])
        hyp = report["hypotheses"]
        for h in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"):
            self.assertTrue(hyp[h]["pass"], (h, hyp[h]))
        c = report["tower"]["checks"]
        self.assertEqual((c["cells"], c["grammar_ok"], c["only_counters_differ"], c["revision_checks_explained"],
                          c["continuation_equal"]), (2, 2, 2, 2, 2))
        self.assertGreater(c["selects"], 0)
        self.assertEqual(hyp["E1"]["scope"], "development_preview")


if __name__ == "__main__":
    unittest.main()
