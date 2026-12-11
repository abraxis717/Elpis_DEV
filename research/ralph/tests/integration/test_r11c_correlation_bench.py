"""R11C bench: the correlated-evidence cells, the truth-free policy views, the multidimensional fixtures and a
development preview of ``qualification/r11c_correlation_matrix.py`` (torch-free).

Every generated task here uses the development seeds (1000-1004). The evaluation seeds 1900-1919 are used
only by the qualification script. Controls: R11-C08 (the stressor's understatement is material), C10/C11
(multidimensional exactness, unidentifiable directions stay unresolved), C18 (evaluated approaches cannot
access generator truth) and C23 (deterministic replay).
"""
import ast
import inspect
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction as F

from ralph.correlation import understatement
from ralph.integration import correlation_bench as bench
from ralph.integration.correlation_bench import (APPROACHES, BY_NAME, CELLS, GRID, MD_COVERAGE_DECLARATIONS, MD_DIMS,
                                                 CorrView, MDCoverageView, declared_mean_variance, make_task,
                                                 md_checks, md_coverage_answer, md_coverage_run, md_coverage_task,
                                                 md_fixture, run_approach, run_task, true_mean_variance)

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
DEV = (1000, 1001, 1002, 1003, 1004)
SWEEPS = {"observation_count", "correlation_strength", "declared_vs_actual", "tolerance", "between_groups",
          "shared_bias", "beyond_bound", "support", "stressor"}
MD_KEYS = ("batch", "lowrank", "identifiable", "witnesses", "revocation_refused", "revocation_exact",
           "cross_partition_refused", "revision_exact", "revision_matches_xl", "revision_witnesses",
           "competing_models_commute", "extra_direction_refused", "new_direction_nonidentifiable",
           "old_targets_unchanged", "wide_revision_after_extension", "new_direction_identifiable_after_evidence")


class Cells(unittest.TestCase):
    def test_cells_cover_the_preregistered_sweeps(self):
        self.assertEqual(len(CELLS), 29)
        self.assertEqual({c.sweep for c in CELLS}, SWEEPS)
        st = BY_NAME["stressor"]
        self.assertEqual((st.declaration.n, st.declaration.rho_within, st.declaration.u), (16, F(1, 2), 3))
        self.assertEqual(understatement(16, F(1, 2)), F(17, 2))  # the 8.5 of CE1
        self.assertEqual(true_mean_variance(st) / declared_mean_variance(st, "naive"), F(17, 2))
        self.assertEqual(true_mean_variance(st), declared_mean_variance(st, "declared"))
        with self.assertRaises(KeyError):
            make_task(1000, "nowhere", 0)

    def test_c23_tasks_replay(self):
        for c in CELLS:
            self.assertEqual(make_task(1000, c.name, 3), make_task(1000, c.name, 3))
            self.assertNotEqual(make_task(1000, c.name, 3), make_task(1001, c.name, 3))
        t = make_task(1002, "groups4_between1_8", 1)
        self.assertEqual(run_task(t), run_task(t))

    def test_tasks_match_their_cell(self):
        for c in CELLS:
            t = make_task(1003, c.name, 0)
            dec = c.declaration
            self.assertEqual(len(t.readings), dec.groups)
            self.assertTrue(all(len(g) == dec.per_group for g in t.readings))
            self.assertEqual(len(t.anchors), dec.anchors)
            self.assertTrue(all((z * GRID).denominator == 1 for g in t.readings for z in g))
            self.assertEqual(abs(t.beta), c.truth.bias)


class Policies(unittest.TestCase):
    def test_c18_views_carry_no_truth(self):
        self.assertEqual(list(CorrView.__dataclass_fields__), ["readings", "declaration", "_anchors"])
        self.assertNotIn("theta", MDCoverageView.__dataclass_fields__)
        task = make_task(1000, "stressor", 2)
        for a in APPROACHES:
            with self.assertRaises(TypeError):
                run_approach(a, task)
        with self.assertRaises(TypeError):
            md_coverage_answer(md_coverage_task(1000, 2, 0), "joint")
        with self.assertRaises(ValueError):
            md_coverage_answer(md_coverage_task(1000, 2, 0).view(), "oracle")
        view = task.view()
        with self.assertRaises(ValueError):
            view.acquire(view.declaration.anchors + 1)
        # the same view under a different truth gives the same decisions
        twin = replace(task, theta=task.theta + 40, beta=F(7))
        for a in APPROACHES:
            self.assertEqual(run_approach(a, task.view()), run_approach(a, twin.view()), a)

    def test_c18_the_bench_reads_truth_only_to_generate_and_score(self):
        tree = ast.parse(inspect.getsource(bench))
        readers = set()
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute) and node.attr in ("truth", "theta", "beta", "bias"):
                    readers.add(fn.name)
        self.assertEqual(readers, {"make_task", "true_mean_variance", "score", "md_coverage_run"})

    def test_scores(self):
        t = make_task(1001, "stressor", 0)
        rec = run_task(t)
        self.assertEqual(set(rec), set(APPROACHES))
        for a, x in rec.items():
            if x["committed"]:
                self.assertTrue(x["estimator_is_mean"], a)
                self.assertNotEqual(x["variance_matches_declaration"], False, a)
                self.assertEqual(x["false"], not x["covered"])
                self.assertEqual(x["utility"], float(int(x["correct"]) - 3 * int(x["false"]) - x["cost"]))
        self.assertEqual(rec["naive"]["understatement"], 8.5)
        self.assertEqual(rec["declared"]["understatement"], 1.0)
        self.assertGreater(rec["naive"]["predicted_miss"], 0.5)

    def test_development_stressor_is_material(self):  # R11-C08 on development seeds
        miss = commits = 0
        for seed in DEV[:2]:
            for i in range(20):
                x = run_task(make_task(seed, "stressor", i))["naive"]
                commits += x["committed"]
                miss += bool(x["committed"] and not x["covered"])
        self.assertEqual(commits, 40)
        self.assertGreater(miss / commits, 0.3)


class Multidimensional(unittest.TestCase):
    def test_md_checks_on_development_fixtures(self):  # R11-C10, C11
        for d in MD_DIMS:
            for index in (0, 3):  # index 3 is a near-singular fixture
                fx = md_fixture(1000, d, index)
                self.assertEqual(fx.near_singular, index == 3)
                c = md_checks(fx)
                self.assertEqual([k for k in MD_KEYS if c[k] is not True], [], (d, index))
                rep = c["representation"]
                self.assertTrue(rep["feasible_at_rank"] and rep["below_rank_rejected"] and rep["competitor_feasible"])
                self.assertEqual(c["float_beyond_tolerance"], 0)
                self.assertEqual(c["float_backend"]["contradicted"], 0)
        with self.assertRaises(ValueError):
            md_fixture(1000, 1, 0)

    def test_fixtures_carry_two_identifiable_targets(self):
        """Post-qualification repair (R11C CM6): the shared-representation obligation needs two identifiable
        targets, so a fixture never has fewer."""
        for seed in DEV:
            for d in MD_DIMS:
                for index in range(8):
                    self.assertGreaterEqual(len(md_fixture(seed, d, index).identifiable), 2, (seed, d, index))

    def test_c23_fixtures_replay(self):
        self.assertEqual(md_fixture(1001, 4, 2), md_fixture(1001, 4, 2))
        self.assertEqual(md_coverage_task(1001, 4, 2), md_coverage_task(1001, 4, 2))

    def test_coverage_declarations(self):
        for d in MD_DIMS:
            t = md_coverage_task(1002, d, 1)
            out = {dec: md_coverage_run(t, dec) for dec in MD_COVERAGE_DECLARATIONS}
            self.assertTrue(all(r["committed"] for r in out.values()), d)
            # every design row loads 1 on coordinate 0 and every reading carries the shared factor (variance 1),
            # so no unbiased estimator of theta_0 has variance below 1; the joint declaration reports it
            self.assertGreaterEqual(out["joint"]["variance"], 1)
            self.assertEqual(len({r["variance"] for r in out.values()}), 3)


class Qualification(unittest.TestCase):
    def run_script(self, *args, timeout=900):
        env = dict(os.environ, PYTHONPATH=str(RALPH / "src"), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-B", "qualification/r11c_correlation_matrix.py", *args], cwd=RALPH,
                              env=env, capture_output=True, text=True, timeout=timeout)

    def test_evaluation_refuses_development_seeds(self):
        proc = self.run_script("--seeds", "1000", "--tasks", "1", "--jobs", "1")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("development seeds", proc.stderr)

    def test_development_preview(self):
        with tempfile.TemporaryDirectory() as work:
            out, md = os.path.join(work, "r11c.json"), os.path.join(work, "r11c.md")
            proc = self.run_script("--dev", "--seeds", "1000", "--tasks", "2", "--md-fixtures", "1", "--md-coverage",
                                   "2", "--jobs", "2", "--out", out, "--markdown", md)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            with open(out) as fh:
                report = json.load(fh)
            with open(md) as fh:
                text = fh.read()
        self.assertEqual((report["mode"], report["seeds"]), ("development", [1000]))
        self.assertEqual(set(report["preregistration"]), set(report["hypotheses"]))
        for h in ("CM1", "CM2", "CM3", "CM4", "CM5", "CM6", "CM7"):
            self.assertTrue(report["hypotheses"][h]["pass"], (h, report["hypotheses"][h]))
        self.assertIn("## Hypotheses", text)
        self.assertIn("stressor", text)


if __name__ == "__main__":
    unittest.main()
