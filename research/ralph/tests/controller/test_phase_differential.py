"""R9D: the shared Bellman operator reproduces the frozen AE, AG and AJ planners bit for bit.

The phase modules are loaded in a subprocess whose PYTHONPATH lists the phase source
directories explicitly (the same convention as verify_regression.py). No code edits sys.path,
and ralph.decision never imports a phase module.
"""
import ast
import json
import os
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]  # research/ralph
PHASE_SRC = [ROOT / "phases" / p / "src" for p in ("r20n0ae", "r20n0ag", "r20n0aj")]


class PhaseDifferential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join(str(p) for p in [ROOT / "src", *PHASE_SRC]))
        proc = subprocess.run([sys.executable, "-B", str(ROOT / "tests" / "controller" / "phase_differential_check.py")],
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
        cls.proc = proc
        cls.report = json.loads(proc.stdout) if proc.stdout.strip() else None

    def test_check_ran(self):
        self.assertIsNotNone(self.report, self.proc.stderr[-2000:])

    def test_no_mismatch_in_value_action_root_q_or_nodes(self):
        self.assertEqual(self.report["mismatches"], [])
        self.assertEqual(self.proc.returncode, 0)

    def test_case_coverage(self):
        self.assertGreaterEqual(self.report["cases"]["AE"], 25)
        self.assertGreaterEqual(self.report["cases"]["AG"], 10)
        self.assertGreaterEqual(self.report["cases"]["AJ"], 8)
        self.assertGreater(self.report["root_decisions"]["AE_read_decisions"], 0)  # not only immediate exits

    def test_comparison_is_sensitive(self):
        sens = self.report["mutation_sensitivity"]
        self.assertGreater(sens["reversed_outcome_order_detected"], 0)
        self.assertGreater(sens["zero_tie_tolerance_detected"], 0)

    def test_active_namespace_does_not_import_phases_or_edit_sys_path(self):
        for path in sorted((ROOT / "src" / "ralph").rglob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    names = []
                for name in names:
                    self.assertFalse(name.split(".")[0].startswith(("n0", "src", "phases", "frozen")), (path, name))
                if isinstance(node, ast.Attribute) and node.attr == "path" and getattr(node.value, "id", "") == "sys":
                    self.fail(f"{path} touches sys.path")


if __name__ == "__main__":
    unittest.main()
