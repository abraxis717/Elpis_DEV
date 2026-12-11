"""R10A on a real Tower Session (subprocess; skipped when torch is not installed).

Runs ``qualification/r10a_fair_matrix.py`` (driver and workers) on two *development* seeds with 12
tasks each. The driver exits 0 only if, for every seed, every page is a typed record of the Tower
grammar, the used Session equals its untouched twin in every section but ``revision_checks``, that
counter differs by exactly 2 per select, and the same continuation gives identical results. The
test asserts structure and accounting, not outcome counts.
"""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from ralph.integration.fair_bench import CONTRIBUTIONS

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
PYTORCH_SRC = RALPH.parent / "pytorch" / "src"


@unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
class TowerFairMatrix(unittest.TestCase):
    def test_driver_on_development_seeds(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(RALPH / "src"), str(PYTORCH_SRC)]),
                   PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as work:
            out = os.path.join(work, "matrix.json")
            proc = subprocess.run([sys.executable, "-B", "qualification/r10a_fair_matrix.py", "--work", work,
                                   "--seeds", "1000", "1001", "--tasks", "12", "--jobs", "2", "--out", out,
                                   "--markdown", os.path.join(work, "matrix.md")],
                                  cwd=RALPH, env=env, capture_output=True, text=True, timeout=1200)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            with open(out) as fh:
                report = json.load(fh)
            self.assertTrue(os.path.getsize(os.path.join(work, "matrix.md")) > 0)
        c = report["checks"]
        self.assertEqual((c["seeds"], c["grammar_ok"], c["only_counters_differ"], c["revision_checks_explained"],
                          c["continuation_equal"]), (2, 2, 2, 2, 2))
        self.assertGreater(c["selects"], 0)
        main = [e for e in report["settings"] if e["alpha"] == report["main_alpha"]]
        self.assertEqual([e["u_max"] for e in main], [3, 6])
        for e in main:
            self.assertEqual(e["tasks"], 24)
            self.assertIn("oracle", e["policies"])
            for name, v in e["policies"].items():
                self.assertEqual(v["commits"] + v["abstentions"], 24, name)
                self.assertEqual(v["correct"] + v["false_claims"], v["commits"], name)
                if name not in ("naive_single", "naive_follow", "empirical", "oracle"):
                    self.assertEqual(v["commits_double_counting"], 0, name)
            self.assertEqual(set(e["contributions"]), {name for name, _, _ in CONTRIBUTIONS})


if __name__ == "__main__":
    unittest.main()
