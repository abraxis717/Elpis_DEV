"""R10B on a real Tower Session (subprocess; skipped when torch is not installed).

Runs ``qualification/r10b_family_matrix.py`` (driver and workers) on two *development* seeds with 12
tasks each. The driver exits 0 only if every worker succeeded; the test then asserts the Tower
footprint checks, the per-task allocation checks (value-blind, replayable, within budget), union
parity, and the accounting of every variant. It asserts structure, not outcome counts.
"""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from ralph.integration.family_bench import REFERENCES, RULE_VARIANTS, VARIANTS

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
PYTORCH_SRC = RALPH.parent / "pytorch" / "src"


@unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
class TowerFamilyMatrix(unittest.TestCase):
    def test_driver_on_development_seeds(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(RALPH / "src"), str(PYTORCH_SRC)]),
                   PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as work:
            out = os.path.join(work, "matrix.json")
            proc = subprocess.run([sys.executable, "-B", "qualification/r10b_family_matrix.py", "--work", work,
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
        self.assertEqual([e["u_max"] for e in report["settings"]], [3, 6])
        for e in report["settings"]:
            self.assertEqual(e["tasks"], 24)
            self.assertEqual(set(e["policies"]), set(VARIANTS + REFERENCES) | {"oracle"})
            for name, v in e["policies"].items():
                self.assertEqual(v["commits"] + v["abstentions"], 24, name)
                self.assertEqual(v["correct"] + v["false_claims"], v["commits"], name)
                self.assertEqual(v["commits_double_counting"], 0, name)
            fam = e["family"]
            self.assertEqual(fam["checks"]["union_parity"], fam["with_family"])
            self.assertEqual(set(fam["rules"]), set(RULE_VARIANTS.values()))
            for rule, r in fam["rules"].items():
                self.assertEqual((r["value_blind"], r["replay_ok"], r["within_budget"]), (fam["with_family"],) * 3, rule)


if __name__ == "__main__":
    unittest.main()
