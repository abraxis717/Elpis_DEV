"""R9F on a real Tower Session (subprocess; skipped when torch is not installed).

* ``r9f_fixture_probe.py``: the torch-free fixture returns exactly the Tower's evidence pages for
  every entity and alias query of the 150-task qualification suite, so the fast unit tests in
  ``test_r9f_active.py`` exercise the same retrieval results the Tower produces.
* ``qualification/r9f_active_matrix.py`` at 12 tasks: exits 0 only if every page is a typed
  record of the Tower grammar, the used Session equals its untouched twin in every section but
  ``revision_checks``, that counter differs by exactly 2 per RALPH select, and the same
  continuation gives identical logits, predictions, traces and records. The test also checks the
  native typed path and basic accounting. It asserts structure, not outcome counts.
"""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
PYTORCH_SRC = RALPH.parent / "pytorch" / "src"


def run(args, *, extra_path=()):
    path = os.pathsep.join([str(RALPH / "src"), str(PYTORCH_SRC), *map(str, extra_path)])
    env = dict(os.environ, PYTHONPATH=path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-B", *args], cwd=RALPH, env=env, capture_output=True, text=True,
                          timeout=900)
    return proc


@unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
class TowerMatrix(unittest.TestCase):
    def test_the_fixture_reproduces_tower_retrieval(self):
        proc = run([str(HERE / "r9f_fixture_probe.py"), "--tasks", "150"], extra_path=(HERE,))
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        out = json.loads(proc.stdout)
        self.assertEqual(out["differing"], [])
        self.assertEqual(out["identical"], out["queries"])
        self.assertGreater(out["queries"], 150)

    def test_small_matrix_on_a_real_session(self):
        proc = run(["qualification/r9f_active_matrix.py", "--tasks", "12", "--u-max", "3", "--markdown", os.devnull])
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:] + proc.stdout[-2000:])
        out = json.loads(proc.stdout)
        f = out["footprint"]
        self.assertEqual(f["differing_sections"], ["counters"])
        self.assertTrue(f["counters_equal_except_revision_checks"])
        self.assertEqual(f["revision_check_delta"], 2 * f["ralph_selects"])
        self.assertTrue(f["continuation_equal"])
        self.assertTrue(out["grammar"]["all_pages_typed_records"])
        self.assertEqual(out["native_typed_path"]["commitment"], "UNSUPPORTED_TYPED_GEOMETRY")
        (setting,) = out["settings"]
        for policy, v in setting["compact"].items():
            with self.subTest(policy=policy):
                self.assertEqual(v["commit"] + v["abstain"], 12)
                self.assertEqual(v["correct"] + v["false_claim"], v["commit"])
                self.assertGreaterEqual(v["selects"], 12)


if __name__ == "__main__":
    unittest.main()
