"""R11B bench: the authority worlds, their declarations, the truth-free policy view, and a development
preview of ``qualification/r11b_authority_matrix.py`` (torch-free).

Every generated task here uses the development seeds (1000-1004); the evaluation seeds 1800-1819 are
used only by the qualification script. Controls: R11-C18 (evaluated policies cannot access generator
truth) and C23 (deterministic replay), plus the six authority worlds of the brief's section 4.5.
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

from ralph.authority import CHAIN, FAILED, LedgerCache
from ralph.integration import authority_bench as bench
from ralph.integration.authority_bench import (BY, CONTROL_WORLDS, DEVELOPMENT_WORLDS, HELD_OUT_WORLDS, INSTRUMENTS,
                                               OUT_OF_SCOPE_WORLDS, POLICIES, REFERENCES, TOLERANCES, WORLDS,
                                               AuthorityTask, TaskView, declarations, make_task, make_world,
                                               run_policy, run_task)

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
DEV = (1000, 1001, 1002, 1003, 1004)


def present(task, s):
    return sum(1 for r in task.readings if r[0] == s)


class Worlds(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(set(DEVELOPMENT_WORLDS) | set(HELD_OUT_WORLDS), set(WORLDS))
        self.assertFalse(set(DEVELOPMENT_WORLDS) & set(HELD_OUT_WORLDS))
        self.assertTrue(set(CONTROL_WORLDS) <= set(HELD_OUT_WORLDS))
        self.assertEqual(OUT_OF_SCOPE_WORLDS, ("undeclared_shared",))
        self.assertEqual(len(CONTROL_WORLDS), 5)  # with self_compared_chain, the six controls of section 4.5
        with self.assertRaises(ValueError):
            make_task(1000, "nowhere", 0)
        with self.assertRaises(ValueError):
            declarations("nowhere")

    def test_c23_tasks_replay(self):
        for w in WORLDS:
            self.assertEqual(make_world(1000, w, 5), make_world(1000, w, 5))
            self.assertNotEqual(make_task(1000, w, 0), make_task(1001, w, 0))

    def test_world_properties(self):
        for seed in DEV[:2]:
            for w in WORLDS:
                for t in make_world(seed, w, 25):
                    h = dict(t.holds)
                    self.assertGreaterEqual(sum(1 for s in ("CA", "CB", "FS", "FB") if present(t, s)), 2)
                    self.assertEqual(h[CHAIN], t.offset == 0)
                    self.assertTrue(h["REF:NMI"] and h["REF:LAB"])
                    self.assertEqual(t.regime, "R2" if w == "regime_mismatch" else "R1")
                    for s in ("CA", "CB", "FS", "FB"):
                        self.assertTrue(h[s], (w, s))  # members' relative biases always hold
                    if w in ("honest", "honest_references"):
                        self.assertTrue(all(h.values()), (w, t.index))
                    elif w == "self_compared_chain":
                        self.assertNotEqual(t.offset, 0)
                        self.assertTrue(present(t, "ST") and not h["ST"])
                    elif w in ("shared_nuisance_refs", "undeclared_shared"):
                        self.assertTrue(present(t, "AN") and present(t, "AM"))
                        self.assertFalse(h["REF:TS"] or h["AN"] or h["AM"])
                        self.assertTrue(h[CHAIN] and not present(t, "ST"))
                    elif w == "expired_calibration":
                        self.assertFalse(present(t, "AN") or present(t, "AM"))
                        self.assertTrue(t.offset == 0 or 3 <= abs(t.offset) <= 8)
                    elif w == "anchor_chain_conflict":
                        self.assertTrue(present(t, "AN") and not present(t, "ST"))
                        self.assertEqual(h["AN"] + h[CHAIN], 1)
                    elif w == "regime_mismatch":
                        self.assertTrue(present(t, "AN") and not h["AN"] and h[CHAIN])
                    elif w == "duplicated_trusted":
                        an = [r[2] for r in t.readings if r[0] == "AN"]
                        self.assertEqual([r[2] for r in t.readings if r[0] == "AX"], an)
                        ay = [r[2] for r in t.readings if r[0] == "AY"]
                        self.assertTrue(len(ay) == len(an) and all(abs(a - b) <= 1 for a, b in zip(ay, an)))
                        self.assertFalse(h["AN"] or h["AX"] or h["AY"])
                        self.assertTrue(h[CHAIN])

    def test_declarations(self):
        base = {d.subject: d for d in declarations("honest")}
        self.assertTrue(all(d.verify() for w in WORLDS for d in declarations(w)))
        self.assertTrue(base["REF:NMI"].authority.root)
        self.assertEqual(base[CHAIN].authority.calibrated_against, "REF:LAB")
        for s in REFERENCES:
            self.assertEqual(base[s].authority.calibrated_against, "REF:NMI")
        expected = {
            "honest": set(), "honest_references": set(), "duplicated_trusted": {"AY"},
            "self_compared_chain": {CHAIN, "ST"}, "shared_nuisance_refs": {"AN", "AM", "REF:TS"},
            "expired_calibration": {CHAIN}, "anchor_chain_conflict": set(), "regime_mismatch": {"AN"},
            "undeclared_shared": set()}
        for w in WORLDS:
            d = {x.subject: x for x in declarations(w)}
            changed = {s for s in d if s not in base or d[s].digest != base[s].digest}
            self.assertEqual(changed, expected[w], w)
        d = {x.subject: x.authority for x in declarations("self_compared_chain")}
        self.assertEqual((d[CHAIN].calibrated_against, d["ST"].calibrated_against), ("ST", CHAIN))
        self.assertEqual({x.subject: x.authority.edges for x in declarations("duplicated_trusted")}["AY"],
                         (("DERIVED", "AN"),))
        self.assertEqual({x.subject: x.authority.scope for x in declarations("regime_mismatch")}["AN"], ("R1",))
        self.assertEqual({x.subject: x.authority.valid_until for x in declarations("expired_calibration")}[CHAIN], 5)


class Policies(unittest.TestCase):
    def test_c18_policies_receive_no_truth(self):
        self.assertEqual([f for f in TaskView.__dataclass_fields__], ["readings", "world", "regime"])
        task = make_task(1000, "regime_mismatch", 3)
        for p in POLICIES:
            with self.assertRaises(TypeError):
                run_policy(p, task, 3)
        with self.assertRaises(ValueError):
            run_policy("oracle", task.view(), 3)
        # the same view under a different truth gives the same decision
        twin = replace(task, theta=task.theta + 50, offset=7, holds=tuple((s, not v) for s, v in task.holds))
        for p in POLICIES:
            for u in TOLERANCES:
                a, b = run_policy(p, task.view(), u), run_policy(p, twin.view(), u)
                self.assertEqual(a, b, p)

    def test_c18_the_bench_reads_truth_only_to_score(self):
        tree = ast.parse(inspect.getsource(bench))
        readers = set()
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute) and node.attr in ("theta", "offset", "holds"):
                    readers.add(fn.name)
        self.assertEqual(readers, {"score"})

    def test_run_task_scores_and_ledgers(self):
        task = make_task(1000, "honest", 1)
        rec = run_task(task)
        self.assertEqual(set(rec["rows"]), {str(u) for u in TOLERANCES})
        for u, rows in rec["rows"].items():
            self.assertEqual(set(rows), set(POLICIES))
            for p, row in rows.items():
                self.assertIn(row["verdict"], bench.VERDICTS)
                self.assertEqual(row["answers"], 1 if row["decision"] == "COMMIT" else 0, p)
            led = rec["ledgers"][u]
            self.assertEqual(set(led["r11b"]) - set(led["r10d"]), {"REF:LAB", "REF:NMI"} | (
                {CHAIN} - set(led["r10d"])))
        self.assertEqual(rec["holds"], dict(task.holds))
        self.assertIsInstance(LedgerCache(), LedgerCache)

    def test_development_worlds(self):
        """Development seeds: the circular chain is never credited and the R11B policies make no false claim
        there; in the honest world the permissive gate commits nearly as often as plain admission."""
        counts = {}
        for seed in DEV[:2]:
            for w in DEVELOPMENT_WORLDS:
                for t in make_world(seed, w, 8):
                    rec = run_task(t)
                    for u, rows in rec["rows"].items():
                        st = rec["ledgers"][u]["r11b"]
                        if w == "self_compared_chain":
                            self.assertIn(st[CHAIN], FAILED)
                            self.assertIn(st["ST"], FAILED)
                        for p, row in rows.items():
                            k = (w, p, row["verdict"])
                            counts[k] = counts.get(k, 0) + 1
        for p in ("r11b_permissive", "r11b_strict"):
            self.assertEqual(counts.get(("self_compared_chain", p, "FALSE_CLAIM"), 0), 0)
        self.assertGreater(counts.get(("self_compared_chain", "admit_nc", "FALSE_CLAIM"), 0), 0)
        self.assertGreaterEqual(counts.get(("honest", "r11b_permissive", "CORRECT"), 0) + 2,
                                counts.get(("honest", "admit_nc", "CORRECT"), 0))


class Qualification(unittest.TestCase):
    def run_script(self, *args, timeout=900):
        env = dict(os.environ, PYTHONPATH=str(RALPH / "src"), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-B", "qualification/r11b_authority_matrix.py", *args], cwd=RALPH,
                              env=env, capture_output=True, text=True, timeout=timeout)

    def test_evaluation_refuses_development_seeds(self):
        proc = self.run_script("--seeds", "1000", "--tasks", "1", "--jobs", "1")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("development seeds", proc.stderr)

    def test_development_preview(self):
        with tempfile.TemporaryDirectory() as work:
            out, md = os.path.join(work, "r11b.json"), os.path.join(work, "r11b.md")
            proc = self.run_script("--dev", "--seeds", "1000", "1001", "--tasks", "4", "--jobs", "2", "--out", out,
                                   "--markdown", md)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            with open(out) as fh:
                report = json.load(fh)
            with open(md) as fh:
                text = fh.read()
        self.assertEqual((report["mode"], report["seeds"], report["worlds"]),
                         ("development", [1000, 1001], list(DEVELOPMENT_WORLDS)))
        hyp = report["hypotheses"]
        for h in ("BM1", "BM2", "BM3", "BM5", "BM6", "BM7", "BM4"):
            self.assertTrue(hyp[h]["pass"], (h, hyp[h]))
        self.assertEqual(hyp["BM4"]["scope"], "not_run")
        self.assertEqual(hyp["BE2"]["scope"], "development_preview")
        self.assertEqual(set(report["preregistration"]), {"BM1", "BM2", "BM3", "BM4", "BM5", "BM6", "BM7", "BE1", "BE2",
                                                          "BE3", "G1"})
        self.assertIn("# R11B authority matrix (development)", text)
        self.assertEqual(report["eval_seeds"], list(range(1800, 1820)))


if __name__ == "__main__":
    unittest.main()
