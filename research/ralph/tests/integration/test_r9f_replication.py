"""R9F replication aggregate (subprocess on a real Session; skipped when torch is not installed).

``qualification/r9f_replication.py`` runs the unchanged R9F matrix once per seed and aggregates
the per-seed outputs. The claims in ``docs/ACTIVE.md`` about seeds 10..29 rest on that
aggregate. This test runs the script on two seeds with 12 tasks each. It recomputes the sums,
the paired seed counts, the false-alarm totals and the fault tables directly from the per-seed
matrix outputs, with code independent of the script, and requires exact agreement. It asserts
bookkeeping, not outcome counts.
"""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
PYTORCH_SRC = RALPH.parent / "pytorch" / "src"
SEEDS = (10, 11)
POLICIES = ("single_pool", "follow_pool", "empirical", "ralph_no_check", "ralph_check_abstain", "ralph_resolve")


@unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
class ReplicationAggregate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        work = pathlib.Path(cls.tmp.name)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(RALPH / "src"), str(PYTORCH_SRC)]),
                   PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cls.proc = subprocess.run(
            [sys.executable, "-B", "qualification/r9f_replication.py", "--work", str(work / "seeds"), "--tasks", "12",
             "--seeds", *map(str, SEEDS), "--jobs", "2", "--out", str(work / "agg.json"),
             "--markdown", str(work / "agg.md")],
            cwd=RALPH, env=env, capture_output=True, text=True, timeout=900)
        cls.doc = json.loads((work / "agg.json").read_text()) if (work / "agg.json").is_file() else None
        cls.seeds = {s: json.loads((work / "seeds" / f"seed_{s}.json").read_text()) for s in SEEDS
                     if (work / "seeds" / f"seed_{s}.json").is_file()}
        cls.markdown = (work / "agg.md").read_text() if (work / "agg.md").is_file() else ""

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setting(self, seed, u):
        return next(s for s in self.seeds[seed]["settings"] if s["u_max"] == u)

    def test_every_seed_passes_its_own_matrix_checks(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr[-2000:] + self.proc.stdout[-2000:])
        checks = self.doc["per_seed_checks"]
        self.assertEqual(checks["failed"], [])
        for key in ("exit_0", "only_counters_differ", "revision_checks_explained", "continuation_equal", "grammar_ok"):
            self.assertEqual(checks[key], len(SEEDS), key)
        self.assertEqual(self.doc["seeds"], list(SEEDS))
        self.assertIn("| paired comparison | seeds |", self.markdown)

    def test_sums_and_ranges_match_the_per_seed_outputs(self):
        keys = {"commit": ("commit",), "correct": ("correct",), "supported_correct": ("supported_correct",),
                "false_claim": ("false_claim",), "abstain": ("abstain",), "abstain_feasible": ("feasible", "abstain"),
                "selects": ("selects",), "assessments": ("assessments",), "revocations": ("revocations",),
                "duplicate_commits": ("commits_relying_on_duplicates",),
                "undeclared_commits": ("commits_using_undeclared_sources",)}
        for agg in self.doc["aggregate"]["settings"]:
            u = agg["u_max"]
            for p in POLICIES:
                for column, path in keys.items():
                    values = []
                    for s in SEEDS:
                        v = self.setting(s, u)["compact"][p]
                        for k in path:
                            v = v[k]
                        values.append(v)
                    with self.subTest(u=u, policy=p, column=column):
                        got = agg["policies"][p][column]
                        self.assertEqual((got["sum"], got["min"], got["max"]), (sum(values), min(values), max(values)))
                for column, world in (("honest_false", "honest_world"), ("fault_false", "fault_world")):
                    total = sum(self.setting(s, u)["summary"][world][p]["FALSE_CLAIM"] for s in SEEDS)
                    self.assertEqual(agg["policies"][p][column]["sum"], total)
                aliases = sum(self.setting(s, u)["summary"]["policies"][p]["aliases_followed"] for s in SEEDS)
                self.assertEqual(agg["policies"][p]["aliases_followed"]["sum"], aliases)
            self.assertEqual(agg["tasks"], sum(self.setting(s, u)["summary"]["tasks"] for s in SEEDS))
            self.assertEqual(len(agg["rows"]), len(SEEDS) * len(POLICIES))

    def test_paired_counts_false_alarms_and_fault_tables(self):
        for agg in self.doc["aggregate"]["settings"]:
            u = agg["u_max"]
            fault = {s: {p: self.setting(s, u)["summary"]["fault_world"][p]["FALSE_CLAIM"] for p in POLICIES}
                     for s in SEEDS}
            sc = {s: {p: self.setting(s, u)["compact"][p]["supported_correct"] for p in POLICIES} for s in SEEDS}
            paired = agg["paired"]
            self.assertEqual(paired["fault-world false claims: check_abstain <= no_check"],
                             sum(fault[s]["ralph_check_abstain"] <= fault[s]["ralph_no_check"] for s in SEEDS))
            self.assertEqual(paired["supported_correct: ralph_no_check > both pooling"],
                             sum(sc[s]["ralph_no_check"] > max(sc[s]["single_pool"], sc[s]["follow_pool"]) for s in SEEDS))
            self.assertEqual(
                paired["supported_correct: resolve > check_abstain"] + paired["supported_correct: resolve = check_abstain"]
                + paired["supported_correct: resolve < check_abstain"], len(SEEDS))
            for p in ("ralph_check_abstain", "ralph_resolve"):
                for k in ("revocations", "contradiction_abstentions", "tested_tasks"):
                    self.assertEqual(agg["false_alarms"][p][k],
                                     sum(self.setting(s, u)["summary"]["false_alarms"][p][k] for s in SEEDS))
            for p, table in agg["fault_detection"].items():
                for b, row in table.items():
                    cells = {}
                    for s in SEEDS:
                        for k, v in self.setting(s, u)["summary"]["faults"].get(p, {}).get(b, {}).items():
                            cells[k] = cells.get(k, 0) + v
                    with self.subTest(u=u, policy=p, bin=b):
                        self.assertEqual(row["cells"], dict(sorted(cells.items())))
                        self.assertEqual(row["faults"], sum(cells.values()))
                        kinds = [(k.split(":")[0], k.split(":")[1], v) for k, v in cells.items()]
                        self.assertEqual(row["retrieved"], sum(v for kind, _, v in kinds
                                                               if not kind.startswith("faulty_not_retrieved")))
                        self.assertEqual(row["detected"], sum(v for kind, _, v in kinds
                                                              if kind in ("contradiction_abstain", "revoked_faulty")))
                        self.assertEqual(row["revoked_honest"], sum(v for kind, _, v in kinds if kind == "revoked_honest"))
                        self.assertEqual(row["false_claims"], sum(v for _, out, v in kinds if out == "FALSE_CLAIM"))


if __name__ == "__main__":
    unittest.main()
