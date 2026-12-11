"""R10F: the qualification bench (new evidence-level generator families; torch-free).

World declarations and their split, noise within the declared variance, the evaluator's truth
accounting (sources that hold, shared errors, violators, valid hypotheses), truth-blindness of every
procedure, refusal of a family above the computation budget without mutation, exact parity of the
scalar and general paths and of the isolated runs, and the uncertainty helpers.

Discipline: procedures run here on development worlds only. Held-out worlds are generated on
development seeds to check their structure; no procedure is run on them. Evaluation runs:
``qualification/r10f_qualification_matrix.py``."""
import dataclasses
import importlib.util
import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as F
from math import isqrt

from ralph.integration import qualification_bench as qb
from ralph.integration.qualification_bench import (ALPHA, DELTA, ENVELOPE, ERROR_BUDGET, KINDS, NOISES, PROCEDURES,
                                                   REFERENCES, TIMED_U, TOWER_WORLDS, U_GRID, WORLDS, IntakeTruth,
                                                   TowerWorld, WorldConfig, build_family, family_sets, intake,
                                                   intake_truth, make_task, make_world, noise_sampler, run_procedure,
                                                   run_task, set_name, stratified_bootstrap, tower_suite_seed,
                                                   two_stage_bootstrap, utility)

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
PYTORCH_SRC = RALPH.parent / "pytorch" / "src"
SEEDS = (1000, 1001)  # development seeds only
N = 10
DEV = [w for w, c in WORLDS.items() if c.split == "development"]
HELD = [w for w, c in WORLDS.items() if c.split == "held_out"]


def tasks(world, n=N):
    return [make_task(world, s, i) for s in SEEDS for i in range(n)]


def take_and_truth(task):
    take = intake(task.delivered, task.registry)
    return take, (intake_truth(task, take) if not take.blocked else None)


def tagged(task, name):
    return [t for t in task.tags if t[0] == name]


class Declarations(unittest.TestCase):
    def test_worlds_and_splits(self):
        self.assertEqual(len(WORLDS), 15)
        self.assertEqual((len(DEV), len(HELD)), (4, 11))
        for fam in ("GA", "GB", "GC"):
            splits = [c.split for c in WORLDS.values() if c.family == fam]
            self.assertGreaterEqual(splits.count("development"), 1, fam)
            self.assertGreaterEqual(splits.count("held_out"), 2, fam)
        self.assertEqual([w.split for w in TOWER_WORLDS.values()].count("held_out"), 3)
        self.assertEqual([w.split for w in TOWER_WORLDS.values()].count("development"), 1)
        with self.assertRaises(ValueError):
            WorldConfig("bad", "GZ", "development", "")
        with self.assertRaises(ValueError):
            WorldConfig("bad", "GA", "test", "")
        with self.assertRaises(ValueError):
            WorldConfig("bad", "GA", "development", "", variances=(0, 1))
        with self.assertRaises(ValueError):
            TowerWorld("bad", "held_out", "", 0, F(0), F(0), F(0), F(0), F(0))

    def test_section_8_axes_are_varied(self):
        ws = list(WORLDS.values())

        def varies(f):
            return len({str(getattr(w, f)) for w in ws}) > 1

        for f in ("sources", "readings", "noise", "variances", "bounds", "faults", "fault_bins", "collusion",
                  "variance_faults", "chains", "chains_declared", "p_anchor", "p_anchor_fault", "correlated",
                  "mirror_count", "p_mirror_of_fault", "p_duplicate", "p_conflict", "p_ambiguous", "p_undeclared",
                  "p_missing", "p_selective", "retrieval_budget", "max_hypotheses"):
            self.assertTrue(varies(f), f)
        self.assertEqual({w.noise for w in ws}, set(NOISES))
        self.assertTrue({0, 1, 2, 3} <= {k for w in ws for k in w.faults})
        tw = list(TOWER_WORLDS.values())
        for f in ("select_budget", "p_fault", "p_alias", "p_chain", "p_mirror", "p_conflict"):
            self.assertGreater(len({str(getattr(w, f)) for w in tw}), 1, f)

    def test_tower_suite_seeds_are_per_world(self):
        seeds = {(w, s): tower_suite_seed(w, s) for w in TOWER_WORLDS for s in (1000, 1001, 1600)}
        self.assertEqual(len(set(seeds.values())), len(seeds))
        self.assertEqual(tower_suite_seed("TW_rich_budget", 1600), tower_suite_seed("TW_rich_budget", 1600))

    def test_matched_error_budget(self):
        for p in PROCEDURES:
            answer, test = ERROR_BUDGET[p]
            self.assertLessEqual(answer + test, ALPHA, p)
        for p in KINDS:
            self.assertEqual(ERROR_BUDGET[p], (ALPHA - DELTA, DELTA))


class Noise(unittest.TestCase):
    def test_noise_variance_within_declaration(self):
        rng = random.Random(0)
        for kind in NOISES:
            for v in (1, 2, 3, 4, 9, 16, 64):
                sampler, var = noise_sampler(kind, v)
                self.assertLessEqual(var, v, (kind, v))
                if kind == "uniform":
                    a = max(a for a in range(20) if F(a * (a + 1), 3) <= v)
                    support, expect = set(range(-a, a + 1)), F(a * (a + 1), 3)
                elif kind == "two_point":
                    a = isqrt(v)
                    support, expect = {-a, a}, F(a * a)
                elif kind == "contaminated":
                    b = isqrt(16 * v)
                    support, expect = {-b, 0, b}, F(b * b, 16)
                else:
                    support, expect = {-1, v}, F(v)  # mean (-v + v) / (v + 1) = 0
                self.assertEqual(var, expect, (kind, v))
                draws = [sampler(rng) for _ in range(4000)]
                self.assertTrue(set(draws) <= support, (kind, v))
                sd = float(var) ** 0.5
                self.assertLess(abs(sum(draws) / len(draws)), 5 * sd / len(draws) ** 0.5 + 1e-9, (kind, v))
        with self.assertRaises(ValueError):
            noise_sampler("cauchy", 1)


class Generators(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(make_task("GA_dense_uniform", 1000, 3), make_task("GA_dense_uniform", 1000, 3))
        self.assertNotEqual(make_task("GA_dense_uniform", 1000, 3).delivered,
                            make_task("GA_dense_uniform", 1000, 4).delivered)
        self.assertNotEqual(make_task("GA_dense_uniform", 1000, 3).delivered,
                            make_task("GA_dense_uniform", 1001, 3).delivered)
        self.assertEqual(make_world("GB_two_chains", 1000, 3), tuple(make_task("GB_two_chains", 1000, i)
                                                                    for i in range(3)))

    def test_delivery_is_declared_ambiguous_or_undeclared(self):
        for w in WORLDS:
            for t in tasks(w, 6):
                self.assertEqual(len(t.delivered), len(t.origins))
                if WORLDS[w].retrieval_budget is not None:
                    self.assertLessEqual(len(t.delivered), WORLDS[w].retrieval_budget)
                for label, _, _ in t.delivered:
                    if "|" in label:
                        self.assertTrue(all(c in t.registry for c in label.split("|")), (w, label))
                    else:
                        self.assertTrue(label in t.registry or label == "UA", (w, label))
                self.assertNotIn("UA", t.registry)

    def test_truth_accounting_invariants(self):
        for w in WORLDS:  # structure only: no procedure runs here
            for t in tasks(w):
                take, it = take_and_truth(t)
                if take.blocked:
                    continue
                self.assertEqual(set(it.holds), set(take.sources))
                self.assertTrue(it.valid(it.violators), (w, t.index))
                self.assertTrue({s for s, ok in it.holds.items() if not ok} <= set(it.violators))
                self.assertTrue(set(it.violators) <= set(take.sources))
                for a, b in it.shared:
                    self.assertTrue(a in it.violators or b in it.violators)
                for S in family_sets("F2", take.sources):
                    self.assertEqual(it.valid(S), set(it.violators) <= set(S) or (
                        {s for s, ok in it.holds.items() if not ok} <= set(S) and
                        not any(set(p) <= set(take.sources) - set(S) for p in it.shared)))

    def test_planted_failures_are_violations_and_honest_sources_hold(self):
        for w in WORLDS:
            for t in tasks(w):
                take, it = take_and_truth(t)
                if take.blocked:
                    continue
                present = set(take.sources)
                planted = set()
                for tag in t.tags:
                    if tag[0] == "faults":
                        planted |= set(tag[1])
                    elif tag[0] in ("variance_fault", "selective", "anchor_fault"):
                        planted.add(tag[1])
                    elif tag[0] == "correlated" and sum(1 for r in take.readings if r.source == tag[1]) >= 2:
                        planted.add(tag[1])
                off_chain = set()
                for tag in tagged(t, "chain_off"):  # a member whose own offset offsets the chain's may still hold
                    off_chain |= {s for s in present if s[0] == "KLN"[tag[1]]}
                    planted |= {s for s in off_chain if abs(t.truth[s].offset) > (t.registry[s].bias_bound or 0)}
                for s in planted & present:
                    self.assertFalse(it.holds[s], (w, t.index, s, t.tags))
                for s in present - planted:
                    if s == ENVELOPE or t.truth[s].copies:
                        continue
                    if any(tag[0] == "correlated" and tag[1] == s for tag in t.tags):
                        continue  # one surviving reading: holds
                    self.assertTrue(it.holds[s], (w, t.index, s, t.tags))

    def test_world_structure(self):
        for t in tasks("GA_colluding_three"):
            take, it = take_and_truth(t)
            self.assertEqual(len(it.violators), 3)
            self.assertEqual(len({t.truth[s].offset for s in it.violators}), 1)
            self.assertFalse(any(any(it.valid(S) for S in family_sets(k, take.sources)) for k in ("F1", "F2")))
        for t in tasks("GA_two_faults_skewed"):
            take, it = take_and_truth(t)
            self.assertEqual(len(it.violators), 2)
            self.assertFalse(any(it.valid(S) for S in family_sets("F1", take.sources)))
            self.assertTrue(any(it.valid(S) for S in family_sets("F2", take.sources)))
        for t in tasks("GA_misdeclared_variance"):
            take, it = take_and_truth(t)
            s = tagged(t, "variance_fault")[0][1]
            self.assertEqual(it.violators, (s,))
            self.assertEqual(t.truth[s].variance, 16 * t.registry[s].variance)
        for t in tasks("GB_undeclared_chain"):
            take, _ = take_and_truth(t)
            self.assertEqual(t.groups, ())
            self.assertEqual(family_sets("F1_cm", take.sources, t.groups), family_sets("F1", take.sources))
        seen_off = 0
        for t in tasks("GB_two_chains"):
            take, it = take_and_truth(t)
            self.assertEqual(len(t.groups), 2)
            if tagged(t, "chain_off"):
                seen_off += 1
                g = tagged(t, "chain_off")[0][1]
                self.assertTrue(set(it.violators) <= {s for s in take.sources if s[0] == "KL"[g]})
                self.assertTrue(any(it.valid(S) for S in family_sets("F1_cm", take.sources, t.groups)))
            else:
                self.assertEqual(it.violators, ())
        self.assertGreater(seen_off, 0)
        honest_mirror = 0
        for t in tasks("GC_fan_mirrors"):
            take, it = take_and_truth(t)
            m = tagged(t, "mirrors")
            if m and not take.blocked:
                original = m[0][1]
                if it.holds[original]:  # the copies, not the original, are revoked
                    self.assertTrue({"MA", "MB"} <= set(it.violators))
                    if not tagged(t, "faults"):
                        honest_mirror += 1
                        self.assertEqual(set(it.violators), {"MA", "MB"})
                        self.assertFalse(any(it.valid(S) for S in family_sets("F1", take.sources)))
                        self.assertTrue(any(it.valid(S) for S in family_sets("F2", take.sources)))
                else:
                    self.assertTrue({original, "MA", "MB"} <= set(it.violators))
                    self.assertFalse(any(it.valid(S) for S in family_sets("F2", take.sources)))
        self.assertGreater(honest_mirror, 0)
        blocked = envelope = 0
        for t in tasks("GC_ambiguous_missing"):
            take, _ = take_and_truth(t)
            blocked += take.blocked == "CONFLICTING_DUPLICATE_READING"
            envelope += ENVELOPE in take.sources
        self.assertGreater(envelope, 0)
        self.assertGreaterEqual(blocked, 0)

    def test_correlated_marginal_variance_is_declared(self):
        for t in tasks("GB_correlated_within"):
            for tag in tagged(t, "correlated"):
                s = tag[1]
                self.assertLessEqual(t.truth[s].variance, t.registry[s].variance)

    def test_validity_semantics(self):
        it = IntakeTruth({"A": True, "B": True, "C": False}, (("A", "B"),), ("B", "C"))
        self.assertFalse(it.valid(()))
        self.assertFalse(it.valid(("A",)))
        self.assertFalse(it.valid(("C",)))  # A and B share errors and are both kept
        self.assertTrue(it.valid(("B", "C")))
        self.assertTrue(it.valid(("A", "C")))
        self.assertTrue(it.valid(("A", "B", "C")))


class Families(unittest.TestCase):
    def test_family_sets(self):
        src = ("SA", "SB", "SC")
        self.assertEqual(family_sets("F1", src), ((), ("SA",), ("SB",), ("SC",)))
        self.assertEqual(len(family_sets("F2", src)), 1 + 3 + 3)
        groups = (("KA", "KB", "KC"), ("LA", "LB"))
        sets = family_sets("F1_cm", ("KA", "KB", "LA", "SA"), groups)
        self.assertEqual(sets[-1], ("KA", "KB"))  # the present members of a declared group
        self.assertEqual(len(sets), 1 + 4 + 1)  # a group with one present member adds nothing
        self.assertEqual(set_name(("KA", "KB"), "F1_cm"), "-GROUP[KA,KB]")
        self.assertEqual(set_name(("SA", "SB"), "F2"), "-SA-SB")
        with self.assertRaises(ValueError):
            family_sets("F3", src)

    def test_build_family(self):
        t = make_task("GB_one_chain_anchor", 1000, 0)
        take = intake(t.delivered, t.registry)
        from ralph.bunnynet.incremental import TaskState
        from ralph.integration.tower_active import ASSUMPTIONS
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        ts.ingest(qb._blocks(take))
        for p, kind in KINDS.items():
            fam = build_family(ts.state, kind, take.sources, t.groups)
            names = [h.name for h in fam.hypotheses]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(len(names), len(family_sets(kind, take.sources, t.groups)))
            self.assertEqual(fam.delta, DELTA)
            self.assertEqual(fam.base_digest, ts.state.digest())


class Procedures(unittest.TestCase):
    """Development worlds only."""

    def test_procedures_never_read_the_truth(self):
        for w in DEV:
            for t in tasks(w, 2)[:3]:
                blind = dataclasses.replace(t, theta=t.theta + 1000, origins=tuple(("x", "") for _ in t.origins),
                                            truth={}, ambiguous="", tags=())
                for p in PROCEDURES:
                    for u in (3, 6):
                        self.assertEqual(run_procedure(p, t, u), run_procedure(p, blind, u), (w, t.index, p, u))

    def test_scalar_general_and_isolated_runs_agree(self):
        for w in DEV:
            for i in range(2):
                rec = run_task(make_task(w, 1000, i), timed=True, memory=False)
                self.assertEqual(rec["mismatches"], [], (w, i))
                self.assertEqual(set(rec["ms"]), {f"{p}|{u}" for p in PROCEDURES for u in TIMED_U})
                for p in KINDS:
                    for u in U_GRID:
                        row = rec["rows"][p][str(u)]
                        if not rec["blocked"]:
                            self.assertEqual(row["method"], "SCALAR_SPECIALIZATION")
                            self.assertEqual(row["evaluations"], rec["family_size"][p])
                for u in TIMED_U:
                    for p in KINDS:
                        row = rec["rows"][p][str(u)]
                        if row["decision"] == "COMMIT":
                            self.assertIs(row["verified"], True)
                for p in PROCEDURES + REFERENCES:
                    for row in rec["rows"][p].values():
                        self.assertIn(row["verdict"], ("CORRECT", "FALSE_CLAIM", "ABSTAIN"))

    def test_untimed_runs_have_no_latency(self):
        rec = run_task(make_task("GA_dense_uniform", 1001, 0), timed=False)
        self.assertEqual(rec["ms"], {})
        self.assertEqual(rec["peak_kib"], {})
        self.assertEqual(rec["mismatches"], [])

    def test_computation_budget_refusal_without_mutation(self):
        cfg = dataclasses.replace(WORLDS["GA_dense_uniform"], name="TEST_budget")
        t = make_task(cfg, 1000, 0)
        take = intake(t.delivered, t.registry)
        n = len(take.sources)
        from ralph.bunnynet.incremental import TaskState
        from ralph.integration.tower_active import ASSUMPTIONS
        fresh = TaskState(1, assumptions=ASSUMPTIONS)
        fresh.ingest(qb._blocks(take))
        f2 = 1 + n + n * (n - 1) // 2
        refused = run_procedure("robust_F2", t, 3, max_hypotheses=f2 - 1)
        self.assertEqual((refused["decision"], refused["reason"]), ("ABSTAIN", "COMPUTATION_BUDGET"))
        self.assertEqual((refused["evaluations"], refused["pair_tests"], refused["family_size"]), (0, 0, f2))
        self.assertEqual(refused["state_bytes"], fresh.state.representation_bytes())
        at_budget = run_procedure("robust_F2", t, 3, max_hypotheses=f2)
        self.assertNotEqual(at_budget["reason"], "COMPUTATION_BUDGET")
        self.assertEqual(at_budget["evaluations"], f2)
        self.assertEqual(run_procedure("robust_F1", t, 3, max_hypotheses=n + 1)["evaluations"], n + 1)

    def test_conflicting_duplicate_blocks_every_procedure_but_the_naive_intake(self):
        cfg = dataclasses.replace(WORLDS["GA_dense_uniform"], name="TEST_conflict", p_conflict=F(1))
        t = make_task(cfg, 1000, 0)
        for p in PROCEDURES:
            row = run_procedure(p, t, 6)
            if p == "naive_intake":
                self.assertFalse(row["reason"].startswith("BLOCKED"))
            else:
                self.assertEqual(row["reason"], "BLOCKED:CONFLICTING_DUPLICATE_READING", p)
                self.assertEqual(row["evaluations"], 0)

    def test_naive_intake_counts_every_copy(self):
        more = 0
        for t in tasks("GC_mirror_duplicates"):
            take = intake(t.delivered, t.registry)
            naive = intake(t.delivered, t.registry, dedup=False)
            if take.blocked:
                continue
            self.assertGreaterEqual(len(naive.readings), len(take.readings))
            more += len(naive.readings) > len(take.readings)
            self.assertEqual(len(naive.readings) - len(take.readings), take.mirrors_merged)
        self.assertGreater(more, 0)

    def test_oracle_reference_revokes_every_violator(self):
        for t in tasks("GA_colluding_three", 3):
            take, it = take_and_truth(t)
            row = qb.oracle_row(t, take, it, 6)
            self.assertNotEqual(row["reason"], "REVOCATION_REFUSED")


class Uncertainty(unittest.TestCase):
    def test_bootstraps(self):
        cells = {"A": [0.0, 0.0, 0.0], "B": [1.0, 1.0, 1.0]}
        self.assertEqual(stratified_bootstrap(cells), (0.5, 0.5, 0.5))  # no variation within a world
        point, lo, hi = two_stage_bootstrap(cells)
        self.assertEqual(point, 0.5)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)  # variation between worlds widens the two-stage interval
        self.assertEqual(two_stage_bootstrap(cells), two_stage_bootstrap(cells))
        self.assertEqual(two_stage_bootstrap({"A": [0.25] * 4}), (0.25, 0.25, 0.25))
        self.assertEqual(two_stage_bootstrap({}), (None, None, None))
        mixed = {"A": [0.0, 1.0, 0.0, 1.0], "B": [0.5, 0.5], "C": [0.2, 0.4, 0.6]}
        p2, l2, h2 = two_stage_bootstrap(mixed)
        ps, ls, hs = stratified_bootstrap(mixed)
        self.assertAlmostEqual(p2, (0.5 + 0.5 + 0.4) / 3, places=6)
        self.assertEqual(p2, ps)
        self.assertTrue(l2 <= p2 <= h2 and ls <= ps <= hs)

    def test_utility(self):
        self.assertEqual(utility({"verdict": "CORRECT"}, 3), 1)
        self.assertEqual(utility({"verdict": "FALSE_CLAIM"}, 3), -3)
        self.assertEqual(utility({"verdict": "ABSTAIN"}, 3), 0)


class YieldTables(unittest.TestCase):
    def test_generated_tables_cover_every_tower_world(self):
        from ralph.integration.r10f_yield_tables import DEV_SEEDS, TABLES, TASKS_PER_SEED
        self.assertEqual(DEV_SEEDS, (1000, 1001, 1002, 1003, 1004))
        self.assertEqual(set(TABLES), set(TOWER_WORLDS))
        for name, table in TABLES.items():
            self.assertEqual(sum(table["entity"].values()), len(DEV_SEEDS) * TASKS_PER_SEED, name)
            for kind, bucket in table.items():
                self.assertTrue(all(isinstance(n, int) and n > 0 for n in bucket.values()), (name, kind))


def _env(with_torch=False):
    paths = [str(RALPH / "src")] + ([str(PYTORCH_SRC)] if with_torch else [])
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


class Matrix(unittest.TestCase):
    def test_evidence_driver_on_development_worlds(self):
        with tempfile.TemporaryDirectory() as work:
            out = os.path.join(work, "m.json")
            proc = subprocess.run([sys.executable, "-B", "qualification/r10f_qualification_matrix.py", "--dev",
                                   "--skip-tower", "--seeds", "1000", "--tasks", "2", "--jobs", "2", "--worlds",
                                   "GA_dense_uniform", "GC_mirror_duplicates", "--work", work, "--out", out,
                                   "--markdown", os.path.join(work, "m.md")],
                                  cwd=RALPH, env=_env(), capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            with open(out) as fh:
                report = json.load(fh)
            self.assertGreater(os.path.getsize(os.path.join(work, "m.md")), 0)
        self.assertEqual(report["mode"], "development preview")
        self.assertFalse(report["checks"]["eval_bank"])
        self.assertTrue(report["hypotheses"]["Q3"]["pass"])
        self.assertEqual(report["checks"]["evidence"]["mismatches"], 0)
        pw = report["evidence"]["per_world"]
        self.assertEqual(set(pw), {"GA_dense_uniform", "GC_mirror_duplicates"})
        for w, d in pw.items():
            for p, by_u in d["procedures"].items():
                for u, v in by_u.items():
                    self.assertEqual(v["correct"] + v["false"] + v["abstain"], 2, (w, p, u))

    def test_consumed_seed_banks_are_refused(self):
        with tempfile.TemporaryDirectory() as work:
            proc = subprocess.run([sys.executable, "-B", "qualification/r10f_qualification_matrix.py", "--skip-tower",
                                   "--seeds", "1500", "--tasks", "1", "--worlds", "GA_dense_uniform", "--work", work],
                                  cwd=RALPH, env=_env(), capture_output=True, text=True, timeout=600)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("consumed", proc.stderr)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
    def test_tower_driver_on_the_development_world(self):
        with tempfile.TemporaryDirectory() as work:
            out = os.path.join(work, "t.json")
            proc = subprocess.run([sys.executable, "-B", "qualification/r10f_qualification_matrix.py", "--dev",
                                   "--skip-evidence", "--seeds", "1000", "--tower-tasks", "6", "--tower-jobs", "1",
                                   "--work", work, "--out", out],
                                  cwd=RALPH, env=_env(with_torch=True), capture_output=True, text=True, timeout=1200)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            with open(out) as fh:
                report = json.load(fh)
        self.assertTrue(report["hypotheses"]["T1"]["pass"])
        c = report["checks"]["tower"]
        self.assertEqual(c["world_seed_pairs"], 1)
        self.assertGreater(c["selects"], 0)
        e = report["tower"]["worlds"]["TW_alias_heavy"]["settings"]
        for u in ("3", "6"):
            for name, v in e[u]["policies"].items():
                self.assertEqual(v["commits"] + v["abstentions"], 6, name)


if __name__ == "__main__":
    unittest.main()
