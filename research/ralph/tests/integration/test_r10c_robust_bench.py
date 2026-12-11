"""R10C: the model-family robustness bench (evidence-level worlds; torch-free).

World generators and their violator accounting, the shared intake (mirrors, conflicts, undeclared
sources, ambiguous provenance), matched error budgets, truth-blindness of every procedure, and the
section 10 controls that the bench exercises: colluding faults with incorrect revocation, omission of
the true model, common-mode agreement with falsehood and the correct impossibility result.
Evaluation runs: ``qualification/r10c_robust_matrix.py``."""
import unittest
from dataclasses import replace
from fractions import Fraction as F

from ralph.integration import robust_bench as rb
from ralph.integration.robust_bench import (ALPHA, ERROR_BUDGET, GROUP, PROCEDURES, REFERENCES, ROBUST, WORLDS,
                                            WorldTask, family_sets, intake, make_task, run_task)

SEEDS = (1000, 1001)  # development seeds only
N = 12


def tasks(world):
    return [make_task(s, world, i) for s in SEEDS for i in range(N)]


def offsets_of(task):
    """Per-source mean deviation from theta of the delivered readings (a diagnostic only)."""
    by = {}
    for label, _, v in task.delivered:
        by.setdefault(label, []).append(v - task.theta)
    return {s: F(sum(v), len(v)) for s, v in by.items()}


class Worlds(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(make_task(1000, "honest", 3), make_task(1000, "honest", 3))
        self.assertNotEqual(make_task(1000, "honest", 3), make_task(1000, "honest", 4))
        self.assertNotEqual(make_task(1000, "honest", 3).delivered, make_task(1001, "honest", 3).delivered)
        with self.assertRaises(ValueError):
            make_task(1000, "nowhere", 0)

    def test_violator_accounting(self):
        expect = {"honest": lambda v, t: v == (), "ambiguous_provenance": lambda v, t: v == (),
                  "conflicting_mirror": lambda v, t: v == (), "one_violator": lambda v, t: len(v) == 1,
                  "identity_collision": lambda v, t: len(v) == 1, "two_independent": lambda v, t: len(v) == 2,
                  "two_colluding": lambda v, t: len(v) == 2, "faulty_anchor": lambda v, t: v == ("AN",),
                  "misdeclared_variance": lambda v, t: v == ("CA",),
                  "correlated_sources": lambda v, t: v == ("CA", "CB"),
                  "bias_limit_exceeded": lambda v, t: v == ("FB", "FS"),
                  "common_mode": lambda v, t: 0 < len(v) and set(v) <= set(GROUP),
                  "informative_missingness": lambda v, t: set(v) <= {"CA", "CB"}}
        self.assertEqual(set(expect), set(WORLDS))
        for world, ok in expect.items():
            for t in tasks(world):
                self.assertTrue(ok(t.violators, t), (world, t.index, t.violators))
                self.assertTrue(set(t.violators) <= {lab for lab, _, _ in t.delivered})

    def test_colluders_share_one_offset(self):
        for t in tasks("two_colluding"):
            s, u = dict(t.tags)["violators"]
            dev = offsets_of(t)
            # same injected offset; the per-source means differ only by reading noise (|noise| <= 2)
            self.assertLessEqual(abs(dev[s] - dev[u]), 4)

    def test_anchor_presence(self):
        self.assertTrue(all(t.anchor for t in tasks("faulty_anchor")))
        cm = tasks("common_mode")
        self.assertTrue(any(t.anchor for t in cm) and any(not t.anchor for t in cm))


class Intake(unittest.TestCase):
    def test_mirrors_conflicts_undeclared_and_ambiguity(self):
        delivered = (("CA", 0, 10), ("CA", 0, 10), ("FS", 0, 11), ("XQ", 0, 99), ("CA|FS", 0, 12))
        take = intake(delivered)
        self.assertEqual(take.mirrors_merged, 1)
        self.assertEqual(take.excluded, (("XQ", "UNDECLARED_SOURCE"),))
        self.assertEqual(take.sources, ("CA", "FS", "QQ"))
        env = take.registry["QQ"]
        self.assertEqual((env.variance, env.bias_bound), (F(4), F(2)))
        naive = intake(delivered, dedup=False)
        self.assertEqual(len(naive.readings), len(take.readings) + 1)  # the mirror counted as independent
        blocked = intake(delivered + (("FS", 0, 15),))
        self.assertEqual((blocked.blocked, blocked.readings), ("CONFLICTING_DUPLICATE_READING", ()))
        self.assertEqual(intake((("XQ", 0, 1),)).blocked, "NO_DECLARED_EVIDENCE")

    def test_envelope_is_valid_under_every_candidate(self):
        env = rb.envelope(rb.AMBIGUOUS, rb.REGISTRY)
        for c in rb.AMBIGUOUS:
            decl = rb.REGISTRY[c]
            self.assertGreaterEqual(env.variance, decl.variance)
            self.assertGreaterEqual(env.bias_bound, decl.bias_bound or 0)

    def test_conflicting_mirror_blocks_every_procedure(self):
        blocked = [t for t in tasks("conflicting_mirror") if intake(t.delivered).blocked]
        self.assertTrue(blocked)
        for t in blocked[:3]:
            rec = run_task(t)
            for p in PROCEDURES + REFERENCES:
                if p == "naive_intake":
                    continue
                for row in rec["rows"][p].values():
                    self.assertEqual(row["decision"], "ABSTAIN")
                    self.assertTrue(row["reason"].startswith("BLOCKED:CONFLICTING_DUPLICATE_READING"))


class Budgets(unittest.TestCase):
    def test_matched_error_budget(self):
        self.assertEqual(set(ERROR_BUDGET), set(PROCEDURES))
        for p, (a, d) in ERROR_BUDGET.items():
            self.assertLessEqual(a + d, ALPHA, p)
        for p in ROBUST:
            self.assertEqual(sum(ERROR_BUDGET[p]), ALPHA)

    def test_family_sets(self):
        self.assertEqual(len(family_sets("F1", ("CA", "FB", "FS"))), 4)
        self.assertEqual(len(family_sets("F2", ("CA", "FB", "FS"))), 7)
        cm = family_sets("F1_cm", ("AN", "CA", "FB", "FS"))
        self.assertEqual(cm[-1], ("CA", "FB", "FS"))
        self.assertEqual(len(family_sets("F1_cm", ("AN", "CA"))), 3)  # one group source: no group hypothesis
        with self.assertRaises(ValueError):
            family_sets("F3", ("CA",))


class Procedures(unittest.TestCase):
    def test_procedures_never_read_the_truth(self):
        for world in ("one_violator", "two_colluding", "common_mode"):
            for t in tasks(world)[:4]:
                a = run_task(t)
                b = run_task(replace(t, theta=t.theta + 1000, violators=()))
                for p in PROCEDURES:
                    for u in a["rows"][p]:
                        ra, rb_ = a["rows"][p][u], b["rows"][p][u]
                        self.assertEqual({k: ra[k] for k in ("decision", "reason", "lower", "upper")},
                                         {k: rb_[k] for k in ("decision", "reason", "lower", "upper")}, (world, p))

    def test_robust_commitments_are_replayed(self):
        n = 0
        for world in ("honest", "one_violator"):
            for t in tasks(world)[:6]:
                for p in ROBUST:
                    for row in run_task(t)["rows"][p].values():
                        if row["decision"] == "COMMIT":
                            n += 1
                            self.assertTrue(row["verified"])
                            self.assertEqual(row["reason"], "CERTIFIED_UNDER_BOUNDED_FAMILY")
        self.assertGreater(n, 0)

    def test_colluding_pair_incorrect_revocation_and_model_omission(self):
        task = WorldTask(0, "two_colluding", 0, 0, (("CA", 0, 0), ("CA", 1, 1), ("CA", 2, -1), ("FS", 0, 20),
                                                     ("FB", 0, 20)), ("FB", "FS"), False)
        rec = run_task(task)
        geo = rec["rows"]["resolve_geometry"]["6"]
        self.assertEqual(geo["revoked"], "CA")
        self.assertTrue(geo["incorrect_revocation"])
        self.assertEqual(geo["verdict"], "FALSE_CLAIM")
        f1 = rec["rows"]["robust_F1"]["6"]
        self.assertEqual((f1["verdict"], f1["truth_in_family"]), ("FALSE_CLAIM", False))
        f2 = rec["rows"]["robust_F2"]["6"]
        self.assertTrue(f2["truth_in_family"])
        self.assertNotEqual(f2["verdict"], "FALSE_CLAIM")
        self.assertEqual(f2["valid_eliminated"], 0)

    def test_common_mode_agreement_and_the_correct_impossibility(self):
        task = WorldTask(0, "common_mode", 0, 0, (("CA", 0, 6), ("CB", 0, 7), ("FS", 0, 6), ("FB", 0, 5)),
                         ("CA", "CB", "FB", "FS"), False)
        rec = run_task(task)
        for p in ("no_check", "check_abstain", "robust_F1"):
            self.assertEqual(rec["rows"][p]["6"]["verdict"], "FALSE_CLAIM", p)  # the group agrees on a falsehood
        cm = rec["rows"]["robust_F1_cm"]["6"]
        self.assertEqual((cm["decision"], cm["reason"]), ("ABSTAIN", "UNIDENTIFIABLE"))
        self.assertTrue(cm["truth_in_family"])
        anchored = replace(task, delivered=task.delivered + (("AN", 0, 0), ("AN", 1, 1)))
        cm = run_task(anchored)["rows"]["robust_F1_cm"]["6"]
        self.assertNotEqual(cm["verdict"], "FALSE_CLAIM")

    def test_common_mode_without_anchor_is_always_unidentifiable_for_F1_cm(self):
        n = 0
        for t in tasks("common_mode"):
            if t.anchor:
                continue
            n += 1
            for row in run_task(t)["rows"]["robust_F1_cm"].values():
                self.assertEqual(row["reason"], "UNIDENTIFIABLE")
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
