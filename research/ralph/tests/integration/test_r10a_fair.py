"""R10A: matched baselines, evaluator-only metrics and the R9D controller on the retriever (torch-free).

The fake session (``archive_fixture.ArchiveSession``) returns exactly the Tower's evidence pages for
the R9F suite (``r9f_fixture_probe.py``), so these tests exercise the retrieval results the Tower
produces. The real-Tower runs are in ``qualification/r10a_fair_matrix.py``.
"""
import ast
import inspect
import pathlib
import unittest
from fractions import Fraction as F

from archive_fixture import ArchiveSession, alias, identity, measurement as m

from ralph.contracts import Act
from ralph.controller import ExactPolicy
from ralph.hosted import MemoPolicy
from ralph.integration import fair_bench, tower_host
from ralph.integration.active_bench import REGISTRY, Truth, make_suite, oracle, summarize
from ralph.integration.fair_bench import (CONTRIBUTIONS, DECLARATIONS, FAIR_POLICIES, aggregate, assumptions_hold,
                                          bootstrap_mean_ci, oracle_row, paired, run_fair_policy, task_metrics, utility)
from ralph.integration.r10a_yield_table import DEV_SEEDS, TABLE, TASKS_PER_SEED
from ralph.integration.tower_active import POLICIES, Task, run_policy
from ralph.integration.tower_host import (answer_alpha, observe_yields, planning_query, registry_classes, run_controller,
                                          yield_model_from_table)

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "ralph"
MODEL = yield_model_from_table(TABLE, F(1, 20), provenance="R10A yield table (development seeds)")
FILL = [m(n, 300 + i, s, i) for n in ("QWERT", "ZXCVB", "PLMKO", "UHBYG", "RDXSW")
        for i, s in enumerate(("CA", "CB", "FS", "FB", "XQ", "CA", "CB", "FS"), 1)]


def fair(policy, pages, task=Task("ENTAA", 3), cache=None):
    session = ArchiveSession(FILL + list(pages))
    before = session.state()
    out, meta = run_fair_policy(policy, session, identity, task, REGISTRY, model=MODEL, cache={} if cache is None else cache)
    assert session.state() == before, "a policy changed the session"
    return out, meta, session


class YieldTable(unittest.TestCase):
    def test_the_frozen_table_is_reproduced_from_observable_deliveries(self):
        table = {}
        for seed in DEV_SEEDS:
            suite = make_suite(seed, TASKS_PER_SEED, u_max=3)
            for kind, bucket in observe_yields(ArchiveSession(suite.pages), identity, [t.task for t in suite.truths],
                                               REGISTRY).items():
                for k, n in bucket.items():
                    table.setdefault(kind, {})[k] = table.setdefault(kind, {}).get(k, 0) + n
        self.assertEqual(table, TABLE)

    def test_the_declared_model_is_exact_and_normalized(self):
        for kind in ("entity", "alias"):
            outs = MODEL.outcomes(kind)
            self.assertEqual(sum(o.probability for o in outs), 1)
            self.assertTrue(all(isinstance(o.probability, F) for o in outs))
        self.assertEqual(MODEL.cost("alias"), F(1, 20))
        self.assertEqual(set(TABLE), {"entity", "alias"})

    def test_development_and_evaluation_seeds_are_disjoint(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("r10a", SRC.parents[1] / "qualification" / "r10a_fair_matrix.py")
        tree = ast.parse(pathlib.Path(spec.origin).read_text())
        consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  for t in n.targets if isinstance(t, ast.Name) and t.id == "DEV_SEEDS"}
        self.assertEqual(consts["DEV_SEEDS"], DEV_SEEDS)
        self.assertFalse(set(DEV_SEEDS) & set(range(1100, 1120)))
        self.assertFalse(set(DEV_SEEDS) & set(range(9, 30)))


class Classes(unittest.TestCase):
    def test_sources_with_equal_declarations_share_a_class(self):
        classes, member = registry_classes(REGISTRY)
        self.assertEqual(member, {"CA": "v4", "CB": "v4", "FB": "v1_b2", "FS": "v1_b2"})
        self.assertEqual([(c.name, c.partition) for c in classes], [("v4", "CA"), ("v1_b2", "FB")])


class Controller(unittest.TestCase):
    PAGES = [m("ENTAA", v, "CA", i) for i, v in enumerate((501, 499, 498, 502), 1)] + \
        [alias("BQXWZ", "ENTAA")] + [m("BQXWZ", v, "CB", i) for i, v in enumerate((500, 501, 499, 500), 1)]

    def test_the_actual_r9d_exact_policy_decides(self):
        cache = {}
        out, meta, session = fair("controller", self.PAGES, cache=cache)
        self.assertIsInstance(cache["policy"], MemoPolicy)
        self.assertIsInstance(cache["policy"].inner, ExactPolicy)
        acquires = [s for s in out.steps if s.act is Act.ACQUIRE]
        self.assertTrue(acquires)
        for s in acquires:
            d = dict(s.detail)
            self.assertIn(d["controller_choice"], ("entity", "alias"))
            self.assertTrue(d["adapter_offer"].startswith("select:"))
        self.assertGreater(meta["planning_nodes"], 0)
        self.assertEqual(set(session.touched) - {"raw", "s", "evidence_end", "roles", "closed", "_in_cycle"}, {"select"})

    def test_every_commit_is_one_audited_answer_and_the_coverage_names_the_hosted_scope(self):
        out, _, _ = fair("controller", self.PAGES)
        self.assertEqual(out.decision, "COMMIT")
        self.assertEqual(out.audit_commits, 1)
        self.assertIn("HOSTED_DESIGN_DETERMINED", out.coverage)

    def test_retrieval_is_value_blind(self):
        shifted = [m("ENTAA", v + 37, "CA", i) for i, v in enumerate((501, 499, 498, 502), 1)] + \
            [alias("BQXWZ", "ENTAA")] + [m("BQXWZ", v - 90, "CB", i) for i, v in enumerate((500, 501, 499, 500), 1)]
        _, _, s1 = fair("controller", self.PAGES)
        _, _, s2 = fair("controller", shifted)
        self.assertEqual(s1.queries, s2.queries)

    def test_resolve_spends_a_matched_total_error_budget(self):
        task = Task("ENTAA", 3)
        self.assertEqual(answer_alpha(task, "controller_resolve"), F(1, 4) - F(1, 20))
        q = planning_query(task, "controller_resolve")
        self.assertEqual((q.coverage.alpha, q.coverage.monitoring, q.coverage.look), (F(1, 5), "UNION_SCHEDULE", 1))
        self.assertEqual(planning_query(task, "controller").coverage.alpha, F(1, 4))

    def test_check_abstains_on_a_contradiction_and_resolve_revokes_a_star(self):
        pages = ([m("ENTAA", v, "CA", i) for i, v in enumerate((501, 499, 498, 502, 500, 503), 1)]
                 + [m("ENTAA", v, "CB", i) for i, v in enumerate((497, 500, 501, 499, 502, 500), 1)]
                 + [m("ENTAA", v, "FB", i) for i, v in enumerate((525, 526, 524), 1)])
        check, _, _ = fair("controller_check", pages)
        self.assertEqual(check.decision, "ABSTAIN")
        self.assertTrue(check.reason.startswith("CONTRADICTION_DETECTED"))
        resolve, _, _ = fair("controller_resolve", pages, task=Task("ENTAA", 6))
        self.assertEqual(resolve.revoked, "FB")
        self.assertEqual(resolve.member_look, 2)
        self.assertEqual(resolve.decision, "COMMIT")
        self.assertLessEqual(abs(F(resolve.estimate) - 500), F(resolve.radius))
        self.assertIn([s.act for s in resolve.steps].count(Act.REVISE), (1,))

    def test_conflicting_copies_block_commitment(self):
        pages = [m("ENTAA", 501, "CA", 1), m("ENTAA", 499, "CA", 2), m("ENTAA", 500, "CA", 3),
                 m("ENTAA", 502, "CA", 4), m("ENTAA", 509, "CA", 2)]
        out, _, _ = fair("controller", pages)
        self.assertEqual(out.decision, "ABSTAIN")
        self.assertTrue(out.reason.startswith("HOST_BLOCKED: CONFLICTING_DUPLICATE_READING"))

    def test_the_controller_matches_the_design_threshold_on_a_suite(self):
        """Not a requirement: an observed fact the R10A report depends on, guarded against silent change."""
        suite = make_suite(1001, 40, u_max=3)
        session = ArchiveSession(suite.pages)
        cache = {}
        for t in suite.truths:
            a = run_controller("controller", session, identity, t.task, REGISTRY, model=MODEL, cache=cache).outcome
            b = run_policy("ralph_no_check", session, identity, t.task, REGISTRY)
            self.assertEqual((a.selects, a.decision), (b.selects, b.decision))
            if a.decision == "COMMIT":
                self.assertEqual((a.estimate, a.radius), (b.estimate, b.radius))
            else:  # R9F reads the data at an unadmitted design; the controller does not look at all
                self.assertIsNone(a.estimate)


class Baselines(unittest.TestCase):
    def test_policies_take_no_truth(self):
        for fn in (run_fair_policy, run_controller, run_policy):
            params = inspect.signature(fn).parameters
            self.assertNotIn("truth", params)
            for p in params.values():
                self.assertIsNot(p.annotation, Truth)
        for mod in (tower_host, SRC / "hosted.py"):
            path = pathlib.Path(mod.__file__) if hasattr(mod, "__file__") else mod
            text = path.read_text()
            self.assertNotIn("active_bench", text)
            self.assertNotIn("Truth", text)

    def test_every_policy_respects_the_shared_budget_and_identity_semantics(self):
        suite = make_suite(1002, 30, u_max=3)
        session = ArchiveSession(suite.pages)
        cache = {}
        for t in suite.truths:
            for p in FAIR_POLICIES:
                out, _ = run_fair_policy(p, session, identity, t.task, REGISTRY, model=MODEL, cache=cache)
                self.assertLessEqual(out.selects, t.task.select_budget)
                if p not in ("naive_single", "naive_follow"):
                    self.assertEqual(out.duplicates_counted, 0, p)
                if out.decision == "COMMIT" and p != "empirical":
                    self.assertEqual(out.audit_commits, 1, p)
                    self.assertTrue(set(out.sources_used) <= set(REGISTRY), p)

    def test_dedup_pool_is_certified_only_under_altered_declarations(self):
        pages = [m("ENTAA", v, "FS", i) for i, v in enumerate((502, 503, 501, 502), 1)] + \
            [m("ENTAA", v, "CA", i) for i, v in enumerate((500, 499, 501, 500), 1)]
        out, _, _ = fair("dedup_pool", pages)
        self.assertEqual(out.decision, "COMMIT")
        self.assertEqual(DECLARATIONS["dedup_pool"], "REGISTRY_BIAS_BOUNDS_DROPPED")
        cert, _, _ = fair("dedup_certified", pages)
        self.assertLess(F(out.radius), F(cert.radius))  # the dropped bias term is the only difference
        truth = Truth(Task("ENTAA", 3), 500, (), None, 0, (("CA", 0), ("FS", 2)), (), ())
        met = task_metrics("dedup_pool", out, truth, True)
        self.assertFalse(met["certified"])
        self.assertFalse(met["assumptions_hold"])  # FS offset 2 violates the dropped (zero) bias bound
        self.assertTrue(task_metrics("dedup_certified", cert, truth, True)["assumptions_hold"])

    def test_design_threshold_and_legacy_rows_are_the_r9f_policies(self):
        pages = Controller.PAGES
        for fair_name, legacy in fair_bench.LEGACY.items():
            a, _, _ = fair(fair_name, pages)
            b = run_policy(legacy, ArchiveSession(FILL + list(pages)), identity, Task("ENTAA", 3), REGISTRY)
            self.assertEqual((a.decision, a.reason, a.estimate, a.radius, a.selects),
                             (b.decision, b.reason, b.estimate, b.radius, b.selects))


class Metrics(unittest.TestCase):
    def truth(self, faulty=None, offsets=(("CA", 0), ("FS", 1))):
        return Truth(Task("ENTAA", 3), 500, (), faulty, 0, offsets, (), ())

    def test_coverage_error_width_and_utility(self):
        out, _, _ = fair("design_threshold", Controller.PAGES)
        met = task_metrics("design_threshold", out, self.truth(), True)
        err = abs(F(out.estimate) - 500)
        self.assertEqual(met["covered"], err <= F(out.radius))
        self.assertAlmostEqual(met["abs_error"], float(err))
        self.assertAlmostEqual(met["width"], float(2 * F(out.radius)))
        self.assertTrue(met["justified"])
        self.assertEqual(utility(met, 3, F(1, 20)), (1 if met["covered"] else -3) - F(1, 20) * out.selects)

    def test_a_used_faulty_source_violates_the_assumptions(self):
        out, _, _ = fair("design_threshold", [m("ENTAA", v, "FS", i) for i, v in enumerate((520, 521, 519, 520), 1)])
        bad = self.truth(faulty="FS", offsets=(("FS", 20),))
        self.assertFalse(assumptions_hold(out, bad, "REGISTRY"))
        self.assertIsNone(assumptions_hold(out, bad, "NONE"))

    def test_the_legacy_supported_correct_count_is_unchanged(self):
        suite = make_suite(1003, 40, u_max=3)
        session = ArchiveSession(suite.pages)
        rows = []
        for t in suite.truths:
            rows.append((t, oracle(t), {p: run_policy(p, session, identity, t.task, REGISTRY) for p in POLICIES}))
        legacy = summarize(rows)
        names = {v: k for k, v in fair_bench.LEGACY.items()}
        for p in POLICIES:
            if p not in names:
                continue
            ours = sum(task_metrics(names[p], res[p], t, o["feasible"])["supported_correct"] for t, o, res in rows)
            self.assertEqual(ours, legacy["policies"][p]["supported_correct"], p)

    def test_the_oracle_is_evaluator_only_and_uses_honest_evidence(self):
        suite = make_suite(1004, 20, u_max=3)
        for t in suite.truths:
            row = oracle_row(t)
            self.assertNotIn(t.faulty, row.sources_used)
            self.assertEqual(row.decision == "COMMIT", oracle(t)["feasible"])
        self.assertNotIn("oracle", FAIR_POLICIES)

    def test_aggregate_and_paired_bootstrap(self):
        rows = [{"commit": True, "covered": True, "abs_error": 1.0, "sq_error": 1.0, "width": 4.0, "registry_compliant": True,
                 "duplicate_free": True, "certified": True, "assumptions_hold": True, "justified": True, "faulty_used": False,
                 "feasible": True, "supported_correct": True, "selects": 1, "visits": 3, "assessments": 2, "revoked": None},
                {"commit": False, "feasible": True, "supported_correct": False, "selects": 2, "visits": 1, "assessments": 1,
                 "revoked": None, "faulty_used": False}]
        a = aggregate(rows)
        self.assertEqual((a["commits"], a["abstain_on_feasible"], a["selective_risk"]), (1, 1, 0.0))
        self.assertEqual(a["utility"]["lambda=3,c=1/20"], str(1 - F(3, 20)))
        self.assertEqual(bootstrap_mean_ci([1.0, 1.0, 1.0]), (1.0, 1.0, 1.0))
        self.assertEqual(bootstrap_mean_ci([0.0, 1.0], seed=3), bootstrap_mean_ci([0.0, 1.0], seed=3))
        per_seed = {1: {"x": rows, "y": rows}, 2: {"x": rows, "y": rows}}
        d = paired(per_seed, "x", "y", lambda r: r["selects"])
        self.assertEqual((d["mean_per_task"], d["tasks_with_increase"]), (0.0, 0))
        self.assertTrue(all(w in FAIR_POLICIES for _, a_, b_ in CONTRIBUTIONS for w in (a_, b_)))


class Boundaries(unittest.TestCase):
    def test_r10a_modules_reach_the_session_only_through_the_retriever(self):
        forbidden = {"query", "control", "commit_gate", "consume", "ingest", "check", "seal_archive", "scroll_archive",
                     "close", "typed_commit", "plan_admission", "carry"}
        for f in (SRC / "hosted.py", SRC / "integration" / "tower_host.py", SRC / "integration" / "fair_bench.py"):
            tree = ast.parse(f.read_text(), str(f))
            for node in ast.walk(tree):
                where = f"{f.name}:{getattr(node, 'lineno', '?')}"
                if isinstance(node, ast.Attribute) and node.attr == "select":
                    self.assertEqual(f.name, "tower_host.py", where)
                    self.assertEqual(ast.unparse(node), "self.retriever.select", where)
                if isinstance(node, ast.Attribute) and "session" in ast.unparse(node.value).split("."):
                    self.fail(f"{where} names a session attribute")
                # the modules holding a session name no other Session operation (hosted.py never holds one)
                if f.name != "hosted.py" and isinstance(node, ast.Attribute) and node.attr in forbidden:
                    self.fail(f"{where} names {node.attr}")

    def test_the_hosted_interface_is_host_independent(self):
        tree = ast.parse((SRC / "hosted.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn("integration", node.module or "")
                self.assertNotIn("tower", node.module or "")


if __name__ == "__main__":
    unittest.main()
