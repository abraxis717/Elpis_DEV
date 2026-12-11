"""R10B: finite-family allocation on the resolution path (torch-free).

``archive_fixture.ArchiveSession`` returns exactly the Tower's evidence pages for the R9F suite, so
retrieval here is the retrieval the Tower produces. Real-Tower runs: ``qualification/r10b_family_matrix.py``.
"""
import ast
import pathlib
import unittest
from dataclasses import replace
from fractions import Fraction as F

from archive_fixture import ArchiveSession, identity

from ralph.bunnynet.family_contract import ALLOCATED
from ralph.integration import family_bench
from ralph.integration.active_bench import REGISTRY, make_suite, oracle
from ralph.integration.fair_bench import task_metrics
from ralph.integration.family_bench import (ERROR_BUDGET, REFERENCES, RULE_VARIANTS, VARIANTS, answer_alpha,
                                            blocked_task, exhaustive_retrieval, family_members, family_task,
                                            member_weights, selection_table)
from ralph.integration.r10b_selection_table import DEV_SEEDS, TABLE, TASKS_PER_SEED
from ralph.integration.tower_active import ALPHA_TEST, Gathered, Outcome, _ralph, family_order

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "ralph"
PROV = "test"


def run_seed(seed, n, u):
    suite = make_suite(seed, n, u_max=u)
    session = ArchiveSession(suite.pages)
    before = session.state()
    out = []
    for t in suite.truths:
        base, declared, blocked = exhaustive_retrieval(session, identity, t.task, REGISTRY)
        if blocked:
            out.append((t, base, declared, blocked_task(base, blocked), {"blocked": blocked}))
        else:
            outs, rec = family_task(base, t.task, declared, REGISTRY, table=TABLE, provenance=PROV)
            out.append((t, base, declared, outs, rec))
    assert session.state() == before, "retrieval changed the session"
    return out


class Members(unittest.TestCase):
    def test_family_is_what_the_selection_rule_can_select(self):
        self.assertEqual(family_members(("CA", "FB"), REGISTRY), (("all", ()),))
        names = [n for n, _ in family_members(("CA", "CB", "FB", "FS"), REGISTRY)]
        self.assertEqual(names, ["all", "-FB", "-FS", "-CA", "-CB"])  # bias-declared sources first (R9F order)
        self.assertEqual(names[1:], ["-" + s for s in family_order(("CA", "CB", "FB", "FS"), REGISTRY)])

    def test_weights_are_the_declared_development_frequencies(self):
        w = member_weights(family_members(("CA", "CB", "FB", "FS"), REGISTRY), TABLE)
        self.assertEqual(w["all"], F(TABLE["selected"]["all"], TABLE["tasks_with_3plus_sources"]))
        self.assertEqual(w["-FB"], F(TABLE["selected"]["FB"], TABLE["present"]["FB"]))
        self.assertEqual(w["-CA"], 0)  # never selected on the development seeds

    def test_error_budgets_are_matched(self):
        self.assertEqual(answer_alpha(make_suite(1001, 1).truths[0].task), F(1, 4) - ALPHA_TEST)
        for v in ("resolve_union",) + tuple(RULE_VARIANTS) + REFERENCES:
            self.assertEqual(ERROR_BUDGET[v], ("alpha - ALPHA_TEST", "ALPHA_TEST"))


class SelectionTable(unittest.TestCase):
    def test_the_frozen_table_is_reproduced_from_observable_outcomes(self):
        total = {"tasks_with_3plus_sources": 0, "present": {}, "selected": {}}
        for seed in DEV_SEEDS:
            suite = make_suite(seed, TASKS_PER_SEED, u_max=3)
            part = selection_table(ArchiveSession(suite.pages), identity, [t.task for t in suite.truths], REGISTRY)
            total["tasks_with_3plus_sources"] += part["tasks_with_3plus_sources"]
            for key in ("present", "selected"):
                for k, v in part[key].items():
                    total[key][k] = total[key].get(k, 0) + v
        self.assertEqual(total, TABLE)


class Variants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {u: run_seed(1001, 60, u) for u in (3, 6)}

    def test_every_allocation_is_value_blind_replayable_and_within_budget(self):
        n = 0
        for u, runs in self.runs.items():
            for t, _, _, _, rec in runs:
                for rule, r in rec.get("rules", {}).items():
                    n += 1
                    self.assertTrue(r["value_blind"], (u, t.task.entity, rule))
                    self.assertTrue(r["replay_ok"], (u, t.task.entity, rule))
                    self.assertTrue(r["within_budget"], (u, t.task.entity, rule))
                    self.assertLessEqual(F(r["sum"]), F(1, 5))
        self.assertGreater(n, 300)

    def test_infinite_schedule_family_decides_exactly_as_union_schedule(self):
        for runs in self.runs.values():
            for _, _, _, _, rec in runs:
                if "rules" in rec:
                    self.assertTrue(rec["union_parity"])

    def test_variants_share_retrieval_and_the_data_look(self):
        for runs in self.runs.values():
            for _, base, _, outs, rec in runs:
                for v in VARIANTS + REFERENCES:
                    self.assertEqual((outs[v].selects, outs[v].visits, outs[v].pages),
                                     (base.selects, base.visits, base.pages))
                if "rules" not in rec:
                    continue
                revoked = {outs[v].revoked for v in ("resolve_union",) + tuple(RULE_VARIANTS) + REFERENCES
                           if outs[v].decision == "COMMIT"}
                self.assertLessEqual(len(revoked), 1)
                self.assertEqual({outs[v].inconsistent_pairs for v in VARIANTS if v != "no_check"},
                                 {tuple(map(tuple, rec["edges"]))})

    def test_commitments_are_bunnynet_certified_with_the_stated_scope(self):
        seen = set()
        for runs in self.runs.values():
            for _, _, _, outs, _ in runs:
                for v in VARIANTS + REFERENCES:
                    o = outs[v]
                    if o.decision != "COMMIT":
                        continue
                    self.assertEqual(o.audit_commits, 1)
                    if v in RULE_VARIANTS:
                        self.assertIn("FINITE_FAMILY_UNION_CONDITIONAL_ON_MEMBER_VALIDITY:" + RULE_VARIANTS[v],
                                      o.coverage)
                        seen.add(v)
                    if v in REFERENCES:
                        self.assertTrue(o.coverage.startswith("REFERENCE_ONLY:ALLOCATION_CHOSEN_AFTER_THE_DATA_LOOK"))
                        self.assertNotIn("FINITE_FAMILY", o.coverage)
        self.assertGreaterEqual(seen, {"resolve_geometry", "resolve_utility"})

    def test_legacy_semantics_are_kept(self):
        # check_abstain and resolve_union are R9F's _ralph (check / resolve at the matched answer budget)
        for t, base, declared, outs, rec in self.runs[3]:
            if "rules" not in rec:
                continue
            g = Gathered(readings=list(declared))
            for name, check, task in (("check_abstain", "abstain", t.task),
                                      ("resolve_union", "resolve", replace(t.task, alpha=answer_alpha(t.task)))):
                legacy = Outcome(name, t.task.entity)
                _ralph(legacy, g, task, REGISTRY, check=check)
                self.assertEqual(outs[name].decision, legacy.decision, (t.task.entity, name))
                if legacy.decision == "COMMIT":
                    self.assertEqual((outs[name].estimate, outs[name].radius), (legacy.estimate, legacy.radius))

    def test_geometry_allocation_covers_each_member_it_admits(self):
        for runs in self.runs.values():
            for _, _, _, _, rec in runs:
                if "rules" not in rec:
                    continue
                need = {n: (st, req) for n, st, req, _ in rec["designs"]}
                for name, alpha, status in rec["rules"]["GEOMETRY"]["alloc"]:
                    if status == ALLOCATED:
                        self.assertGreaterEqual(F(alpha), F(need[name][1]))

    def test_metrics_are_computed_by_the_evaluator_only(self):
        t, _, _, outs, _ = self.runs[3][0]
        m = task_metrics("resolve_geometry", outs["resolve_geometry"], t, oracle(t)["feasible"])
        self.assertIn("supported_correct", m)


class Boundaries(unittest.TestCase):
    def test_family_bench_never_sees_truth(self):
        tree = ast.parse((SRC / "integration" / "family_bench.py").read_text())
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertNotIn("active_bench", {m.split(".")[-1] for m in modules if m})
        self.assertFalse({"Truth", "oracle", "oracle_row", "verdict"} & names)

    def test_blocked_tasks_abstain_in_every_variant(self):
        outs = blocked_task(Outcome("retrieval", "ENTAA", selects=2), "NO_DECLARED_EVIDENCE")
        self.assertEqual({o.decision for o in outs.values()}, {"ABSTAIN"})
        self.assertEqual(set(outs), set(VARIANTS + REFERENCES))

    def test_family_bench_imports_neither_torch_nor_the_tower(self):
        text = (SRC / "integration" / "family_bench.py").read_text()
        self.assertNotIn("import torch", text)
        self.assertNotIn("elpis_tower", text)
        self.assertTrue(family_bench.__doc__)


if __name__ == "__main__":
    unittest.main()
