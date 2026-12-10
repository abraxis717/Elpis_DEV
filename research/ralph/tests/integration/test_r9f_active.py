"""R9F: bounded active coupling through ``Session.select`` (torch-free, fake session).

The fake session (``archive_fixture.ArchiveSession``) ranks pages like HARP and records every
attribute access. Scenarios are small hand-built archives with a known truth (theta = 500)
behind 40 filler pages, so that each mechanism can be checked exactly:

* the retriever's contract (complete pages only, clock checked, budget, nothing but ``select``);
* the declared record adapter and source declarations;
* each policy on alias, duplicate, undeclared-source, contradiction and budget cases, including
  the negative results (the union-schedule cost, the one-edge abstention).

The real-Tower runs are in ``qualification/r9f_active_matrix.py``.
"""
import unittest
from fractions import Fraction as F

from archive_fixture import ArchiveSession, alias, identity, measurement as m, page

from ralph.bunnynet import Disposition as D
from ralph.contracts import Act
from ralph.integration.tower_active import (ADJUDICATION_ASSUMPTION, POLICIES, AliasLink, SelectBudgetExhausted,
                                            SourceDeclaration, Task, TowerRetriever, adjudicate, alias_closure,
                                            consistency_edges, family_order, parse_pages, run_policy)
from ralph.integration.tower_contract import ContractViolation
from ralph.bunnynet.exact import SpecificationError

THETA = 500
REG = {
    "CA": SourceDeclaration("CA", 4, None, "clean reference A (synthetic declaration)"),
    "CB": SourceDeclaration("CB", 4, None, "clean reference B (synthetic declaration)"),
    "FS": SourceDeclaration("FS", 1, 2, "fast instrument S, offset at most 2 (synthetic declaration)"),
    "FB": SourceDeclaration("FB", 1, 2, "fast instrument B, offset at most 2 (synthetic declaration)"),
}
FILLER_NAMES = ("QWERT", "ZXCVB", "PLMKO", "UHBYG", "RDXSW")
FILL = [m(n, 300 + i, s, i) for n in FILLER_NAMES for i, s in enumerate(("CA", "CB", "FS", "FB", "XQ", "CA", "CB", "FS"), 1)]
TASK = Task("ENTAA", 3)
CONTRADICTION = ([m("ENTAA", v, "CA", i) for i, v in enumerate((501, 499, 498, 502, 500, 503), 1)]
                 + [m("ENTAA", v, "CB", i) for i, v in enumerate((497, 500, 501, 499, 502, 500), 1)]
                 + [m("ENTAA", v, "FB", i) for i, v in enumerate((525, 526, 524), 1)])  # FB offset +25
CHAIN = [m("ENTAA", 501, "CA", 1), alias("BQXWZ", "ENTAA"), alias("JKVMP", "BQXWZ"), m("JKVMP", 499, "CA", 2),
         m("JKVMP", 500, "CA", 3)]


def run(pages, policy, task=TASK, registry=REG):
    session = ArchiveSession(FILL + list(pages))
    before = session.state()
    out = run_policy(policy, session, identity, task, registry)
    assert session.state() == before, "a policy changed the session"
    return out, session


def false_claim(out) -> bool:
    return out.decision == "COMMIT" and abs(F(out.estimate) - THETA) > F(out.radius)


class RetrieverContract(unittest.TestCase):
    def test_select_returns_complete_owned_pages_and_leaves_the_session_unchanged(self):
        pages = [m("ENTAA", 501, "CA", 1), m("ENTAA", 499, "CB", 7)]
        session = ArchiveSession(FILL + pages)
        before = session.state()
        retriever = TowerRetriever(session, identity, budget=2)
        got = dict(retriever.select(b"ENTAA val"))
        self.assertEqual(got[32 * 40], pages[0])
        self.assertEqual(got[32 * 41], pages[1])
        self.assertEqual(len(got), 32)  # LIMIT records, each a complete 32-byte page
        self.assertTrue(all(len(p) == 32 for p in got.values()))
        self.assertEqual((retriever.calls, retriever.pages), (1, 32))
        self.assertGreater(retriever.visits, 0)
        self.assertEqual(session.state(), before)
        self.assertEqual(session.revision_checks, 2)

    def test_left_context_is_clipped_at_the_archive_origin(self):
        pages = [m("ENTAA", 501, "CA", 1)] + FILL
        session = ArchiveSession(pages, oldest=64)
        got = dict(TowerRetriever(session, identity, budget=1).select(b"ENTAA val"))
        self.assertEqual(got[64], pages[0])  # no left context before the origin
        self.assertEqual(got[96], pages[1])  # two bytes of left context removed

    def test_only_archived_evidence_pages_are_returned(self):
        # the active turn holds a complete page and a partial tail that both match the grammar
        active = m("ENTAA", 999, "CA", 9) + b"ENTAA val: 998 src: CA8"
        session = ArchiveSession(FILL + [m("ENTAA", 501, "CA", 1)], active=active)
        retriever = TowerRetriever(session, identity, budget=1)
        got = dict(retriever.select(b"ENTAA val"))
        self.assertEqual(got[32 * 40], m("ENTAA", 501, "CA", 1))
        self.assertTrue(all(a + 32 <= 32 * 41 for a in got))
        self.assertEqual(retriever.refused, 2)
        session = ArchiveSession(FILL + [m("ENTAA", 501, "CA", 1)], active=active)
        out = run_policy("ralph_resolve", session, identity, TASK, REG)
        self.assertEqual((out.readings_used, out.decision), (1, "ABSTAIN"))

    def test_budget_and_query_bounds(self):
        retriever = TowerRetriever(ArchiveSession(FILL), identity, budget=1)
        with self.assertRaises(SpecificationError):
            retriever.select(b"ab")
        with self.assertRaises(SpecificationError):
            retriever.select("ENTAA val")
        retriever.select(b"ENTAA val")
        with self.assertRaises(SelectBudgetExhausted):
            retriever.select(b"ENTAA val")
        self.assertEqual(retriever.calls, 1)
        with self.assertRaises(SpecificationError):
            TowerRetriever(ArchiveSession(FILL), identity, budget=0)
        with self.assertRaises(SpecificationError):
            TowerRetriever(ArchiveSession(FILL), identity, budget=True)

    def test_a_moving_clock_closed_session_or_open_cycle_is_refused(self):
        session = ArchiveSession(FILL + [m("ENTAA", 501, "CA", 1)], move_clock_on_select=True)
        with self.assertRaisesRegex(ContractViolation, "moved the token clock"):
            TowerRetriever(session, identity, budget=1).select(b"ENTAA val")
        with self.assertRaisesRegex(ContractViolation, "moved the token clock"):
            run_policy("ralph_resolve", ArchiveSession(FILL, move_clock_on_select=True), identity, TASK, REG)
        closed = ArchiveSession(FILL)
        closed.closed = True
        with self.assertRaisesRegex(ContractViolation, "closed"):
            TowerRetriever(closed, identity, budget=1).select(b"ENTAA val")
        cycling = ArchiveSession(FILL)
        cycling._in_cycle = True
        with self.assertRaisesRegex(ContractViolation, "inside a Session cycle"):
            TowerRetriever(cycling, identity, budget=1).select(b"ENTAA val")
        self.assertEqual(closed.queries + cycling.queries, [])

    def test_policies_touch_only_the_clock_and_select(self):
        allowed = {"closed", "_in_cycle", "raw", "s", "evidence_end", "roles", "select"}
        pages = [m("ENTAA", 501, "CA", 1), alias("BQXWZ", "ENTAA"), m("BQXWZ", 499, "FB", 2)]
        for policy in POLICIES:
            with self.subTest(policy=policy):
                out, session = run(pages, policy)
                self.assertLessEqual(set(session.touched), allowed)
                self.assertEqual(session.touched.count("select"), out.selects)
                self.assertEqual(session.revision_checks, 2 * out.selects)


class Adapter(unittest.TestCase):
    def test_only_the_declared_grammar_is_evidence(self):
        pages = [(0, m("ENTAA", 501, "CA", 1)), (32, alias("BQXWZ", "ENTAA")),
                 (64, page("ENTAA color: red size: big")), (96, page("ENTAA val: 50a src: CA1")),
                 (128, page("ENTAA val: 501 src: ca1")), (160, page("ENTAA val: 501 src: CA1 extra")),
                 (192, page("Key BQXWZ links to ENTAA size: S")), (224, page("ENTAA val: 1234567 src: CA1"))]
        readings, links = parse_pages(pages)
        self.assertEqual([(r.entity, r.value, r.source, r.index, r.address) for r in readings],
                         [("ENTAA", 501, "CA", 1, 0)])
        self.assertEqual(links, [AliasLink("BQXWZ", "ENTAA", 32)])

    def test_declarations_need_a_justification_and_carry_no_verified_flag(self):
        with self.assertRaises(SpecificationError):
            SourceDeclaration("CA", 4, None, "  ")
        with self.assertRaises(SpecificationError):
            SourceDeclaration("CA", 0, None, "x")
        with self.assertRaises(SpecificationError):
            SourceDeclaration("CA", 4, -1, "x")
        with self.assertRaises(SpecificationError):
            SourceDeclaration("C1", 4, None, "x")
        with self.assertRaises(TypeError):
            SourceDeclaration("CA", 4, None, "x", verified=True)
        self.assertTrue(REG["CA"].provenance().clean)
        self.assertEqual(REG["FB"].provenance().bias.radius, 2)
        with self.assertRaises(SpecificationError):
            run_policy("oracle", ArchiveSession(FILL), identity, TASK, REG)

    def test_alias_closure_follows_links_into_known_names_only(self):
        links = [AliasLink("BQXWZ", "ENTAA", 0), AliasLink("JKVMP", "BQXWZ", 32), AliasLink("ENTAA", "QWERT", 64),
                 AliasLink("ZXCVB", "PLMKO", 96)]
        self.assertEqual(alias_closure("ENTAA", links), ("ENTAA", "BQXWZ", "JKVMP"))


class Policies(unittest.TestCase):
    def test_alias_needed(self):
        pages = [m("ENTAA", 501, "CA", 1), alias("BQXWZ", "ENTAA"), m("BQXWZ", 499, "CA", 2), m("BQXWZ", 502, "CA", 3)]
        single, _ = run(pages, "single_pool")
        self.assertEqual((single.decision, single.selects, single.readings_used), ("ABSTAIN", 1, 1))
        self.assertTrue(single.reason.startswith(D.NOT_ADMITTED.value))
        for policy in ("follow_pool", "ralph_no_check", "ralph_resolve"):
            with self.subTest(policy=policy):
                out, _ = run(pages, policy)
                self.assertEqual((out.decision, out.selects, out.aliases_followed, out.readings_used),
                                 ("COMMIT", 2, 1, 3))
                self.assertEqual(out.estimate, F(1502, 3))
                self.assertFalse(false_claim(out))
        ralph, _ = run(pages, "ralph_resolve")
        self.assertAlmostEqual(float(ralph.radius), (F(329, 50) * F(4, 3)) ** 0.5, places=9)  # union look 1

    def test_alias_not_needed_saves_a_select(self):
        pages = [m("ENTAA", v, "CA", i) for i, v in enumerate((501, 498, 500), 1)] + [
            alias("BQXWZ", "ENTAA"), m("BQXWZ", 499, "CA", 4), m("BQXWZ", 502, "CA", 5)]
        follow, _ = run(pages, "follow_pool")
        ralph, _ = run(pages, "ralph_resolve")
        self.assertEqual((follow.decision, follow.selects, follow.readings_used), ("COMMIT", 2, 5))
        self.assertEqual((ralph.decision, ralph.selects, ralph.readings_used, ralph.aliases_followed),
                         ("COMMIT", 1, 3, 0))
        self.assertEqual(ralph.estimate, F(1499, 3))

    def test_mirrored_duplicates_are_counted_once(self):
        pages = [m("ENTAA", 503, "CA", 1)] * 3  # one reading mirrored on three pages
        for policy in ("single_pool", "follow_pool"):
            with self.subTest(policy=policy):
                out, _ = run(pages, policy)
                self.assertEqual((out.decision, out.duplicates_counted, out.readings_used), ("COMMIT", 2, 3))
                self.assertTrue(false_claim(out))  # 503 +- 2.31 excludes 500: variance under-stated 3x
        for policy in ("ralph_no_check", "ralph_resolve"):
            with self.subTest(policy=policy):
                out, _ = run(pages, policy)
                self.assertEqual((out.decision, out.duplicates_skipped, out.readings_used), ("ABSTAIN", 2, 1))
                self.assertTrue(out.reason.startswith(D.NOT_ADMITTED.value))
        empirical, _ = run(pages, "empirical")
        self.assertEqual((empirical.decision, empirical.reason), ("ABSTAIN", "FEWER_THAN_TWO_READINGS"))

    def test_conflicting_copies_of_one_reading_abstain(self):
        pages = [m("ENTAA", 503, "CA", 1), m("ENTAA", 499, "CA", 1), m("ENTAA", 500, "CA", 2), m("ENTAA", 501, "CA", 3)]
        for policy in ("ralph_no_check", "ralph_resolve"):
            out, _ = run(pages, policy)
            self.assertEqual((out.decision, out.reason), ("ABSTAIN", "CONFLICTING_DUPLICATE_READING: CA"))
        pooled, _ = run(pages, "single_pool")
        self.assertEqual((pooled.decision, pooled.duplicates_counted), ("COMMIT", 1))

    def test_an_undeclared_source_is_exploratory_only(self):
        pages = [m("ENTAA", 515, "XQ", i) for i in range(1, 5)] + [m("ENTAA", 516, "XQ", 5)]
        empirical, _ = run(pages, "empirical")
        self.assertEqual(empirical.decision, "COMMIT")
        self.assertTrue(false_claim(empirical))  # 515.2 +- 0.4: tight, consistent and wrong
        for policy in ("single_pool", "follow_pool", "ralph_no_check", "ralph_resolve"):
            with self.subTest(policy=policy):
                out, _ = run(pages, policy)
                self.assertEqual((out.decision, out.undeclared_excluded, out.readings_used), ("ABSTAIN", 5, 0))
                self.assertTrue(out.reason.startswith("NO_DECLARED_EVIDENCE"))

    def test_resolvable_contradiction_revokes_the_star_centre(self):
        pages = CONTRADICTION
        blind, _ = run(pages, "ralph_no_check")
        self.assertEqual(blind.decision, "COMMIT")
        self.assertTrue(false_claim(blind))  # 512.58 +- 1.82: the faulty fast source dominates
        out, _ = run(pages, "ralph_resolve")
        self.assertEqual(out.inconsistent_pairs, (("CA", "FB"), ("CB", "FB")))
        self.assertEqual((out.revoked, out.member_look, out.sources_used, out.readings_used), ("FB", 2, ("CA", "CB"), 12))
        self.assertEqual((out.decision, out.estimate), ("COMMIT", F(3001, 6)))
        self.assertIn("UNION_BOUND", out.coverage)
        self.assertAlmostEqual(float(out.radius), (4 * F(329, 50) * F(1, 3)) ** 0.5, places=9)  # look 2
        self.assertFalse(false_claim(out))

    def test_one_inconsistent_pair_cannot_be_resolved(self):
        pages = ([m("ENTAA", v, "CA", i) for i, v in enumerate((501, 499, 498, 502), 1)]
                 + [m("ENTAA", v, "FB", i) for i, v in enumerate((525, 526, 524), 1)])
        blind, _ = run(pages, "ralph_no_check")
        self.assertTrue(false_claim(blind))
        out, _ = run(pages, "ralph_resolve")
        self.assertEqual((out.decision, out.inconsistent_pairs), ("ABSTAIN", (("CA", "FB"),)))
        self.assertEqual(out.reason, f"CONTRADICTION_UNRESOLVED under {ADJUDICATION_ASSUMPTION}: CA~FB")

    def test_negative_the_union_schedule_costs_feasible_answers(self):
        pages = [m("ENTAA", 501, "CA", 1), m("ENTAA", 499, "CA", 2)]
        fixed, _ = run(pages, "ralph_no_check")
        self.assertEqual((fixed.decision, fixed.estimate), ("COMMIT", F(500)))
        self.assertAlmostEqual(float(fixed.radius), 8 ** 0.5, places=9)
        union, _ = run(pages, "ralph_resolve")
        self.assertEqual(union.decision, "ABSTAIN")  # 2.565 * sqrt(2) = 3.63 > 3
        self.assertTrue(union.reason.startswith(D.NOT_ADMITTED.value))

    def test_select_budget_exhaustion_abstains(self):
        pages = CHAIN
        short, _ = run(pages, "ralph_resolve", Task("ENTAA", 3, select_budget=2))
        self.assertEqual((short.decision, short.selects, short.readings_used), ("ABSTAIN", 2, 1))
        self.assertIn("select budget exhausted during retrieval", short.notes)
        enough, _ = run(pages, "ralph_resolve", Task("ENTAA", 3, select_budget=3))
        self.assertEqual((enough.decision, enough.selects, enough.aliases_followed, enough.readings_used),
                         ("COMMIT", 3, 2, 3))

    def test_retrieval_is_value_blind(self):
        layout = [("ENTAA", "CA", 1), ("ENTAA", "FB", 1), ("BQXWZ", "CA", 2), ("BQXWZ", "CB", 1)]
        queries = []
        for values in ((501, 520, 499, 500), (480, 500, 530, 777)):
            pages = [alias("BQXWZ", "ENTAA")] + [m(e, v, s, i) for (e, s, i), v in zip(layout, values)]
            out, session = run(pages, "ralph_resolve")
            queries.append((tuple(session.queries), out.selects, out.readings_used))
        self.assertEqual(queries[0], queries[1])

    def test_actions_are_recorded_in_the_r9d_vocabulary(self):
        out, _ = run(CONTRADICTION, "ralph_resolve")
        self.assertEqual([(s.act, s.candidate, s.disposition) for s in out.steps],
                         [(Act.ACQUIRE, "select:ENTAA", "SELECTED"), (Act.REVISE, "RevokeSource:FB", "COMMITTED"),
                          (Act.COMMIT, None, "ADMITTED")])
        self.assertEqual(out.assessments, 6)  # design check, three per-source estimates, admit, commit re-check
        short, _ = run(CHAIN, "ralph_resolve", Task("ENTAA", 3, select_budget=2))
        self.assertEqual([(s.act, s.candidate, s.disposition) for s in short.steps],
                         [(Act.ACQUIRE, "select:ENTAA", "SELECTED"), (Act.ACQUIRE, "select:BQXWZ", "SELECTED"),
                          (Act.ACQUIRE, "select:JKVMP", "SELECT_BUDGET_EXHAUSTED"), (Act.ABSTAIN, None, "NOT_ADMITTED")])
        for policy in POLICIES:
            with self.subTest(policy=policy):
                out, _ = run(CHAIN, policy)
                self.assertEqual(sum(s.cost for s in out.steps), out.selects)
                self.assertEqual(out.steps[-1].act.value, out.decision)

    def test_every_commit_is_one_audited_answer(self):
        pages = [m("ENTAA", v, "CA", i) for i, v in enumerate((501, 498, 500), 1)]
        for policy in ("single_pool", "follow_pool", "ralph_no_check", "ralph_resolve"):
            with self.subTest(policy=policy):
                out, _ = run(pages, policy)
                self.assertEqual((out.decision, out.audit_commits), ("COMMIT", 1))
        empirical, _ = run(pages, "empirical")
        self.assertEqual((empirical.decision, empirical.audit_commits), ("COMMIT", 0))
        self.assertIn("not a certified statement", empirical.coverage)


class Adjudication(unittest.TestCase):
    def reading(self, source, value, index=1):
        return parse_pages([(32 * index, m("ENTAA", value, source, index))])[0][0]

    def test_consistency_edges_use_the_exact_bonferroni_boundary(self):
        # one pair, k^2 = 1 / (1/20) = 20; clean V = 4 + 4: edge iff |d| > sqrt(160) = 12.65
        for delta, edge in ((12, False), (13, True)):
            edges, _ = consistency_edges([self.reading("CA", 500), self.reading("CB", 500 + delta)], REG)
            self.assertEqual(bool(edges), edge, delta)
        # bias-declared FS (bound 2) against CA: edge iff |d| - 2 > sqrt(20 * 5) = 10
        for delta, edge in ((12, False), (13, True)):
            edges, _ = consistency_edges([self.reading("CA", 500), self.reading("FS", 500 - delta)], REG)
            self.assertEqual(bool(edges), edge, delta)

    def test_adjudication_patterns(self):
        sources = ("CA", "CB", "FB", "FS")
        self.assertEqual(adjudicate((), sources), (None, True))
        self.assertEqual(adjudicate((("CA", "FB"),), sources), (None, False))
        self.assertEqual(adjudicate((("CA", "FB"), ("CB", "FB")), sources), ("FB", True))
        self.assertEqual(adjudicate((("CA", "FB"), ("CB", "FB"), ("FB", "FS")), sources), ("FB", True))
        self.assertEqual(adjudicate((("CA", "CB"), ("CA", "FB"), ("CB", "FB")), sources), (None, False))
        self.assertEqual(adjudicate((("CA", "CB"), ("FB", "FS")), sources), (None, False))

    def test_the_member_order_is_fixed_by_the_declarations(self):
        self.assertEqual(family_order(("CA", "CB", "FB", "FS"), REG), ("FB", "FS", "CA", "CB"))
        self.assertEqual(family_order(("CB", "FS"), REG), ("FS", "CB"))


if __name__ == "__main__":
    unittest.main()
