"""R10E: incremental inference (``bunnynet.incremental``) against the general BunnyNet path.

Exact parity of every optimized path (canonical memo, leave-one-source-out, the scalar specialization
of the robust family, per-source statistics, the persistent planner), the qualified rebuilds
(exact replay, refusal after compaction, float64 cancellation), the verification cache (exact keys,
stale and forged reports, forced index collisions), atomic ingestion without partial mutation, source
compaction (exactness, sealing, kept ids, refusals, atomicity) and memory accounting by component."""
import random
import unittest
from dataclasses import replace
from fractions import Fraction as F

from ralph.bunnynet import incremental as inc
from ralph.bunnynet.contracts import Disposition as D
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.governor import (AddEvidence, AddPartition, BunnyNet, MergePartitions, Rejection, ReviseModel,
                                     RevokeSource)
from ralph.bunnynet.incremental import (CanonicalMemo, PersistentExactPolicy, PersistentPlanner, TaskState,
                                        VerificationCache, float_downdate, leave_one_source_out, scalar_robust_assess,
                                        scalar_single_source_stats)
from ralph.bunnynet.provenance import BlockProvenance
from ralph.bunnynet.resources import ResourcePolicy
from ralph.bunnynet.robust import Hypothesis, ModelFamily, derive_states, robust_assess, single_partition_stats
from ralph.bunnynet.sufficient_state import EvidenceBlock
from ralph.integration.tower_active import ASSUMPTIONS, Reading, SourceDeclaration, _bunnynet, _reading_id, \
    consistency_edges

ALPHA = F(1, 5)


def scalar_task(rng, n, m, *, outlier=True):
    names = [chr(65 + i // 26) + chr(65 + i % 26) for i in range(n)]
    reg = {s: SourceDeclaration(s, rng.choice((1, 2, 4)), rng.choice((None, 1, 2, F(1, 2))), "fixture") for s in names}
    readings = [Reading("ENTAA", rng.randint(-20, 20) + (rng.choice((0, 0, 30)) if outlier and k == 0 else 0), s, k,
                        1000 * i + k) for i, s in enumerate(names) for k in range(rng.randint(1, m))]
    return names, reg, readings


def loo_family(state, names, delta=F(1, 20), extra=()):
    hyps = (Hypothesis("ALL", ()),) + tuple(Hypothesis(f"L-{s}", (RevokeSource(s),)) for s in names) + tuple(extra)
    return ModelFamily("F1", "AT_MOST_ONE_VIOLATOR", state.digest(), hyps, delta)


def block(bid, source, value, var=1):
    return EvidenceBlock(bid, source, ((1,),), ((var,),), (value,))


def bias(bound):
    from ralph.bunnynet.contracts import BiasModel
    return BlockProvenance(bias=BiasModel(((1,),), bound, "fixture"))


class Memo(unittest.TestCase):
    def test_state_text_equals_canonical(self):
        rng = random.Random(1)
        memo = CanonicalMemo(max_entries=8)
        for _ in range(30):
            names, reg, rd = scalar_task(rng, rng.randint(1, 6), 3)
            st = _bunnynet(rd, reg, values=True, block_id=_reading_id).state
            self.assertEqual(memo.state_text(st), st.canonical())
            self.assertEqual(memo.state_digest(st), st.digest())
        self.assertLessEqual(len(memo), 8)  # eviction costs time, never correctness
        bn = BunnyNet(2, assumptions=ASSUMPTIONS)
        bn.apply(ReviseModel("first", ((1,), (0,))))
        bn.apply(AddPartition("p", retain_raw=True))
        bn.apply(AddEvidence("p", EvidenceBlock("b0", "s", ((1, 1),), ((2,),), (3,)), BlockProvenance(clean=True)))
        self.assertEqual(memo.state_text(bn.state), bn.state.canonical())

    def test_partition_reuse_across_states(self):
        memo = CanonicalMemo()
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        ts.ingest([(block(f"b{i}", f"S{chr(65 + i)}", i), bias(1)) for i in range(6)])
        memo.state_text(ts.state)
        misses = memo.misses
        ts.ingest([(block("x", "SA", 3), bias(1))])
        memo.state_text(ts.state)
        self.assertEqual(memo.misses - misses, 1)  # only the changed partition is serialized again


class LeaveOneOut(unittest.TestCase):
    def test_sole_source_downdate_equals_revocation(self):
        rng = random.Random(2)
        names, reg, rd = scalar_task(rng, 6, 3)
        st = _bunnynet(rd, reg, values=True, block_id=_reading_id).state
        for s in names:
            derived, method = leave_one_source_out(st, s)
            self.assertEqual(method, "DOWNDATE_SOLE_SOURCE_PARTITION")
            fam = ModelFamily("one", "x", st.digest(), (Hypothesis("L", (RevokeSource(s),)),))
            self.assertEqual(derive_states(st, fam)[0]["L"].digest(), derived.digest())
            others = [p for p in st.partitions if s not in p.sources]
            self.assertTrue(all(any(p is q for q in derived.partitions) for p in others))  # reused, not rebuilt

    def test_shared_partition_needs_retained_raw(self):
        bn = BunnyNet(1, assumptions=ASSUMPTIONS)
        bn.apply(AddPartition("lab", retain_raw=True))
        bn.apply(AddEvidence("lab", block("a0", "SA", 1), bias(1)))
        bn.apply(AddEvidence("lab", block("b0", "SB", 2), bias(1)))
        derived, method = leave_one_source_out(bn.state, "SA")
        self.assertEqual(method, "QUALIFIED_REBUILD_EXACT_REPLAY")
        fam = ModelFamily("one", "x", bn.state.digest(), (Hypothesis("L", (RevokeSource("SA"),)),))
        self.assertEqual(derive_states(bn.state, fam)[0]["L"].digest(), derived.digest())
        # compaction: merging sole-source partitions without raw evidence loses individual revocability
        bn2 = BunnyNet(1, assumptions=ASSUMPTIONS)
        for s in ("SA", "SB"):
            bn2.apply(AddPartition(s))
            bn2.apply(AddEvidence(s, block(f"{s}0", s, 1), bias(1)))
        prop = bn2.propose(MergePartitions("SA", "SB", "M"))
        self.assertIn(("revocation_lost", ("SA", "SB")), prop.outcome.details)
        bn2.commit(prop)
        with self.assertRaises(Rejection) as cm:
            leave_one_source_out(bn2.state, "SA")
        self.assertIs(cm.exception.disposition, D.UNSUPPORTED_UNCERTIFIED)
        with self.assertRaises(Rejection):
            leave_one_source_out(bn2.state, "ZZ")

    def test_float_downdate_qualification(self):
        exact = [F(1, 3), F(2, 7), F(5, 11), F(1, 2)]
        total = sum(float(x) for x in exact)
        v, m = float_downdate(total, float(exact[0]), [float(x) for x in exact[1:]])
        self.assertEqual(m, "DOWNDATE")
        self.assertAlmostEqual(v, float(sum(exact[1:])), places=12)
        # a dominant source: the downdate cancels every digit of the small remainder
        big = [F(10) ** 17, F(1, 3), F(2, 7)]
        total = sum(float(x) for x in big)
        naive = total - float(big[0])
        v, m = float_downdate(total, float(big[0]), [float(x) for x in big[1:]])
        self.assertEqual(m, "QUALIFIED_REBUILD_SUM")
        truth = float(big[1] + big[2])
        self.assertAlmostEqual(v, truth, places=12)
        self.assertGreater(abs(naive - truth), 0.1)  # the unqualified downdate would be badly wrong


class ScalarSpecialization(unittest.TestCase):
    def test_parity_with_general_path(self):
        rng = random.Random(4)
        methods = {}
        for trial in range(60):
            names, reg, rd = scalar_task(rng, rng.randint(1, 8), 3)
            st = _bunnynet(rd, reg, values=True, block_id=_reading_id).state
            extra = ()
            if len(names) >= 3 and trial % 3 == 0:
                extra = (Hypothesis("L2", (RevokeSource(names[0]), RevokeSource(names[1]))),)
            fam = loo_family(st, names, rng.choice((F(0), F(1, 20), F(1, 10))), extra)
            for u in (1, 3, 8):
                rep, method = scalar_robust_assess(st, fam, alpha=ALPHA, u_max=u, check=True)
                methods[method] = methods.get(method, 0) + 1
                self.assertEqual(rep.digest(), robust_assess(st, fam, alpha=ALPHA, u_max=u).digest())
        self.assertGreater(methods.get("SCALAR_SPECIALIZATION", 0), 150)

    def test_out_of_scope_runs_the_general_path(self):
        rng = random.Random(5)
        names, reg, rd = scalar_task(rng, 4, 2)
        st = _bunnynet(rd, reg, values=True, block_id=_reading_id).state
        fam = loo_family(st, names)
        cases = {
            "stale": (st, replace(fam, base_digest="0" * 64)),
            "identity collision": (st, loo_family(st, names, extra=(Hypothesis("DUP", (RevokeSource(names[0]),)),))),
            "model or target": (st, replace(fam, hypotheses=(Hypothesis("ALL", (), target=(2,)),))),
            "derivation": (st, replace(fam, hypotheses=(Hypothesis("X", (RevokeSource("ZZ"),)),))),
            "transition type": (st, replace(fam, hypotheses=(Hypothesis("X", (AddPartition("QQ"),)),))),
        }
        for reason, (state, family) in cases.items():
            rep, method = scalar_robust_assess(state, family, alpha=ALPHA, u_max=6)
            self.assertEqual(method, "GENERAL:" + reason)
            self.assertEqual(rep.digest(), robust_assess(state, family, alpha=ALPHA, u_max=6).digest())
        shared = BunnyNet(1, assumptions=ASSUMPTIONS)
        shared.apply(AddPartition("lab", retain_raw=True))
        shared.apply(AddEvidence("lab", block("a0", "SA", 1), bias(1)))
        shared.apply(AddEvidence("lab", block("b0", "SB", 2), bias(1)))
        f2 = ModelFamily("F", "x", shared.state.digest(), (Hypothesis("ALL", ()), Hypothesis("L", (RevokeSource("SA"),))))
        rep, method = scalar_robust_assess(shared.state, f2, alpha=ALPHA, u_max=6)
        self.assertEqual(method, "GENERAL:shared partition")
        self.assertEqual(rep.digest(), robust_assess(shared.state, f2, alpha=ALPHA, u_max=6).digest())
        two = BunnyNet(2, assumptions=ASSUMPTIONS)
        f3 = ModelFamily("F", "x", two.state.digest(), (Hypothesis("ALL", (), target=(1, 0)),))
        self.assertEqual(scalar_robust_assess(two.state, f3, alpha=ALPHA, u_max=6)[1], "GENERAL:model")  # 2 x 2 identity

    def test_oracle_check_catches_a_wrong_specialization(self):
        rng = random.Random(6)
        names, reg, rd = scalar_task(rng, 5, 2)
        st = _bunnynet(rd, reg, values=True, block_id=_reading_id).state
        fam = loo_family(st, names)
        real = inc.admit_radius
        try:
            inc.admit_radius = lambda u, b, s, k2, v, meter=None: replace(real(u, b, s, k2, v, meter),
                                                                       radius_upper=real(u, b, s, k2, v,
                                                                                         meter).radius_upper + 1)
            with self.assertRaises(AssertionError):
                scalar_robust_assess(st, fam, alpha=ALPHA, u_max=6, check=True)
        finally:
            inc.admit_radius = real

    def test_single_source_stats_without_rebuild(self):
        rng = random.Random(7)
        names, reg, rd = scalar_task(rng, 6, 3)
        st = _bunnynet(rd, reg, values=True, block_id=_reading_id).state
        fast = scalar_single_source_stats(st)
        general = single_partition_stats(st, "identity", (1,))
        self.assertEqual(fast, {next(iter(st.partition(pid).sources)): v for pid, v in general.items()})
        _, rebuilt = consistency_edges(rd, reg)
        self.assertEqual(fast, rebuilt)  # R9F rebuilds one BunnyNet per source for the same values


class Cache(unittest.TestCase):
    def setUp(self):
        rng = random.Random(8)
        self.names, self.reg, self.rd = scalar_task(rng, 5, 2, outlier=False)
        self.bn = _bunnynet(self.rd, self.reg, values=True, block_id=_reading_id)
        self.fam = loo_family(self.bn.state, self.names)

    def test_hits_misses_and_verification(self):
        cache = VerificationCache()
        st = self.bn.state
        rep = cache.derive(st, self.fam, alpha=ALPHA, u_max=6)
        self.assertIs(cache.derive(st, self.fam, alpha=ALPHA, u_max=6), rep)
        self.assertEqual((cache.hits, cache.misses), (1, 1))
        self.assertEqual(cache.verify(rep, st, self.fam, alpha=ALPHA, u_max=6), ())
        forged = replace(rep, lower=(rep.lower or 0) - 1)
        self.assertTrue(cache.verify(forged, st, self.fam, alpha=ALPHA, u_max=6))
        for kw in ({"u_max": 7}, {"alpha": F(1, 6)}):
            args = {"alpha": ALPHA, "u_max": 6, **kw}
            before = cache.misses
            cache.derive(st, self.fam, **args)
            self.assertEqual(cache.misses, before + 1)  # every key field matters
        self.assertTrue(cache.verify("certified", st, self.fam, alpha=ALPHA, u_max=6))

    def test_stale_reports_stay_invalid(self):
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        ts.ingest([(block(f"{s}0", s, 0), bias(1)) for s in ("SA", "SB", "SC")])
        fam = ModelFamily("F", "x", ts.state.digest(), (Hypothesis("ALL", ()),), F(1, 20))
        rep, _ = ts.robust(fam, alpha=ALPHA, u_max=6, check=True)
        self.assertEqual(ts.verify(rep, fam, alpha=ALPHA, u_max=6), ())
        ts.ingest([(block("SA1", "SA", 50), bias(1))])
        self.assertTrue(ts.verify(rep, fam, alpha=ALPHA, u_max=6))  # issued on another state
        self.assertEqual(ts.robust(fam, alpha=ALPHA, u_max=6)[0].disposition, "REJECTED_STALE")

    def test_forced_index_collision_is_a_miss(self):
        cache = VerificationCache()
        real = VerificationCache.__dict__["_index"]  # the staticmethod object itself
        try:
            VerificationCache._index = staticmethod(lambda text: "0" * 64)  # every key collides
            a = cache.derive(self.bn.state, self.fam, alpha=ALPHA, u_max=6)
            b = cache.derive(self.bn.state, self.fam, alpha=ALPHA, u_max=3)
            self.assertEqual(cache.misses, 2)  # the stored key text differs: no false hit
            self.assertEqual(b.digest(), robust_assess(self.bn.state, self.fam, alpha=ALPHA, u_max=3).digest())
            self.assertNotEqual(a.digest(), b.digest())
        finally:
            VerificationCache._index = real

    def test_bounded_entries(self):
        cache = VerificationCache(max_entries=2)
        for u in (1, 2, 3, 4):
            cache.derive(self.bn.state, self.fam, alpha=ALPHA, u_max=u)
        self.assertEqual(len(cache), 2)
        self.assertGreater(cache.retained_bytes(), 0)
        with self.assertRaises(SpecificationError):
            VerificationCache(max_entries=0)


class Task(unittest.TestCase):
    def test_incremental_ingestion_equals_a_fresh_build(self):
        rng = random.Random(9)
        names, reg, rd = scalar_task(rng, 7, 3)
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        for r in rd:  # one reading at a time, in delivery order
            decl = reg[r.source]
            out = ts.ingest([(EvidenceBlock(_reading_id(r), r.source, ((1,),), ((decl.variance,),), (r.value,)),
                              decl.provenance())])
            self.assertEqual(out, (D.COMMITTED, ""))
        fresh = _bunnynet(rd, reg, values=True, block_id=_reading_id)
        self.assertEqual(ts.digest(), fresh.state.digest())
        self.assertEqual(ts.state.digest(), fresh.state.digest())
        fam = loo_family(ts.state, names)
        rep, method = ts.robust(fam, alpha=ALPHA, u_max=6, check=True)
        self.assertEqual(method, "SCALAR_SPECIALIZATION")
        self.assertEqual(ts.verify(rep, fam, alpha=ALPHA, u_max=6), ())
        self.assertEqual(ts.single_source_stats(), consistency_edges(rd, reg)[1])

    def test_rejected_batches_leave_no_partial_mutation(self):
        tight = ResourcePolicy(max_observations=3)
        ts = TaskState(1, assumptions=ASSUMPTIONS, policy=tight)
        self.assertEqual(ts.ingest([(block("a0", "SA", 1), bias(1)), (block("b0", "SB", 1), bias(1))])[0], D.COMMITTED)
        digest, log = ts.digest(), ts.bn.audit_log()
        batch = [(block("c0", "SC", 1), bias(1)), (block("d0", "SD", 1), bias(1))]  # the second exceeds the bound
        disposition, obligation = ts.ingest(batch)
        self.assertIs(disposition, D.RESOURCE_EXHAUSTED)
        self.assertIn("observations", obligation)
        self.assertEqual((ts.digest(), ts.bn.audit_log()), (digest, log))
        self.assertIs(ts.ingest([(block("a0", "SA", 2), bias(1))])[0], D.REJECTED_STRUCTURAL)  # duplicate id
        self.assertIs(ts.ingest([("not", "items")])[0], D.INVALID_SPECIFICATION)
        self.assertEqual(ts.digest(), digest)

    def test_memory_is_accounted_and_grows(self):
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        sizes = []
        for k in range(4):
            ts.ingest([(block(f"b{k}{i}", f"S{chr(65 + i)}", k + i), bias(1)) for i in range(5)])
            sizes.append(ts.retained_bytes()["state_canonical_bytes"])
        self.assertTrue(all(a < b for a, b in zip(sizes, sizes[1:])))  # no constant-memory claim
        acc = ts.retained_bytes()
        self.assertEqual(acc["state_canonical_bytes"], ts.state.representation_bytes())

    def test_the_owner_keeps_the_live_state_only(self):
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        names = [f"S{chr(65 + i)}" for i in range(5)]
        family = None
        for k in range(6):
            for i, s in enumerate(names):  # single-block ingestion: one partition replaced per commit
                self.assertIs(ts.ingest([(block(f"b{k}{i}", s, k - i), bias(1))])[0], D.COMMITTED)
                family = loo_family(ts.state, names[:i + 1] if k == 0 else names)
                report, _ = ts.robust(family, alpha=ALPHA, u_max=6)
                self.assertEqual(ts.verify(report, family, alpha=ALPHA, u_max=6), ())
            r = ts.retained_bytes()
            live = sum(len(p.canonical()) for p in ts.state.partitions)
            self.assertEqual(r["memo_text_bytes"], live)  # no superseded partition is kept
            self.assertEqual((r["memo_entries"], r["scalar_part_entries"]), (5, 5))
            self.assertEqual(r["verification_cache_entries"], 1)  # the live state's re-derivation only
        stale, _ = ts.robust(family, alpha=ALPHA, u_max=6)
        self.assertIs(ts.ingest([(block("late", "SA", 9), bias(1))])[0], D.COMMITTED)
        self.assertEqual(ts.retained_bytes()["verification_cache_entries"], 0)
        self.assertTrue(ts.verify(stale, family, alpha=ALPHA, u_max=6))  # still stale after the entries were dropped
        fresh = robust_assess(ts.state, loo_family(ts.state, names), alpha=ALPHA, u_max=6)
        self.assertEqual(ts.robust(loo_family(ts.state, names), alpha=ALPHA, u_max=6)[0].digest(), fresh.digest())


class Compaction(unittest.TestCase):
    """Source compaction keeps the statistics exactly and represents what it gives up."""

    def task(self, n=5, m=6, seed=5):
        rng = random.Random(seed)
        names = [chr(65 + i // 26) + chr(65 + i % 26) for i in range(n)]
        reg = {s: SourceDeclaration(s, rng.choice((1, 2, 4)), rng.choice((None, 1, 2, F(1, 2))), "fixture")
               for s in names}
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        for s in names:
            d = reg[s]
            for k in range(m):
                value = rng.randint(-9, 9) + (25 if s == names[0] else 0)  # the first source is an outlier
                out = ts.ingest([(EvidenceBlock(f"{s}{k}", s, ((1,),), ((d.variance,),), (value,)), d.provenance())])
                self.assertIs(out[0], D.COMMITTED)
        return names, reg, ts

    @staticmethod
    def numbers(rep):  # everything a report states except the digests it binds
        return (rep.disposition, rep.consistency, rep.lower, rep.upper,
                tuple((h.name, h.status, h.estimate, h.radius, h.eliminated, h.tested_pairs, h.edges)
                      for h in rep.results))

    def test_compaction_is_exact_for_every_assessment(self):
        from ralph.bunnynet.governor import AdmissionQuery
        from ralph.bunnynet.uncertainty import CoverageSpec
        names, _, ts = self.task()
        query = AdmissionQuery("identity", (1,), 6, CoverageSpec("CHEBYSHEV", ALPHA))
        before_state, before = ts.state, ts.bn.assess(query)
        reports = {u: robust_assess(before_state, loo_family(before_state, names), alpha=ALPHA, u_max=u) for u in (3, 6)}
        stats = ts.single_source_stats()
        for i, s in enumerate(names):
            disposition, obligation, record = ts.compact(s, keep_ids=bool(i % 2))
            self.assertEqual((disposition, obligation), (D.COMMITTED, ""))
            self.assertEqual((record.blocks, record.n_obs), (6, 6))
        after = ts.bn.assess(query)
        for field in ("disposition", "estimate", "variance", "bias_rational", "radius_upper"):
            self.assertEqual(getattr(after, field), getattr(before, field), field)
        self.assertNotEqual(ts.state.digest(), before_state.digest())  # another evidence authority
        self.assertEqual(ts.single_source_stats(), stats)
        for u, rep in reports.items():
            fam = loo_family(ts.state, names)
            again, method = ts.robust(fam, alpha=ALPHA, u_max=u, check=True)
            self.assertEqual(method, "SCALAR_SPECIALIZATION")
            self.assertEqual(self.numbers(again), self.numbers(rep))
            stale = ts.verify(rep, fam, alpha=ALPHA, u_max=u)  # the pre-compaction report binds the old state
            self.assertTrue(stale and "another base state" in stale[0], stale)
        self.assertEqual(ts.state.observations(), len(names))  # each source now holds one summary block

    def test_a_sealed_source_refuses_everything_and_the_seal_is_necessary(self):
        from ralph.bunnynet.governor import StructuralGovernor
        from ralph.bunnynet.resources import Meter
        names, reg, ts = self.task(n=3, m=4)
        disposition, _, record = ts.compact("AA")
        self.assertIs(disposition, D.COMMITTED)
        self.assertIn("DEDUPLICATION_BY_BLOCK_ID", record.lost)
        self.assertNotIn("DEDUPLICATION_EXACT", record.kept)
        self.assertTrue(set(record.lost + record.kept) <= set(inc.CAPABILITIES))
        digest, log = ts.digest(), ts.bn.audit_log()
        d = reg["AA"]
        old = EvidenceBlock("AA0", "AA", ((1,),), ((d.variance,),), (99,))
        for blk in (old, replace(old, block_id="AA77")):
            disposition, obligation = ts.ingest([(blk, d.provenance())])
            self.assertIs(disposition, D.REJECTED_STRUCTURAL)
            self.assertIn("sealed by compaction", obligation)
        self.assertEqual((ts.digest(), ts.bn.audit_log()), (digest, log))
        # BunnyNet itself no longer holds the dropped ids: without the seal, a re-delivered block counts twice
        twice, _ = StructuralGovernor().apply(ts.state, AddEvidence("AA", old, d.provenance()), Meter(ts.state.policy))
        self.assertGreater(twice.partition("AA").stats.W[0][0], ts.state.partition("AA").stats.W[0][0])

    def test_kept_ids_keep_deduplication_exact(self):
        names, reg, ts = self.task(n=3, m=4)
        disposition, _, record = ts.compact("AB", keep_ids=True)
        self.assertIs(disposition, D.COMMITTED)
        self.assertNotIn("DEDUPLICATION_BY_BLOCK_ID", record.lost)
        self.assertIn("DEDUPLICATION_EXACT", record.kept)
        self.assertIn("BLOCK_LEVEL_REVISION", record.lost)
        import hashlib
        ids = ("AB0", "AB1", "AB2", "AB3")
        self.assertEqual(record.dropped_ids_digest, hashlib.sha256("\n".join(ids).encode()).hexdigest())
        d = reg["AB"]
        digest = ts.digest()
        disposition, obligation = ts.ingest([(EvidenceBlock("AB2", "AB", ((1,),), ((d.variance,),), (1,)),
                                              d.provenance())])
        self.assertEqual((disposition, obligation), (D.REJECTED_STRUCTURAL, "duplicate block id 'AB2' (compacted)"))
        partner = EvidenceBlock("AB9", "AB", ((1,),), ((d.variance,),), (1,),
                                cross_covariance=(("AB1", ((F(1, 4),),)),))
        disposition, obligation = ts.ingest([(partner, d.provenance())])
        self.assertIs(disposition, D.UNSUPPORTED_CORRELATION)
        self.assertIn("block-level revision was given up", obligation)
        self.assertEqual(ts.digest(), digest)
        self.assertIs(ts.ingest([(EvidenceBlock("AB8", "AB", ((1,),), ((d.variance,),), (1,)), d.provenance())])[0],
                      D.COMMITTED)  # new evidence from the source is still accepted
        disposition, _, second = ts.compact("AB", keep_ids=True)  # the summary and the new block, compacted again
        self.assertEqual((disposition, second.summary_block, second.blocks), (D.COMMITTED, "AB#compact1", 2))
        self.assertIs(ts.ingest([(EvidenceBlock("AB#compact0", "AB", ((1,),), ((1,),), (1,)),
                                  d.provenance())])[0], D.REJECTED_STRUCTURAL)

    def test_out_of_scope_compaction_is_refused_without_mutation(self):
        from ralph.bunnynet.contracts import BiasModel
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        bn = ts.bn
        bn.apply(AddPartition("lab"))
        bn.apply(AddEvidence("lab", block("a0", "SA", 1), bias(1)))
        bn.apply(AddEvidence("lab", block("b0", "SB", 2), bias(1)))
        ts.ingest([(block("o0", "SO", 1), bias(1))])
        bn.apply(AddPartition("SR", retain_raw=True))
        for k in range(2):
            bn.apply(AddEvidence("SR", block(f"r{k}", "SR", k), bias(1)))
        bn.apply(AddPartition("SC", retain_raw=True))  # a correlated partner must be retained
        bn.apply(AddEvidence("SC", block("c0", "SC", 1), bias(1)))
        out = bn.apply(AddEvidence("SC", EvidenceBlock("c1", "SC", ((1,),), ((1,),), (2,),
                                                       cross_covariance=(("c0", ((F(1, 4),),)),)), bias(1)))
        self.assertIs(out.disposition, D.COMMITTED)
        ts.ingest([(block("m0", "SM", 1), BlockProvenance(clean=True)), (block("m1", "SM", 2), bias(1))])
        ts.ingest([(block("u0", "SU", 1), bias(1)), (block("u1", "SU", 2), BlockProvenance())])
        ts.ingest([(block("h0", "SH", 1), BlockProvenance(bias=BiasModel(((1,),), 1, "fixture"), rho_sq=F(1, 4))),
                   (block("h1", "SH", 2), bias(1))])
        digest, log = ts.digest(), bn.audit_log()
        for source, why in (("SA", "shared"), ("SO", "fewer than two blocks"), ("SR", "retained"), ("SC", "correlated"),
                            ("SM", "mixes clean and bounded"), ("SU", "unbounded"), ("SH", "RHO")):
            disposition, obligation, record = ts.compact(source)
            self.assertIs(disposition, D.UNSUPPORTED_UNCERTIFIED, source)
            self.assertIn(why, obligation)
            self.assertIsNone(record)
        self.assertEqual(ts.compact("ZZ")[0], D.REJECTED_STRUCTURAL)
        self.assertEqual(ts.compact("SO", keep_ids=1)[0], D.INVALID_SPECIFICATION)
        self.assertEqual((ts.digest(), bn.audit_log(), ts.compactions, ts.sealed), (digest, log, [], set()))
        wide = TaskState(2, assumptions=ASSUMPTIONS)
        for k in range(2):
            wide.ingest([(EvidenceBlock(f"w{k}", "SW", ((1, 0),), ((1,),), (k,)), bias(1))])
        self.assertIn("dimension", wide.compact("SW")[1])

    def test_a_refused_batch_leaves_the_source_in_place(self):
        """The compaction batch (revoke, re-add, summary) is pre-checked as a whole: a summary that would
        exceed the representation bound leaves nothing revoked."""
        from ralph.bunnynet.contracts import BiasModel
        tiny = BlockProvenance(bias=BiasModel(((1,),), 1, "j"))

        def build(policy):
            ts = TaskState(1, assumptions=ASSUMPTIONS, policy=policy)
            outs = [ts.ingest([(block(f"t{k}", "ST", k), tiny)]) for k in range(2)]
            return ts, all(o[0] is D.COMMITTED for o in outs)
        twin, _ = build(ResourcePolicy())
        size0 = twin.state.representation_bytes()
        self.assertIs(twin.compact("ST")[0], D.COMMITTED)
        self.assertGreater(twin.state.representation_bytes(), size0)  # two tiny blocks: the summary is larger
        for bound in range(size0 - 64, size0 + 64):
            ts, ok = build(ResourcePolicy(max_representation_bytes=bound))
            if ok and ts.state.representation_bytes() <= bound:
                break
        self.assertTrue(ok)
        digest, log = ts.digest(), ts.bn.audit_log()
        disposition, obligation, record = ts.compact("ST")
        self.assertIs(disposition, D.RESOURCE_EXHAUSTED)
        self.assertIn("representation_bytes", obligation)
        self.assertEqual((ts.digest(), ts.bn.audit_log(), record), (digest, log, None))
        self.assertIsNotNone(ts.state.source_partition("ST"))

    def test_memory_accounting_by_component(self):
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        acc = {}
        for k in range(40):
            ts.ingest([(block(f"g{k}", "SG", k % 5), bias(1))])
            if k in (1, 39):
                acc[k] = ts.accounting()
        parts = ("statistical_core", "deduplication", "revocation", "provenance", "partition_other", "state_other")
        for a in acc.values():
            self.assertEqual(sum(a[p] for p in parts), a["state_total"])
        self.assertEqual(acc[39]["state_total"], ts.state.representation_bytes())
        self.assertLess(acc[39]["statistical_core"], 2 * acc[1]["statistical_core"])  # bounded in the observations
        self.assertGreater(acc[39]["deduplication"], 10 * acc[1]["deduplication"])  # exact ids grow
        self.assertGreater(acc[39]["provenance"], 10 * acc[1]["provenance"])
        ts.compact("SG")
        compacted = ts.accounting()
        self.assertLess(compacted["state_total"], acc[39]["state_total"])
        self.assertLess(compacted["deduplication"] + compacted["provenance"],
                        (acc[39]["deduplication"] + acc[39]["provenance"]) / 10)
        self.assertGreater(compacted["compaction_records"], 0)
        self.assertGreater(compacted["sealed"], 0)


class Planner(unittest.TestCase):
    def problem(self, u):
        from ralph.discriminative import CalibrationProblem, DesignEvaluator
        from ralph.integration.discriminative_bench import ANSWER_ALPHA, BUDGET, DELTA, INSTRUMENTS, KIND, REWARDS
        return CalibrationProblem(DesignEvaluator(INSTRUMENTS, KIND, alpha=ANSWER_ALPHA, u_max=u, delta=DELTA),
                                  REWARDS, BUDGET)

    def test_persistent_memo_equals_fresh_plans(self):
        from ralph.decision import plan
        pr = self.problem(3)
        b = pr.start({"CA": 2, "CB": 2, "FS": 2, "FB": 2})
        planner = PersistentPlanner(pr)
        nodes_fresh = nodes_kept = 0
        for ok in (True, False, True, True):
            p, fresh = planner.plan(b), plan(pr, b)
            self.assertEqual((p.value, p.choice, p.root_q, p.terminal_value),
                             (fresh.value, fresh.choice, fresh.root_q, fresh.terminal_value))
            nodes_fresh, nodes_kept = nodes_fresh + fresh.nodes, nodes_kept + p.nodes
            if p.choice is None:
                break
            b = pr.advance(b, p.choice, ok)
        self.assertLess(nodes_kept, nodes_fresh)

    def test_policy_steps_equal_and_exhaustion_is_clean(self):
        from ralph.controller import ExactPolicy
        from ralph.decision import PlanningExhausted, plan
        from ralph.discriminative import run_design_episode
        pr = self.problem(3)
        start = pr.start({"CA": 2, "CB": 2, "FS": 2, "FB": 2})
        pattern = iter([False, True, True, True, True, True])
        a = run_design_episode(pr, ExactPolicy(), start, lambda s: next(pattern))
        pattern = iter([False, True, True, True, True, True])
        b = run_design_episode(pr, PersistentExactPolicy(), start, lambda s: next(pattern))
        self.assertEqual((a.steps, a.final, a.stop), (b.steps, b.final, b.stop))
        planner = PersistentPlanner(pr, max_nodes=10)
        with self.assertRaises(PlanningExhausted):
            planner.plan(start)
        planner._rec.max_nodes = 20000  # every memo entry left behind is a complete exact value
        self.assertEqual(planner.plan(start).value, plan(pr, start).value)


if __name__ == "__main__":
    unittest.main()
