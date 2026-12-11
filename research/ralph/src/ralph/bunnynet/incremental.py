"""Incremental inference for one task (R10E): persistent state, leave-one-source-out from partition
statistics, a verification cache with exact keys, a scalar specialization and memory accounting.

``qualification/r10e_cost_profile.py`` measured the costs first. Two costs dominate:

* The state's canonical text, which every digest and every resource check re-serializes. It is
  rebuilt whole for each derived state, each transition and each cache key.
* The model family. ``robust_assess`` derives every hypothesis through the structural governor and
  assesses it from scratch. Its elimination test assesses every partition alone, once per hypothesis.

Everything here is exact, and every result equals what the general path gives (the tests check
digest equality):

* ``CanonicalMemo`` keeps the canonical text of each immutable ``Partition`` object. A state's text
  is assembled from its partitions' texts and equals ``BunnyNetState.canonical()`` character for
  character, so its sha256 is the state digest. The memo holds a reference to every partition it
  has seen, so an object id is never reused while its entry lives. Eviction only costs time.
* ``leave_one_source_out`` derives the state without one source from the partition statistics.
  For the sole source of a partition, the derived state reuses every other partition object as it
  is, and its combined statistics are the total minus that partition (a downdate). It equals the
  structural governor's ``RevokeSource``: the same partitions and epoch + 1, so the same digest. A
  source that shares its partition needs a *qualified rebuild*, an exact replay from retained raw
  evidence through the structural governor. When the raw evidence was not retained (compaction),
  the governor refuses the revocation. The information loss is reported, never approximated. In
  exact rational arithmetic a downdate cannot be numerically unstable. ``float_downdate`` shows the
  float64 case, where it can be: a cancellation test decides when to rebuild by summation.
* ``scalar_robust_assess`` specializes ``robust_assess`` to dictionary dimension 1, the model
  ``identity`` and the target (1,), with families of ``RevokeSource`` hypotheses over sole-source
  partitions, singleton correlation groups, no RHO bounds, and every statistic within a quarter of
  the policy's rational-bit bound. Per hypothesis, it downdates the totals in O(1) per revoked
  source. It reuses BunnyNet's own ``coverage_multiplier`` and ``admit_radius`` for the radius, and
  computes the pairwise test statistics once for each distinct Bonferroni level. Anything outside
  its scope runs the general path and is labelled GENERAL with the reason. General BunnyNet is its
  oracle: ``check=True`` runs both and raises on any difference in the report digest.
* ``VerificationCache`` holds *trusted re-derivations*: robust reports computed by the general path
  on exactly the presented inputs, never by the specialization or a caller. The key is the full
  canonical text of the state (declarations, provenance, representation, resource policy), the
  family (models, targets, delta and the verifier version), the answer level alpha and u_max. The
  sha256 of the key is only an index. A hit also requires the stored key text to be equal, so
  identity is exact, not probabilistic. Verification compares the presented report with the trusted
  re-derivation, as ``verify_robust`` does. A stale report (issued on another state) or a forged one
  differs from it and is rejected, warm or cold. No obligation is skipped: a hit means this
  verifier already re-derived exactly these inputs.
* ``TaskState`` is one task's persistent BunnyNet owner. A batch of several transitions is evaluated
  in full on the pure structural path before anything is committed, so a rejected batch (resource
  exhaustion included) leaves the state unchanged. A single transition needs no pre-check, because
  BunnyNet's propose and commit are atomic. Every transition goes through BunnyNet's own propose and
  commit, with full re-verification.
* ``PersistentPlanner`` keeps the R9D recursion's memo across the steps of one episode. Every value
  is a pure function of the belief key, so each plan equals ``decision.plan`` on that belief.
* ``TaskState.compact`` is source-level compaction. It replaces the blocks of one source with a single
  summary block that carries exactly the same information W, right-hand side c and bias bound, so every
  assessment of the scalar target is unchanged (``compaction_summary``; ``COMPACTION_SCOPE`` says where
  one block can carry a partition exactly, and elsewhere compaction is refused). It runs through
  BunnyNet's own transitions (RevokeSource, AddPartition, AddEvidence), pre-checked as one batch. What
  it gives up is represented, never hidden: a ``CompactionRecord`` lists the lost capabilities
  (block-level revision, per-block provenance, within-source dispersion and, unless the dropped ids
  are kept, deduplication by block id). Without kept ids the source is *sealed*: every further block
  from it is refused, because a re-delivered block could no longer be recognized. Deduplication is
  never made probabilistic.

After every commit the owner keeps the memo, the scalar statistics and the verification cache of the live
state only (``TaskState._retain_live``), so they do not accumulate the superseded states of a stream.

Memory is accounted, not bounded away. ``memory_accounting`` splits the state's canonical bytes into
the statistical core (bounded in the observation count for a fixed dictionary and partition count),
the deduplication, revocation and provenance metadata (which grow with the blocks), and the rest, and
adds the model family, the audit log and the owner's memo, cache and compaction records. They grow
with the evidence, the queries and the beliefs seen. Compaction trades the growing metadata of a
source for an explicit loss. There is no constant-memory claim.
"""
from __future__ import annotations

import hashlib
import sys
from collections import OrderedDict
from dataclasses import dataclass, replace
from fractions import Fraction

from .contracts import INDEPENDENT_BLOCKS, BiasModel, Disposition
from .exact import ONE, ZERO, SpecificationError, canonical, q
from .governor import (AddEvidence, AddPartition, AdmissionQuery, BunnyNet, BunnyNetState, Rejection,
                       RevokeSource, StructuralGovernor)
from .provenance import BlockProvenance, Partition
from .resources import DEFAULT_POLICY, Meter, ResourceExhausted, ResourcePolicy
from .robust import WIDE, HypothesisResult, ModelFamily, RobustReport, robust_assess, verify_robust
from .sufficient_state import EvidenceBlock, UnsupportedCorrelation
from .uncertainty import CoverageSpec, admit_radius, coverage_multiplier
from .verification import VERIFIER_VERSION

D = Disposition
SCALAR_SCOPE = ("d = 1; model identity; target (1,); hypotheses of RevokeSource transitions on sole-source "
                "partitions; singleton correlation groups; no RHO bound; every statistic within a quarter of the "
                "policy's rational-bit bound")
INCREMENTAL_VERSION = "bunnynet-incremental/1"


# --------------------------------------------------------------------------- canonical memo

class CanonicalMemo:
    """Canonical text of immutable partitions, memoized by object; state texts assembled from them."""

    def __init__(self, max_entries: int = 4096):
        if type(max_entries) is not int or max_entries < 1:
            raise SpecificationError("max_entries", "positive int")
        self.max_entries = max_entries
        self._text: OrderedDict = OrderedDict()  # id(partition) -> (partition, text)
        self.hits = self.misses = 0

    def partition_text(self, part: Partition) -> str:
        entry = self._text.get(id(part))
        if entry is not None and entry[0] is part:
            self.hits += 1
            self._text.move_to_end(id(part))
            return entry[1]
        self.misses += 1
        text = part.canonical()
        self._text[id(part)] = (part, text)
        while len(self._text) > self.max_entries:
            self._text.popitem(last=False)
        return text

    def state_text(self, state: BunnyNetState) -> str:
        """Equals ``state.canonical()``: the same encoding, with the partition texts memoized."""
        parts = "(" + ",".join(self.partition_text(p) for p in state.partitions) + ")"
        return ("BunnyNetState(" + canonical(state.d) + "," + parts + "," + canonical(state.models) + "," +
                canonical(state.assumptions) + "," + canonical(state.policy) + "," + canonical(state.epoch) + "," +
                canonical(state.forward_only) + ")")

    def state_digest(self, state: BunnyNetState) -> str:
        return hashlib.sha256(self.state_text(state).encode()).hexdigest()

    def retain(self, partitions) -> int:
        """Keep only the entries of ``partitions`` (by identity); returns how many were dropped. Dropping an
        entry only costs time: the text is serialized again if the partition is presented again."""
        live = {id(p) for p in partitions}
        stale = [k for k in self._text if k not in live]
        for k in stale:
            del self._text[k]
        return len(stale)

    def retained_bytes(self) -> int:
        return sum(len(t) for _, t in self._text.values())

    def __len__(self) -> int:
        return len(self._text)


# --------------------------------------------------------------------------- leave one source out

def leave_one_source_out(state: BunnyNetState, source: str) -> tuple:
    """(derived state, method): the state without ``source``. Raises ``Rejection`` as the structural
    governor would (unknown source, or a shared partition whose raw evidence was not retained)."""
    if not isinstance(state, BunnyNetState):
        raise SpecificationError("state", "BunnyNetState required")
    pid = state.source_partition(source)
    if pid is None:
        raise Rejection(D.REJECTED_STRUCTURAL, f"unknown source {source!r}")
    part = state.partition(pid)
    if part.sources == frozenset({source}):
        others = tuple(p for p in state.partitions if p.pid != pid)
        return replace(state, partitions=others, epoch=state.epoch + 1), "DOWNDATE_SOLE_SOURCE_PARTITION"
    new, _ = StructuralGovernor().apply(state, RevokeSource(source), Meter(state.policy))
    return new, "QUALIFIED_REBUILD_EXACT_REPLAY"


def float_downdate(total: float, part: float, remaining, *, tolerance: float = 1e-9) -> tuple:
    """(value, method) for a float64 scalar downdate total - part with a cancellation qualification.

    The stored total carries rounding error up to about eps (n + 1) (|total| + |part|), with n the
    number of terms that were summed. The subtraction keeps that absolute error, so its relative error
    is that bound over |total - part|. When the bound exceeds ``tolerance`` (or the difference is not
    positive), the downdate is not trusted: the value is rebuilt by summing ``remaining``, the
    nonnegative terms that are left. That sum has no cancellation. This path is a screen for
    monitoring and is never certified. Exact Fractions are its oracle in the tests."""
    remaining = tuple(float(x) for x in remaining)
    eps = sys.float_info.epsilon
    value = float(total) - float(part)
    bound = eps * (len(remaining) + 2) * (abs(float(total)) + abs(float(part)))
    if value > 0 and bound <= tolerance * value:
        return value, "DOWNDATE"
    return float(sum(remaining)), "QUALIFIED_REBUILD_SUM"


# --------------------------------------------------------------------------- scalar specialization

def _bits(x: Fraction) -> int:
    return max(x.numerator.bit_length(), x.denominator.bit_length())


class _ScalarPart:
    __slots__ = ("pid", "source", "W", "c", "R", "unbounded")

    def __init__(self, part: Partition):
        self.pid = part.pid
        self.source = next(iter(part.sources)) if len(part.sources) == 1 else None
        self.W = part.stats.W[0][0]
        self.c = part.stats.c[0]
        self.R = sum((radius * abs(s[0]) for _, rows in part.block_rows for s, radius in rows), ZERO)
        self.unbounded = part.unbounded_blocks > 0


def _scalar_parts(state: BunnyNetState, memo: dict | None) -> tuple:
    """(parts, reason): per-partition scalar statistics, or None and the reason the state is out of scope."""
    if state.d != 1:
        return None, "dimension"
    limit = state.policy.max_rational_bits // 4
    out = []
    for part in state.partitions:
        if any(len(g) != 1 for g in part.stream.groups):
            return None, "correlated group"
        if part.rho_sq is not None:
            return None, "RHO bound"
        if len(part.sources) > 1:
            return None, "shared partition"
        cached = memo.get(id(part)) if memo is not None else None
        if cached is not None and cached[0] is part:
            sp = cached[1]
        else:
            sp = _ScalarPart(part)
            if memo is not None:
                memo[id(part)] = (part, sp)
        if any(_bits(x) > limit for x in (sp.W, sp.c, sp.R)):
            return None, "resource envelope"
        out.append(sp)
    return tuple(out), ""


def _general(base, family, alpha, u_max, reason) -> tuple:
    return robust_assess(base, family, alpha=alpha, u_max=u_max), "GENERAL:" + reason


def scalar_robust_assess(base: BunnyNetState, family: ModelFamily, *, alpha, u_max, memo: CanonicalMemo | None = None,
                         part_memo: dict | None = None, check: bool = False) -> tuple:
    """(report, method). The report equals ``robust_assess(base, family, ...)`` (digest for digest)."""
    report, method = _scalar_robust_assess(base, family, alpha, u_max, memo, part_memo)
    if check and method == "SCALAR_SPECIALIZATION":
        oracle = robust_assess(base, family, alpha=alpha, u_max=u_max)
        if oracle.digest() != report.digest():
            raise AssertionError(f"scalar specialization differs from the general path: {report} != {oracle}")
    return report, method


def _scalar_robust_assess(base, family, alpha, u_max, memo, part_memo) -> tuple:
    try:
        alpha, u_max = q(alpha, "alpha"), q(u_max, "u_max")
    except SpecificationError:
        return _general(base, family, alpha, u_max, "invalid levels")
    if not isinstance(family, ModelFamily) or family.violations() or not isinstance(base, BunnyNetState):
        return _general(base, family, alpha, u_max, "invalid specification")
    if not ZERO < alpha < ONE or alpha + family.delta >= ONE or u_max < 0:
        return _general(base, family, alpha, u_max, "invalid levels")
    if base.digest() != family.base_digest:
        return _general(base, family, alpha, u_max, "stale")
    if base.model("identity") != ((ONE,),):
        return _general(base, family, alpha, u_max, "model")
    for h in family.hypotheses:
        if h.model != "identity" or h.target != (ONE,):
            return _general(base, family, alpha, u_max, "model or target")
        if any(type(t) is not RevokeSource for t in h.transitions):
            return _general(base, family, alpha, u_max, "transition type")
    parts, reason = _scalar_parts(base, part_memo)
    if parts is None:
        return _general(base, family, alpha, u_max, reason)
    by_source = {p.source: p for p in parts}
    for h in family.hypotheses:
        revoked = [t.source for t in h.transitions]
        if len(set(revoked)) != len(revoked) or any(s not in by_source for s in revoked):
            return _general(base, family, alpha, u_max, "derivation")
    memo = memo if memo is not None else CanonicalMemo()
    common = dict(alpha=alpha, delta=family.delta, u_max=u_max, family_digest=family.digest(), base_digest=base.digest())

    total_W = sum((p.W for p in parts), ZERO)
    total_c = sum((p.c for p in parts), ZERO)
    total_R = sum((p.R for p in parts), ZERO)
    unbounded = [p for p in parts if p.unbounded and p.W != 0]
    cov = coverage_multiplier(CoverageSpec("CHEBYSHEV", alpha), base.assumptions)
    test_on = family.delta > 0 and INDEPENDENT_BLOCKS in base.assumptions
    testable = sorted((p for p in parts if p.W > 0 and not p.unbounded), key=lambda p: p.pid)
    single = {p.pid: (p.c / p.W, ONE / p.W, p.R / p.W) for p in testable}
    ratio = {}  # (a, b) -> dev^2 / (V_a + V_b) for pairs with dev > 0; edge iff ratio > k^2
    if test_on:
        for i, a in enumerate(testable):
            ta, va, ba = single[a.pid]
            for b in testable[i + 1:]:
                tb, vb, bb = single[b.pid]
                dev = abs(ta - tb) - ba - bb
                if dev > 0:
                    ratio[(a.pid, b.pid)] = dev * dev / (va + vb)
    edges_at: dict = {}

    def edges_for(k2):
        if k2 not in edges_at:
            edges_at[k2] = tuple(pair for pair, r in ratio.items() if r > k2)
        return edges_at[k2]

    results, keys, tested_any = [], set(), False
    for h in family.hypotheses:
        gone = {by_source[t.source].pid for t in h.transitions}
        kept = tuple(p for p in base.partitions if p.pid not in gone)
        derived = replace(base, partitions=kept, epoch=base.epoch + len(h.transitions))
        sd = memo.state_digest(derived)
        key = (sd, h.model, h.target)
        if key in keys:
            return _general(base, family, alpha, u_max, "identity collision")
        keys.add(key)
        drop = [by_source[t.source] for t in h.transitions]
        W = total_W - sum((p.W for p in drop), ZERO)
        if W == 0:
            status, est, rad, detail = "UNIDENTIFIABLE", None, None, "a in range(G)"
        else:
            lam = ONE / W
            infl = [p.pid for p in unbounded if p.pid not in gone]
            if infl:
                status, est, rad = D.UNCERTIFIED_EVIDENCE.value, None, None
                detail = f"bounded systematic perturbation for influential partition(s) {infl}"
            elif cov.disposition is not D.ADMITTED:
                status, est, rad, detail = cov.disposition.value, None, None, cov.reason
            else:
                bias = lam * (total_R - sum((p.R for p in drop), ZERO))
                variance = lam
                dec = admit_radius(WIDE, bias, (), cov.k_squared, variance, Meter(base.policy))
                if dec.disposition is D.ADMITTED:
                    status, est, rad, detail = "BOUNDED", lam * (total_c - sum((p.c for p in drop), ZERO)), \
                        dec.radius_upper, ""
                else:
                    status, est, rad, detail = dec.disposition.value, None, None, dec.obligation
        eliminated, tested, edges = False, 0, ()
        if test_on:
            pids = [p.pid for p in testable if p.pid not in gone]
            n_pairs = len(pids) * (len(pids) - 1) // 2
            if n_pairs:
                k2 = Fraction(n_pairs) / family.delta
                edges = tuple(e for e in edges_for(k2) if e[0] not in gone and e[1] not in gone)
                eliminated, tested = bool(edges), n_pairs
                tested_any = True
        results.append(HypothesisResult(h.name, sd, status, est, rad, eliminated, tested, edges, detail))
    return _robust_tail(tuple(results), tested_any, family, u_max, common), "SCALAR_SPECIALIZATION"


def _robust_tail(results, tested_any, family, u_max, common) -> RobustReport:
    """The disposition logic of ``robust.robust_assess``, unchanged."""
    alive = [r for r in results if not r.eliminated]
    if not tested_any:
        consistency = "NOT_TESTED"
    elif not alive:
        consistency = "FAMILY_REFUTED"
    else:
        consistency = "INCONSISTENT" if len(alive) < len(results) else "CONSISTENT"
    if not alive:
        return RobustReport("FAMILY_REFUTED", consistency, results=results,
                            detail="every hypothesis was eliminated at level delta", **common)
    if any(r.status == "UNIDENTIFIABLE" for r in alive):
        names = ",".join(r.name for r in alive if r.status == "UNIDENTIFIABLE")
        return RobustReport("UNIDENTIFIABLE", consistency, results=results,
                            detail=f"surviving hypotheses leave the target unidentifiable: {names}", **common)
    if any(r.status != "BOUNDED" for r in alive):
        return RobustReport("UNRESOLVED", consistency, results=results,
                            detail=",".join(f"{r.name}={r.status}" for r in alive if r.status != "BOUNDED"), **common)
    lower = min(r.estimate - r.radius for r in alive)
    upper = max(r.estimate + r.radius for r in alive)
    if (upper - lower) / 2 > u_max:
        return RobustReport("INSUFFICIENT_EVIDENCE", consistency, results=results, lower=lower, upper=upper,
                            detail="hull half-width exceeds u_max", **common)
    claim = (f"ROBUST_HULL_UNDER_DECLARED_FAMILY:{family.name}:miscoverage<=alpha+delta={common['alpha']}+"
             f"{family.delta}:CONDITIONAL_ON_SCOPE[{family.scope}]_AND_THE_SURVIVORS_DECLARATIONS")
    return RobustReport("CERTIFIED_UNDER_BOUNDED_FAMILY", consistency, results=results, lower=lower, upper=upper,
                        claim=claim, **common)


def scalar_single_source_stats(state: BunnyNetState, part_memo: dict | None = None) -> dict | None:
    """{source: (estimate, V, bias bound)} for every sole-source partition that identifies the scalar target
    alone with bounded provenance, from the partition statistics (no rebuild). The same values as
    ``robust.single_partition_stats`` and R9F's per-source rebuilds; None when the state is out of scope."""
    parts, _ = _scalar_parts(state, part_memo)
    if parts is None or state.model("identity") != ((ONE,),):
        return None
    return {p.source: (p.c / p.W, ONE / p.W, p.R / p.W) for p in parts if p.W > 0 and not p.unbounded}


# --------------------------------------------------------------------------- verification cache

class VerificationCache:
    """Trusted re-derivations of robust reports, keyed exactly by everything the re-derivation reads."""

    def __init__(self, memo: CanonicalMemo | None = None, max_entries: int = 256):
        if type(max_entries) is not int or max_entries < 1:
            raise SpecificationError("max_entries", "positive int")
        self.memo = memo if memo is not None else CanonicalMemo()
        self.max_entries = max_entries
        self._entries: OrderedDict = OrderedDict()  # sha256(key) -> (key text, report)
        self.hits = self.misses = 0

    @staticmethod
    def _index(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def key(self, base: BunnyNetState, family: ModelFamily, alpha, u_max) -> str:
        """Length-prefixed, so the concatenation is unambiguous."""
        st, fc = self.memo.state_text(base), family.canonical()
        return (f"R10E-VERIFY;{INCREMENTAL_VERSION};{VERIFIER_VERSION};{len(st)}:{st};{len(fc)}:{fc};"
                f"{canonical(q(alpha, 'alpha'))};{canonical(q(u_max, 'u_max'))}")

    def derive(self, base: BunnyNetState, family: ModelFamily, *, alpha, u_max) -> RobustReport:
        """The general path's report on exactly these inputs, re-derived once and kept."""
        if not isinstance(base, BunnyNetState) or not isinstance(family, ModelFamily):
            return robust_assess(base, family, alpha=alpha, u_max=u_max)
        text = self.key(base, family, alpha, u_max)
        idx = self._index(text)
        entry = self._entries.get(idx)
        if entry is not None and entry[0] == text:
            self.hits += 1
            self._entries.move_to_end(idx)
            return entry[1]
        self.misses += 1
        report = robust_assess(base, family, alpha=alpha, u_max=u_max)
        self._entries[idx] = (text, report)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return report

    def verify(self, report, base: BunnyNetState, family: ModelFamily, *, alpha, u_max) -> tuple:
        """``verify_robust`` with the trusted re-derivation served from the cache when available."""
        if not isinstance(report, RobustReport):
            return ("RobustReport required",)
        again = self.derive(base, family, alpha=alpha, u_max=u_max)
        if again.digest() == report.digest():
            return ()
        return verify_robust(report, base, family, alpha=alpha, u_max=u_max) or ("the report differs on re-derivation",)

    def clear(self) -> None:
        """Drop every entry. Only time is lost: a later verification re-derives."""
        self._entries.clear()

    def retained_bytes(self) -> int:
        return sum(len(k) + len(r.canonical()) for k, r in self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)


# --------------------------------------------------------------------------- persistent task state

# --------------------------------------------------------------------------- source compaction

COMPACTION_SCOPE = ("dictionary dimension 1; a sole-source partition of at least two blocks; independent blocks "
                    "(singleton correlation groups); no raw retention; no RHO bound; no unbounded block; every block "
                    "clean or every block bounded")
CAPABILITIES = {  # what a compaction record's codes mean
    "BLOCK_LEVEL_REVISION": "no block of the source can be removed, revised or re-whitened alone; a correlation "
                            "declared with a compacted block is refused",
    "BLOCK_PROVENANCE_DETAIL": "the per-block bias declarations and justifications are replaced by one aggregate "
                               "bound with the same value for the scalar target",
    "WITHIN_SOURCE_DISPERSION": "the source's observation count and weighted sum of squares leave the state (the "
                                "record keeps them for audit); no current inference reads them",
    "DEDUPLICATION_BY_BLOCK_ID": "the dropped block ids are not kept, so the source is sealed: every further block "
                                 "from it is refused",
    "SOURCE_STATISTICS_EXACT": "W, c and the bias bound of the source are unchanged, so every assessment of the "
                               "scalar target is unchanged",
    "SOURCE_REVOCATION_EXACT": "the source is still the sole source of its partition",
    "DEDUPLICATION_EXACT": "the dropped block ids are kept outside the state and checked on ingest",
}
LOST_ALWAYS = ("BLOCK_LEVEL_REVISION", "BLOCK_PROVENANCE_DETAIL", "WITHIN_SOURCE_DISPERSION")
LOST_SEALED = ("DEDUPLICATION_BY_BLOCK_ID",)
KEPT = ("SOURCE_STATISTICS_EXACT", "SOURCE_REVOCATION_EXACT")
KEPT_IDS = ("DEDUPLICATION_EXACT",)


@dataclass(frozen=True)
class CompactionRecord:
    """What one source compaction kept and what it gave up, explicitly."""
    source: str
    partition: str
    summary_block: str
    blocks: int  # blocks replaced by the summary block
    dropped_ids_digest: str  # sha256 of the sorted dropped block ids: their identity, not a membership test
    partition_digest: str  # sha256 of the partition's canonical text before compaction
    n_obs: int  # the partition's observation count before compaction (the summary counts as one)
    q: Fraction  # the partition's weighted sum of squares before compaction
    keep_ids: bool
    lost: tuple  # capability codes given up (``CAPABILITIES`` explains each)
    kept: tuple  # capability codes kept
    epoch: int  # the owner's epoch after compaction

    def canonical(self) -> str:
        return "CompactionRecord" + canonical((self.source, self.partition, self.summary_block, self.blocks,
                                               self.dropped_ids_digest, self.partition_digest, self.n_obs, self.q,
                                               self.keep_ids, self.lost, self.kept, self.epoch))


def compaction_summary(part: Partition, d: int, summary_id: str) -> tuple:
    """(EvidenceBlock, BlockProvenance) whose contribution to the partition equals the partition's own: the
    same information W, the same right-hand side c and the same bias bound sum(radius |s|). Raises
    ``Rejection`` (UNSUPPORTED_UNCERTIFIED) outside ``COMPACTION_SCOPE``: elsewhere one block cannot carry
    the partition exactly (for d > 1 a sum of |<s, beta>| is not one |<s, beta>|), and nothing is approximated."""
    def refuse(why: str):
        raise Rejection(D.UNSUPPORTED_UNCERTIFIED, f"partition {part.pid!r} cannot be compacted exactly: {why}")

    if d != 1:
        refuse("the dictionary dimension is not 1")
    if len(part.sources) != 1:
        refuse("the partition is shared by several sources")
    groups = part.stream.groups
    if any(len(g) != 1 for g in groups):
        refuse("it holds correlated blocks")
    if part.stream.retain_raw or part.stream.retained:
        refuse("its raw evidence is retained for replay")
    if part.rho_sq is not None:
        refuse("it carries a RHO bound")
    if part.unbounded_blocks:
        refuse("it holds an unbounded block")
    if len(groups) < 2:
        refuse("it holds fewer than two blocks")
    if part.clean_blocks not in (0, len(groups)):
        refuse("it mixes clean and bounded blocks")
    W, c = part.stats.W[0][0], part.stats.c[0]
    if W <= 0:
        refuse("it carries no information")
    source = next(iter(part.sources))
    block = EvidenceBlock(summary_id, source, ((1,),), ((ONE / W,),), (c / W,))
    if part.clean_blocks:
        return block, BlockProvenance(clean=True)
    R = sum((radius * abs(s[0]) for _, rows in part.block_rows for s, radius in rows), ZERO)
    why = f"R10E compaction of {len(groups)} blocks of {source}: the aggregate bound sum(radius * |s|) / W"
    return block, BlockProvenance(bias=BiasModel(((1,),), R / W, why))


# --------------------------------------------------------------------------- memory accounting

def memory_accounting(state: BunnyNetState, *, family: ModelFamily | None = None, audit: tuple = (),
                      extra: dict | None = None) -> dict:
    """Bytes of canonical text by component (section 7.4). Canonical text is the representation the
    digests bind; Python object overhead is not included (the transient tracemalloc peaks show it).

    * statistical_core: each partition's sufficient statistics (W, c, q, n_obs); bounded in the
      observation count for a fixed dictionary and a fixed number of partitions;
    * deduplication: the block ids of each partition's correlation groups (grows with the blocks);
    * revocation: the source sets and the raw evidence retained for exact replay;
    * provenance: per-block bias rows and declarations (grows with the blocks);
    * partition_other: the remainder of each partition's text (pid, counters, RHO, framing);
    * state_other: models, assumptions, policy, epoch and framing;
    * model_family, audit: the family's text and the audit log's outcomes;
    * ``extra``: caller-held structures (memo, cache, compaction records, kept ids), in bytes."""
    core = dedup = revocation = provenance = other = 0
    for p in state.partitions:
        total = len(p.canonical().encode())
        parts = (len(canonical(p.stream.stats).encode()), len(canonical(p.stream.groups).encode()),
                 len(canonical(p.sources).encode()) + len(canonical(p.stream.retained).encode()),
                 len(canonical(p.block_rows).encode()) + len(canonical(p.provenance).encode()))
        core, dedup, revocation, provenance = (core + parts[0], dedup + parts[1], revocation + parts[2],
                                               provenance + parts[3])
        other += total - sum(parts)
    whole = state.representation_bytes()
    out = {"state_total": whole, "statistical_core": core, "deduplication": dedup, "revocation": revocation,
           "provenance": provenance, "partition_other": other,
           "state_other": whole - core - dedup - revocation - provenance - other,
           "model_family": len(family.canonical().encode()) if family is not None else 0,
           "audit": sum(len(canonical(o).encode()) for o in audit)}
    for k, v in (extra or {}).items():
        out[k] = v
    return out


class TaskState:
    """One task's persistent BunnyNet owner, appended to as evidence arrives."""

    def __init__(self, d: int, *, assumptions, policy: ResourcePolicy = DEFAULT_POLICY, memo_entries: int = 4096,
                 cache_entries: int = 256):
        self.bn = BunnyNet(d, assumptions=assumptions, policy=policy)
        self.memo = CanonicalMemo(memo_entries)
        self.cache = VerificationCache(self.memo, cache_entries)
        self.part_memo: dict = {}
        self.ingested = 0
        self.compactions: list = []  # CompactionRecord, in order
        self.sealed: set = set()  # sources whose dropped block ids were not kept
        self.compacted_ids: dict = {}  # source -> frozenset of dropped block ids kept for exact deduplication

    @property
    def state(self) -> BunnyNetState:
        return self.bn.state

    def _compacted(self, block_id: str) -> bool:
        return any(block_id in ids for ids in self.compacted_ids.values())

    def ingest(self, items) -> tuple:
        """Append ((EvidenceBlock, BlockProvenance), ...) atomically: (disposition, obligation). A new
        source (the block's ``source_id``) gets its own partition, named after it. The batch is evaluated
        in full on the pure structural path first, and nothing is committed unless every transition is
        feasible. Blocks of a sealed source, re-deliveries of compacted blocks and correlations declared
        with compacted blocks are refused with the capability that compaction gave up."""
        items = tuple(items)
        pids, new = {p.pid for p in self.state.partitions}, set()
        transitions = []
        for item in items:
            if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], EvidenceBlock) or \
                    not isinstance(item[1], BlockProvenance):
                return D.INVALID_SPECIFICATION, "(EvidenceBlock, BlockProvenance) items required"
            block, prov = item
            source = block.source_id
            if source in self.sealed:
                return D.REJECTED_STRUCTURAL, (f"source {source!r} was sealed by compaction: its block ids were "
                                               "dropped, so a re-delivered block could not be recognized")
            if self._compacted(block.block_id):
                return D.REJECTED_STRUCTURAL, f"duplicate block id {block.block_id!r} (compacted)"
            for other, _ in block.cross_covariance:
                if self._compacted(other):
                    return D.UNSUPPORTED_CORRELATION, (f"declared correlation with compacted block {other!r}: "
                                                       "block-level revision was given up by compaction")
            pid = self.state.source_partition(source)
            if pid is None:
                if source in pids and source not in new:
                    return D.INVALID_SPECIFICATION, f"new source {source!r} collides with an existing partition"
                pid = source
                if pid not in new:
                    transitions.append(AddPartition(pid))
                    new.add(pid)
                    pids.add(pid)
            transitions.append(AddEvidence(pid, block, prov))
        if len(transitions) == 1:  # one transition: BunnyNet's own propose and commit are already atomic
            out = self.bn.apply(transitions[0])
            if out.disposition is D.COMMITTED:
                self.ingested += 1
                self._retain_live()
            return out.disposition, out.obligation
        refused = self._precheck(transitions)
        if refused is not None:
            return refused
        self._commit(transitions)
        self.ingested += len(items)
        return D.COMMITTED, ""

    def _precheck(self, transitions) -> tuple | None:
        """None if every transition is feasible in sequence on the pure structural path, else (disposition,
        obligation) of the first refusal."""
        st, structural = self.state, StructuralGovernor()
        try:
            for t in transitions:
                st = structural.apply(st, t, Meter(st.policy))[0]
        except Rejection as r:
            return r.disposition, r.obligation
        except UnsupportedCorrelation as e:
            return D.UNSUPPORTED_CORRELATION, str(e)
        except ResourceExhausted as e:
            return D.RESOURCE_EXHAUSTED, f"{e.resource} bound {e.limit} (observed {e.observed})"
        except SpecificationError as e:
            return D.INVALID_SPECIFICATION, str(e)
        return None

    def _commit(self, transitions) -> None:
        for t in transitions:
            out = self.bn.apply(t)
            if out.disposition is not D.COMMITTED:  # deterministic re-evaluation: cannot differ from the pre-check
                raise RuntimeError(f"pre-checked transition refused on commit: {out.disposition.value}")
        self._retain_live()

    def _retain_live(self) -> None:
        """After a commit the memo, the scalar statistics and the verification cache keep the live state only.
        A dropped entry belongs to a superseded state: partitions are immutable, a replaced one never returns,
        and every cache key holds the state's epoch, which a commit increases. No reuse is lost."""
        live = self.state.partitions
        self.memo.retain(live)
        ids = {id(p) for p in live}
        for k in [k for k in self.part_memo if k not in ids]:
            del self.part_memo[k]
        self.cache.clear()

    def compact(self, source: str, *, keep_ids: bool = False) -> tuple:
        """(disposition, obligation, record). Replaces the source's blocks with one summary block carrying
        exactly the same statistics (``compaction_summary``), through BunnyNet's own transitions
        (RevokeSource, AddPartition, AddEvidence), pre-checked as one batch, so a refusal mutates nothing.
        The record states what was kept and what was given up. With ``keep_ids`` the dropped block ids
        are kept here and deduplication stays exact; without it the source is sealed."""
        if type(keep_ids) is not bool:
            return D.INVALID_SPECIFICATION, "keep_ids must be a bool", None
        st = self.state
        pid = st.source_partition(source) if isinstance(source, str) else None
        if pid is None:
            return D.REJECTED_STRUCTURAL, f"unknown source {source!r}", None
        part = st.partition(pid)
        summary_id = f"{source}#compact{sum(1 for r in self.compactions if r.source == source)}"
        if summary_id in st.block_ids() or self._compacted(summary_id):
            return D.REJECTED_STRUCTURAL, f"summary block id {summary_id!r} is already in use", None
        try:
            block, prov = compaction_summary(part, st.d, summary_id)
        except Rejection as r:
            return r.disposition, r.obligation, None
        transitions = (RevokeSource(source), AddPartition(pid), AddEvidence(pid, block, prov))
        refused = self._precheck(transitions)
        if refused is not None:
            return refused + (None,)
        self._commit(transitions)
        dropped = tuple(sorted(i for g in part.stream.groups for i in g))
        record = CompactionRecord(source, pid, summary_id, len(dropped),
                                  hashlib.sha256("\n".join(dropped).encode()).hexdigest(),
                                  hashlib.sha256(part.canonical().encode()).hexdigest(), part.stats.n_obs,
                                  part.stats.q, keep_ids, LOST_ALWAYS + (() if keep_ids else LOST_SEALED),
                                  KEPT + (KEPT_IDS if keep_ids else ()), self.state.epoch)
        self.compactions.append(record)
        if keep_ids:
            self.compacted_ids[source] = self.compacted_ids.get(source, frozenset()) | frozenset(dropped)
        else:
            self.sealed.add(source)
        return D.COMMITTED, "", record

    def digest(self) -> str:
        return self.memo.state_digest(self.state)

    def single_source_stats(self) -> dict | None:
        return scalar_single_source_stats(self.state, self.part_memo)

    def robust(self, family: ModelFamily, *, alpha, u_max, check: bool = False) -> tuple:
        """(report, method): the scalar specialization when in scope, else the general path."""
        return scalar_robust_assess(self.state, family, alpha=alpha, u_max=u_max, memo=self.memo,
                                    part_memo=self.part_memo, check=check)

    def verify(self, report, family: ModelFamily, *, alpha, u_max) -> tuple:
        """Re-verification against the general path on the live state (trusted re-derivations are cached)."""
        return self.cache.verify(report, self.state, family, alpha=alpha, u_max=u_max)

    def accounting(self, family: ModelFamily | None = None) -> dict:
        """``memory_accounting`` of the live state with this owner's own structures."""
        extra = {"memo": self.memo.retained_bytes(), "verification_cache": self.cache.retained_bytes(),
                 "compaction_records": sum(len(r.canonical().encode()) for r in self.compactions),
                 "kept_ids": sum(len(canonical(ids).encode()) for ids in self.compacted_ids.values()),
                 "sealed": sum(len(canonical(s).encode()) for s in self.sealed)}
        return memory_accounting(self.state, family=family, audit=self.bn.audit_log(), extra=extra)

    def retained_bytes(self) -> dict:
        state_bytes = len(self.memo.state_text(self.state).encode())
        return {"state_canonical_bytes": state_bytes, "memo_text_bytes": self.memo.retained_bytes(),
                "memo_entries": len(self.memo), "verification_cache_bytes": self.cache.retained_bytes(),
                "verification_cache_entries": len(self.cache), "scalar_part_entries": len(self.part_memo),
                "audit_log_entries": len(self.bn.audit_log()), "retained_raw_blocks": self.state.retained_blocks()}


# --------------------------------------------------------------------------- persistent planner

class PersistentPlanner:
    """``decision.plan`` (full recursion) with one memo kept across calls on one problem."""

    def __init__(self, problem, *, max_nodes: int | None = None, tie_eps=0):
        from ..decision import MAX_NODES, _Recursion  # the shared R9D operator, unchanged
        self.problem = problem
        self._rec = _Recursion(problem, MAX_NODES if max_nodes is None else max_nodes, tie_eps)

    def plan(self, belief):
        from ..decision import Plan
        rec, problem = self._rec, self.problem
        rec.nodes = 0  # the node budget applies to the evaluations of this call
        best, label = problem.terminal(belief)
        terminal_value, choice, root = best, None, []
        for a in problem.actions(belief):
            qa = rec.q(belief, a, None)
            root.append((a, qa))
            if qa > best + rec.tie_eps:
                best, label, choice = qa, problem.label(a), a
        return Plan(best, label, choice, tuple(root), terminal_value, rec.nodes, None)

    def memo_entries(self) -> int:
        return len(self._rec.memo)


class PersistentExactPolicy:
    """The exact policy with a persistent memo: the same choices as ``controller.ExactPolicy``."""
    name = "exact_dp"

    def __init__(self, max_nodes: int | None = None):
        self.max_nodes, self.nodes, self._planner = max_nodes, 0, None

    def choose(self, problem, b):
        if self._planner is None or self._planner.problem is not problem:
            self._planner = PersistentPlanner(problem, max_nodes=self.max_nodes)
        p = self._planner.plan(b)
        self.nodes += p.nodes
        return p.choice

    def __call__(self, problem, b):
        return self.choose(problem, b)


__all__ = ["CAPABILITIES", "COMPACTION_SCOPE", "CanonicalMemo", "CompactionRecord", "INCREMENTAL_VERSION", "PersistentExactPolicy",
           "PersistentPlanner", "SCALAR_SCOPE", "TaskState", "VerificationCache", "compaction_summary",
           "float_downdate", "leave_one_source_out", "memory_accounting", "scalar_robust_assess",
           "scalar_single_source_stats"]
