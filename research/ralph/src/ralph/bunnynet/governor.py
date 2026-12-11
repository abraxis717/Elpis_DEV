"""BunnyNet: owner of the exact inference state, its two governors and transactional commit.

State ownership. A BunnyNet instance exclusively owns one immutable BunnyNetState. Callers
never mutate it: every change is a typed transition that is proposed (pure), verified and
committed atomically. Either the whole re-derived state is installed or nothing changes.

Structural governor: is the transition well formed, consistent with the declared
assumptions and representable within the declared resources (dictionary dimension,
partitions, models, retained raw blocks, observations, representation bytes, rational
sizes, operations)? Correlated evidence that cannot be re-whitened exactly is refused,
never approximated.

Epistemic governor: may an inference be asserted from the current state? It reports
identifiability (with a nullspace witness when not identifiable), the estimate, its
variance, the effective precision and its scope, every bias term with its partition, the
quantization term, the coverage multiplier with its assumptions, and the exact admission
decision, each separately. Nothing is folded into one confidence number.

Commit. A certificate is accepted only if this instance's verifier sealed it, it is bound
to the live state, and re-running the governors on the live state re-derives exactly the
same record. Failures return a typed disposition and the failed obligation, are logged,
and leave the state unchanged; a stale proposal can be re-proposed against the new state.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property

from .contracts import (BASE_ASSUMPTIONS, BOUNDED_SYSTEMATIC_PERTURBATION, Disposition,
                        FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY, INDEPENDENT_BLOCKS,
                        NO_SYSTEMATIC_PERTURBATION, Outcome, assumptions as validate_assumptions,
                        nonnegative)
from .exact import (ZERO, Mat, SpecificationError, Vec, as_mat, as_vec, canonical, digest, dot,
                    identity, is_zero_vec, matvec, nullspace, solve, zero_vec)
from .provenance import (BlockProvenance, Partition, merge_partitions, new_partition, partition_add,
                         partition_bias_terms, replay_without_source, revocable_sources)
from .resources import DEFAULT_POLICY, Meter, ResourceExhausted, ResourcePolicy
from .revision import assess_revision
from .sufficient_state import (EvidenceBlock, StreamState, SufficientStats, UnsupportedCorrelation,
                               empty_stats, model_projection, stats_add)
from .uncertainty import CoverageSpec, admit_radius, coverage_multiplier
from .verification import VERIFIER_VERSION, Certificate, TrustedVerifier

D = Disposition


# --------------------------------------------------------------------------- state

@dataclass(frozen=True)
class BunnyNetState:
    d: int
    partitions: tuple = ()  # Partition objects, sorted by pid
    models: tuple = ()  # ((name, L), ...) sorted by name; L is d x p
    assumptions: frozenset = frozenset()
    policy: ResourcePolicy = DEFAULT_POLICY
    epoch: int = 0
    forward_only: tuple = ()  # ((first_coordinate, count, epoch), ...)

    def canonical(self) -> str:
        return self._canonical

    @cached_property
    def _canonical(self) -> str:
        return "BunnyNetState" + canonical((self.d, self.partitions, self.models, self.assumptions,
                                            self.policy, self.epoch, self.forward_only))

    def digest(self) -> str:
        return self._digest

    @cached_property
    def _digest(self) -> str:
        return digest(self)

    def partition(self, pid: str) -> Partition | None:
        return next((p for p in self.partitions if p.pid == pid), None)

    def model(self, name: str) -> Mat | None:
        return next((L for n, L in self.models if n == name), None)

    def combined(self) -> SufficientStats:
        out = empty_stats(self.d)
        for p in self.partitions:
            out = stats_add(out, p.stats)
        return out

    def source_partition(self, source: str) -> str | None:
        return next((p.pid for p in self.partitions if source in p.sources), None)

    def block_ids(self) -> frozenset:
        return frozenset(i for p in self.partitions for i in p.stream.block_ids())

    def retained_blocks(self) -> int:
        return sum(len(p.stream.retained) for p in self.partitions)

    def observations(self) -> int:
        return sum(p.stats.n_obs for p in self.partitions)

    def representation_bytes(self) -> int:
        """Bytes of the canonical exact serialization (actual size, not an estimate)."""
        return len(self.canonical().encode())

    def statistical_core_scalars(self) -> int:
        """Scalars in the per-partition statistical core (W, c, q); raw retention excluded."""
        return sum(p.stats.scalar_count() for p in self.partitions)


# --------------------------------------------------------------------------- transitions

@dataclass(frozen=True)
class AddPartition:
    pid: str
    retain_raw: bool = False

    def canonical(self) -> str:
        return "AddPartition" + canonical((self.pid, self.retain_raw))


@dataclass(frozen=True)
class AddEvidence:
    pid: str
    block: EvidenceBlock
    provenance: BlockProvenance

    def canonical(self) -> str:
        return "AddEvidence" + canonical((self.pid, self.block, self.provenance))


@dataclass(frozen=True)
class MergePartitions:
    first: str
    second: str
    pid: str

    def canonical(self) -> str:
        return "MergePartitions" + canonical((self.first, self.second, self.pid))


@dataclass(frozen=True)
class RevokeSource:
    source: str

    def canonical(self) -> str:
        return "RevokeSource" + canonical((self.source,))


@dataclass(frozen=True)
class ReviseModel:
    name: str
    model_map: Mat

    def canonical(self) -> str:
        return "ReviseModel" + canonical((self.name, self.model_map))


@dataclass(frozen=True)
class ExtendDictionary:
    extra: int

    def canonical(self) -> str:
        return "ExtendDictionary" + canonical((self.extra,))


TRANSITIONS = (AddPartition, AddEvidence, MergePartitions, RevokeSource, ReviseModel, ExtendDictionary)


class Rejection(Exception):
    def __init__(self, disposition: Disposition, obligation: str):
        super().__init__(obligation)
        self.disposition = disposition
        self.obligation = obligation


def _provenance_kind(prov: BlockProvenance) -> str:
    if prov.clean:
        return "CLEAN"
    kinds = [k for k, v in (("DIRECTIONS", prov.bias), ("RHO", prov.rho_sq)) if v is not None]
    return "+".join(kinds) if kinds else "UNBOUNDED"


def _pad_rows(M: Mat, extra: int) -> Mat:
    return tuple(tuple(r) + (ZERO,) * extra for r in M)


def _pad_partition(part: Partition, extra: int) -> Partition:
    """Forward-only extension: historical evidence has zero design on the new coordinates."""
    st = part.stream
    d = st.stats.d + extra
    W = tuple(tuple(r) + (ZERO,) * extra for r in st.stats.W) + tuple((ZERO,) * d for _ in range(extra))
    stats = SufficientStats(W, tuple(st.stats.c) + (ZERO,) * extra, st.stats.q, st.stats.n_obs)
    retained = tuple(replace(b, design=_pad_rows(b.design, extra)) for b in st.retained)
    rows = tuple((bid, tuple((tuple(s) + (ZERO,) * extra, r) for s, r in rs)) for bid, rs in part.block_rows)
    return replace(part, stream=StreamState(stats, st.groups, retained, st.retain_raw), block_rows=rows)


# --------------------------------------------------------------------------- structural governor

class StructuralGovernor:
    """Pure transition semantics with structural, assumption and resource obligations."""

    def apply(self, state: BunnyNetState, t, meter: Meter):
        handlers = {AddPartition: self._add_partition, AddEvidence: self._add_evidence,
                    MergePartitions: self._merge, RevokeSource: self._revoke,
                    ReviseModel: self._revise_model, ExtendDictionary: self._extend}
        handler = handlers.get(type(t))
        if handler is None:
            raise Rejection(D.INVALID_SPECIFICATION, f"unknown transition type {type(t).__name__}")
        new, obligations = handler(state, t, meter)
        new = replace(new, partitions=tuple(sorted(new.partitions, key=lambda p: p.pid)),
                      models=tuple(sorted(new.models, key=lambda m: m[0])), epoch=state.epoch + 1)
        obligations = tuple(obligations) + self._check_resources(new, meter)
        return new, obligations

    @staticmethod
    def _check_resources(s: BunnyNetState, meter: Meter) -> tuple:
        pol = s.policy
        for name, limit, observed in (("dimension", pol.max_dimension, s.d),
                                      ("partitions", pol.max_partitions, len(s.partitions)),
                                      ("models", pol.max_models, len(s.models)),
                                      ("retained_blocks", pol.max_retained_blocks, s.retained_blocks()),
                                      ("observations", pol.max_observations, s.observations())):
            if observed > limit:
                raise ResourceExhausted(name, limit, observed)
        size = s.representation_bytes()
        if size > pol.max_representation_bytes:
            raise ResourceExhausted("representation_bytes", pol.max_representation_bytes, size)
        return (("representation_bytes", size), ("retained_blocks", s.retained_blocks()),
                ("statistical_core_scalars", s.statistical_core_scalars()),
                ("max_rational_bits_seen", meter.max_bits_seen))

    def _add_partition(self, s: BunnyNetState, t: AddPartition, meter):
        if type(t.retain_raw) is not bool:
            raise SpecificationError("retain_raw", "bool")
        if s.partition(t.pid) is not None:
            raise Rejection(D.REJECTED_STRUCTURAL, f"partition {t.pid!r} already exists")
        part = new_partition(t.pid, s.d, retain_raw=t.retain_raw)
        return replace(s, partitions=s.partitions + (part,)), (("partition", t.pid), ("retain_raw", t.retain_raw))

    def _add_evidence(self, s: BunnyNetState, t: AddEvidence, meter):
        if not isinstance(t.block, EvidenceBlock) or not isinstance(t.provenance, BlockProvenance):
            raise SpecificationError("evidence", "EvidenceBlock and BlockProvenance required")
        part = s.partition(t.pid)
        if part is None:
            raise Rejection(D.REJECTED_STRUCTURAL, f"unknown partition {t.pid!r}")
        b, prov = t.block, t.provenance
        if b.d != s.d:
            raise SpecificationError("block.design", f"dictionary dimension {b.d} != {s.d}")
        if b.block_id in s.block_ids():
            raise Rejection(D.REJECTED_STRUCTURAL, f"duplicate block id {b.block_id!r}")
        owner = s.source_partition(b.source_id)
        if owner is not None and owner != t.pid:
            raise Rejection(D.REJECTED_STRUCTURAL, f"source {b.source_id!r} is bound to partition {owner!r}")
        if INDEPENDENT_BLOCKS not in s.assumptions:
            raise Rejection(D.UNSUPPORTED_ASSUMPTION,
                            "INDEPENDENT_BLOCKS (undeclared cross-block covariance is zero) must be declared")
        local = part.stream.block_ids()
        for other, _ in b.cross_covariance:
            if other not in local:
                where = "another partition" if other in s.block_ids() else "no ingested block"
                raise Rejection(D.UNSUPPORTED_CORRELATION, f"declared correlation with {other!r} in {where}")
        if prov.clean and NO_SYSTEMATIC_PERTURBATION not in s.assumptions:
            raise Rejection(D.UNSUPPORTED_ASSUMPTION, "CLEAN provenance requires NO_SYSTEMATIC_PERTURBATION")
        if (prov.bias is not None or prov.rho_sq is not None) and BOUNDED_SYSTEMATIC_PERTURBATION not in s.assumptions:
            raise Rejection(D.UNSUPPORTED_ASSUMPTION, "declared bias bounds require BOUNDED_SYSTEMATIC_PERTURBATION")
        try:
            new_part = partition_add(part, b, prov, meter)
        except UnsupportedCorrelation as e:
            raise Rejection(D.UNSUPPORTED_CORRELATION, str(e)) from None
        group = next(g for g in new_part.stream.groups if b.block_id in g)
        update = "ADDITIVE_INDEPENDENT" if len(group) == 1 else "JOINT_REWHITENING:" + ",".join(group)
        parts = tuple(new_part if p.pid == t.pid else p for p in s.partitions)
        return replace(s, partitions=parts), (("partition", t.pid), ("block", b.block_id), ("source", b.source_id),
                                              ("update", update), ("provenance", _provenance_kind(prov)),
                                              ("raw_retained", b.block_id in new_part.stream.retained_ids()))

    def _merge(self, s: BunnyNetState, t: MergePartitions, meter):
        a, b = s.partition(t.first), s.partition(t.second)
        if a is None or b is None or t.first == t.second:
            raise Rejection(D.REJECTED_STRUCTURAL, "merge needs two distinct existing partitions")
        if t.pid not in (t.first, t.second) and s.partition(t.pid) is not None:
            raise Rejection(D.REJECTED_STRUCTURAL, f"partition {t.pid!r} already exists")
        merged = merge_partitions(a, b, t.pid)
        before = revocable_sources((a, b))
        after = revocable_sources((merged,))
        parts = tuple(p for p in s.partitions if p.pid not in (t.first, t.second)) + (merged,)
        return replace(s, partitions=parts), (
            ("merged", (t.first, t.second)), ("partition", t.pid),
            ("revocation_lost", tuple(sorted(before - after))), ("revocation_kept", tuple(sorted(after))),
            ("directions_terms", "UNCHANGED_CONCATENATED"),
            ("rho_resolution", "NONDECREASING_FOR_EVERY_ESTIMATOR_CAUCHY_SCHWARZ"))

    def _revoke(self, s: BunnyNetState, t: RevokeSource, meter):
        pid = s.source_partition(t.source)
        if pid is None:
            raise Rejection(D.REJECTED_STRUCTURAL, f"unknown source {t.source!r}")
        part = s.partition(pid)
        others = tuple(p for p in s.partitions if p.pid != pid)
        if part.sources == frozenset({t.source}):
            return replace(s, partitions=others), (("source", t.source), ("method", "DROP_SOLE_SOURCE_PARTITION"),
                                                   ("partition", pid))
        if not part.fully_retained():
            raise Rejection(D.UNSUPPORTED_UNCERTIFIED,
                            f"source {t.source!r} shares partition {pid!r} without retained raw evidence: "
                            "individual revocability was lost")
        rebuilt = replay_without_source(part, t.source, pid, meter)
        return replace(s, partitions=others + (rebuilt,)), (("source", t.source), ("method", "EXACT_REPLAY"),
                                                             ("partition", pid))

    def _revise_model(self, s: BunnyNetState, t: ReviseModel, meter):
        if not isinstance(t.name, str) or not t.name:
            raise SpecificationError("model.name", "non-empty str")
        L = as_mat(t.model_map, "model_map")
        assessment = assess_revision(dictionary_dim=s.d, new_model_map=L)
        if assessment.disposition is not D.EXACT_REVISION:
            raise Rejection(assessment.disposition, assessment.reason)
        meter.dimension(len(L[0]), "model parameters")
        models = tuple(m for m in s.models if m[0] != t.name) + ((t.name, L),)
        return replace(s, models=models), (("model", t.name), ("revision", assessment.disposition.value),
                                           ("basis", assessment.reason))

    def _extend(self, s: BunnyNetState, t: ExtendDictionary, meter):
        if type(t.extra) is not int or t.extra < 1:
            raise SpecificationError("extra", "positive int")
        if FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY not in s.assumptions:
            raise Rejection(D.UNSUPPORTED_ASSUMPTION,
                            "forward-only extension requires FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY")
        meter.dimension(s.d + t.extra)
        parts = tuple(_pad_partition(p, t.extra) for p in s.partitions)
        # Registered models keep their meaning (zero rows on the new coordinates); the
        # "identity" model denotes the whole dictionary and is extended with it.
        models = tuple((n, identity(s.d + t.extra)) if n == "identity" and L == identity(s.d) else
                       (n, tuple(tuple(r) for r in L) + tuple((ZERO,) * len(L[0]) for _ in range(t.extra)))
                       for n, L in s.models)
        return replace(s, d=s.d + t.extra, partitions=parts, models=models,
                       forward_only=s.forward_only + ((s.d, t.extra, s.epoch + 1),)), (
            ("revision", D.FORWARD_ONLY_EXTENSION.value), ("new_coordinates", (s.d, t.extra)),
            ("history", "CARRIES_NO_INFORMATION_ON_NEW_COORDINATES"))


# --------------------------------------------------------------------------- epistemic governor

@dataclass(frozen=True)
class AdmissionQuery:
    model: str
    target: Vec
    u_max: Fraction
    coverage: CoverageSpec
    quantization_bound: Fraction = ZERO

    def canonical(self) -> str:
        return "AdmissionQuery" + canonical((self.model, tuple(self.target), self.u_max, self.coverage,
                                             self.quantization_bound))


@dataclass(frozen=True)
class AdmissionReport:
    disposition: Disposition
    obligation: str = ""
    identifiability: Disposition | None = None
    witness: Vec | None = None
    estimator: Vec | None = None  # lambda: G lambda = a (model coordinates)
    dictionary_estimator: Vec | None = None  # beta = L lambda; tau_hat = beta^T c
    estimate: Fraction | None = None
    variance: Fraction | None = None
    effective_precision: Fraction | None = None
    precision_scope: str = ""
    bias_rational: Fraction | None = None
    bias_sqrt_terms: tuple = ()
    partition_terms: tuple = ()  # ((pid, rational, rho_sq_term, influence, unbounded), ...)
    quantization_bound: Fraction = ZERO
    coverage_claim: str = ""
    k_squared: Fraction | None = None
    radius_lower: Fraction | None = None
    radius_upper: Fraction | None = None
    method: str = ""
    zero_target: bool = False
    assumptions: tuple = ()
    resources: tuple = ()


PRECISION_SCOPE = ("BLUE_PRECISION_UNDER_DECLARED_MODEL_AND_COVARIANCES; "
                   "the estimator minimizes variance, not the combined radius")


class EpistemicGovernor:
    def assess(self, state: BunnyNetState, query: AdmissionQuery, meter: Meter) -> AdmissionReport:
        base = {"assumptions": tuple(sorted(state.assumptions))}
        try:
            if not isinstance(query, AdmissionQuery):
                raise SpecificationError("query", "AdmissionQuery required")
            L = state.model(query.model)
            if L is None:
                raise SpecificationError("query.model", f"unknown model {query.model!r}")
            a = as_vec(query.target, "query.target", length=len(L[0]))
            u_max = nonnegative(query.u_max, "query.u_max")
            bq = nonnegative(query.quantization_bound, "query.quantization_bound")
            spec = query.coverage
            if isinstance(spec, CoverageSpec) and spec.monitoring == "FINITE_FAMILY":
                # R10B: the query and the live state must be the contract's, before anything is computed
                bad = spec.family.binding_violations(spec.member, state_digest=state.digest(),
                                                     assumptions=state.assumptions, model=query.model, target=a,
                                                     u_max=u_max, verifier_version=VERIFIER_VERSION)
                if bad:
                    stale = any("live state" in b for b in bad)
                    return AdmissionReport(D.REJECTED_STALE if stale else D.INVALID_SPECIFICATION,
                                           "family binding: " + "; ".join(bad), **base)
            G, h, _ = model_projection(state.combined(), L, meter)
            if is_zero_vec(a):
                # tau = 0 for every theta: the zero estimator is exact (V = 0, no bias, no coverage needed).
                ok = bq <= u_max
                return AdmissionReport(D.ADMITTED if ok else D.NOT_ADMITTED, "" if ok else "B_quant <= u_max",
                                       identifiability=D.IDENTIFIABLE_CERTIFIED, estimator=zero_vec(len(a)),
                                       dictionary_estimator=zero_vec(state.d), estimate=ZERO, variance=ZERO,
                                       effective_precision=None,
                                       precision_scope="ZERO_VARIANCE: effective precision undefined (infinite)",
                                       bias_rational=ZERO, quantization_bound=bq, coverage_claim="ZERO_TARGET_EXACT",
                                       radius_lower=bq, radius_upper=bq, method="ZERO_TARGET", zero_target=True,
                                       resources=tuple(meter.report().items()), **base)
            lam = solve(G, a, meter)
            if lam is None:
                witness = next(v for v in nullspace(G, meter) if dot(a, v, meter) != 0)
                return AdmissionReport(D.NONIDENTIFIABLE_CERTIFIED, "a in range(G)", D.NONIDENTIFIABLE_CERTIFIED,
                                       witness, resources=tuple(meter.report().items()), **base)
            beta = matvec(L, lam, meter)
            estimate = dot(lam, h, meter)
            V = dot(lam, a, meter)
            terms, rational, sqrt_terms = [], bq, []
            for part in state.partitions:
                r, sq, influence = partition_bias_terms(part, beta, meter)
                terms.append((part.pid, r, sq, influence, part.unbounded))
                rational += r
                if sq:
                    sqrt_terms.append(sq)
            common = dict(identifiability=D.IDENTIFIABLE_CERTIFIED, estimator=lam, dictionary_estimator=beta,
                          estimate=estimate, variance=V, effective_precision=(1 / V) if V else None,
                          precision_scope=PRECISION_SCOPE,
                          bias_rational=rational - bq, bias_sqrt_terms=tuple(sqrt_terms), partition_terms=tuple(terms),
                          quantization_bound=bq, **base)
            influential_unbounded = [pid for pid, _, _, infl, unb in terms if unb and infl != 0]
            if influential_unbounded:
                return AdmissionReport(D.UNCERTIFIED_EVIDENCE,
                                       f"bounded systematic perturbation for influential partition(s) {influential_unbounded}",
                                       resources=tuple(meter.report().items()), **common)
            cov = coverage_multiplier(query.coverage, state.assumptions)
            if cov.disposition is not D.ADMITTED:
                return AdmissionReport(cov.disposition, cov.reason, resources=tuple(meter.report().items()), **common)
            if cov.k_squared == 0 and V != 0:  # R10B: only FINITE_FAMILY zero allowances reach here
                return AdmissionReport(D.NOT_ADMITTED, "a zero allowance admits only a zero-variance estimator",
                                       coverage_claim=cov.claim, k_squared=cov.k_squared,
                                       resources=tuple(meter.report().items()), **common)
            dec = admit_radius(u_max, rational, tuple(sqrt_terms), cov.k_squared, V, meter)
            return AdmissionReport(dec.disposition, dec.obligation, coverage_claim=cov.claim, k_squared=cov.k_squared,
                                   radius_lower=dec.radius_lower, radius_upper=dec.radius_upper, method=dec.method,
                                   resources=tuple(meter.report().items()), **common)
        except ResourceExhausted as e:
            return AdmissionReport(D.RESOURCE_EXHAUSTED, f"{e.resource} bound {e.limit} (observed {e.observed})", **base)
        except SpecificationError as e:
            return AdmissionReport(D.INVALID_SPECIFICATION, str(e), **base)


# --------------------------------------------------------------------------- owner

@dataclass(frozen=True)
class Proposal:
    transition: object
    outcome: Outcome
    certificate: Certificate | None = None
    preview: BunnyNetState | None = None  # informational; commit re-derives and never installs this object


class BunnyNet:
    """Owner of one exact inference state. All mutation goes through propose/commit."""

    def __init__(self, d: int, *, assumptions=BASE_ASSUMPTIONS, policy: ResourcePolicy = DEFAULT_POLICY,
                 identity_model: bool = True, log_limit: int = 256):
        if type(d) is not int or d < 1:
            raise SpecificationError("d", "positive int")
        if not isinstance(policy, ResourcePolicy):
            raise SpecificationError("policy", "ResourcePolicy required")
        if d > policy.max_dimension:
            raise ResourceExhausted("dimension", policy.max_dimension, d)
        models = (("identity", identity(d)),) if identity_model else ()
        self._state = BunnyNetState(d, (), models, validate_assumptions(*assumptions), policy, 0, ())
        self._verifier = TrustedVerifier()
        self._structural = StructuralGovernor()
        self._epistemic = EpistemicGovernor()
        self._log: list = []
        self._log_limit = log_limit

    @property
    def state(self) -> BunnyNetState:
        return self._state

    @property
    def verifier_version(self) -> str:
        return self._verifier.version

    def audit_log(self) -> tuple:
        return tuple(self._log)

    def _record(self, outcome: Outcome, kind: str) -> Outcome:
        self._log.append((self._state.epoch, kind, outcome.disposition.value, outcome.obligation))
        del self._log[:-self._log_limit]
        return outcome

    # ---- transitions

    def _evaluate(self, prior: BunnyNetState, transition):
        meter = Meter(prior.policy)
        try:
            new, obligations = self._structural.apply(prior, transition, meter)
        except Rejection as r:
            return r.disposition, r.obligation, None, ()
        except UnsupportedCorrelation as e:
            return D.UNSUPPORTED_CORRELATION, str(e), None, ()
        except ResourceExhausted as e:
            return D.RESOURCE_EXHAUSTED, f"{e.resource} bound {e.limit} (observed {e.observed})", None, ()
        except SpecificationError as e:
            return D.INVALID_SPECIFICATION, str(e), None, ()
        return D.FEASIBLE_CERTIFIED, "", new, obligations

    @staticmethod
    def _transition_fields(prior: BunnyNetState, new: BunnyNetState, transition, obligations) -> dict:
        return dict(kind="TRANSITION:" + type(transition).__name__, disposition=D.FEASIBLE_CERTIFIED,
                    prior_digest=prior.digest(), proposed_digest=new.digest(), subject_digest=digest(transition),
                    estimator_digest="", provenance_digest=digest(tuple((p.pid, p.provenance) for p in new.partitions)),
                    assumptions=tuple(sorted(prior.assumptions)), policy_digest=prior.policy.digest(),
                    obligations=tuple(obligations))

    def propose(self, transition) -> Proposal:
        prior = self._state
        disposition, obligation, new, obligations = self._evaluate(prior, transition)
        if disposition is not D.FEASIBLE_CERTIFIED:
            return Proposal(transition, Outcome(disposition, obligation, (("prior", prior.digest()),)))
        cert = self._verifier.issue(**self._transition_fields(prior, new, transition, obligations))
        return Proposal(transition, Outcome(D.FEASIBLE_CERTIFIED, "", tuple(obligations)), cert, new)

    def commit(self, proposal: Proposal) -> Outcome:
        kind = "COMMIT"
        if not isinstance(proposal, Proposal):
            return self._record(Outcome(D.REJECTED_CERTIFICATE, "a Proposal from propose() is required"), kind)
        prior = self._state
        cert = proposal.certificate
        if cert is None:
            return self._record(Outcome(proposal.outcome.disposition if not proposal.outcome.ok else D.REJECTED_CERTIFICATE,
                                        proposal.outcome.obligation or "no certificate"), kind)
        if not self._verifier.authentic(cert):
            return self._record(Outcome(D.REJECTED_CERTIFICATE, "certificate was not issued by this verifier"), kind)
        if cert.prior_digest != prior.digest():
            return self._record(Outcome(D.REJECTED_STALE, "certificate is bound to a different prior state",
                                        (("live", prior.digest()), ("bound", cert.prior_digest))), kind)
        disposition, obligation, new, obligations = self._evaluate(prior, proposal.transition)
        if disposition is not D.FEASIBLE_CERTIFIED:
            return self._record(Outcome(disposition, obligation), kind)
        mismatch = TrustedVerifier.mismatched(cert, self._transition_fields(prior, new, proposal.transition, obligations))
        if mismatch:
            return self._record(Outcome(D.REJECTED_CERTIFICATE, "re-verification differs in " + ",".join(mismatch)), kind)
        self._state = new  # the only mutation: one reference swap to the re-derived state
        return self._record(Outcome(D.COMMITTED, "", (("prior", prior.digest()), ("state", new.digest()),
                                                       ("epoch", new.epoch))), kind)

    def apply(self, transition) -> Outcome:
        """propose + commit in one call (still fully re-verified)."""
        proposal = self.propose(transition)
        if proposal.certificate is None:
            return self._record(proposal.outcome, "COMMIT")
        return self.commit(proposal)

    # ---- inference admission

    @staticmethod
    def _admission_fields(state: BunnyNetState, query: AdmissionQuery, rep: AdmissionReport) -> dict:
        obligations = (("estimate", rep.estimate), ("variance", rep.variance), ("bias_rational", rep.bias_rational),
                       ("bias_sqrt_terms", rep.bias_sqrt_terms), ("quantization", rep.quantization_bound),
                       ("k_squared", rep.k_squared), ("coverage_claim", rep.coverage_claim),
                       ("radius_upper", rep.radius_upper), ("u_max", Fraction(query.u_max)), ("method", rep.method))
        return dict(kind="ADMISSION", disposition=rep.disposition, prior_digest=state.digest(),
                    proposed_digest=state.digest(), subject_digest=digest(query),
                    estimator_digest=digest((rep.estimator, rep.dictionary_estimator)),
                    provenance_digest=digest(rep.partition_terms), assumptions=rep.assumptions,
                    policy_digest=state.policy.digest(), obligations=obligations)

    def assess(self, query: AdmissionQuery) -> AdmissionReport:
        return self._epistemic.assess(self._state, query, Meter(self._state.policy))

    def admit(self, query: AdmissionQuery):
        """(report, certificate). A certificate is issued only for an ADMITTED inference."""
        rep = self.assess(query)
        if rep.disposition is not D.ADMITTED:
            return rep, None
        return rep, self._verifier.issue(**self._admission_fields(self._state, query, rep))

    def commit_answer(self, query: AdmissionQuery, certificate) -> Outcome:
        """Commit to an answer only if the admission re-verifies on the live state."""
        kind = "ANSWER"
        state = self._state
        if not self._verifier.authentic(certificate):
            return self._record(Outcome(D.REJECTED_CERTIFICATE, "certificate was not issued by this verifier"), kind)
        if certificate.kind != "ADMISSION":
            return self._record(Outcome(D.REJECTED_CERTIFICATE, "not an admission certificate"), kind)
        if certificate.prior_digest != state.digest():
            return self._record(Outcome(D.REJECTED_STALE, "admission is bound to a different state"), kind)
        rep = self.assess(query)
        if rep.disposition is not D.ADMITTED:
            return self._record(Outcome(rep.disposition, rep.obligation), kind)
        mismatch = TrustedVerifier.mismatched(certificate, self._admission_fields(state, query, rep))
        if mismatch:
            return self._record(Outcome(D.REJECTED_CERTIFICATE, "re-verification differs in " + ",".join(mismatch)), kind)
        return self._record(Outcome(D.COMMITTED, "", (("estimate", rep.estimate), ("radius_upper", rep.radius_upper),
                                                       ("state", state.digest()))), kind)
