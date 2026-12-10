"""Provenance-aware systematic-bias bounds, source partitions, merges and revocation.

Raw-space bound. For eta = G_b c with ||c||_inf <= c_max, an estimator w has worst-case
bias  B_prov(w) = c_max ||G_b^T w||_1  (exact rational). G_b is the bias-direction
matrix; it is never the sufficient-state Gram matrix.

Partitions. Partition j keeps its own exact stream state (W_j, c_j, q_j, correlation
groups, optional raw evidence) and the declared perturbation models of its blocks:

* RHO: whitened perturbation with ||Sigma_t^{-1/2} eta_t||_2 <= rho_t per block. Over a
  partition the whitened perturbation has squared norm <= rho_j^2 = sum_t rho_t^2. For
  dictionary coefficients beta of tau_hat = beta^T sum_j c_j the response is at most
  rho_j sqrt(beta^T W_j beta). Stored as rho_j^2 (rational).
* DIRECTIONS: rows s_r of G_b^T Sigma^{-1} D with radii c_r; the response is at most
  sum_r c_r |s_r^T beta| (rational).
* CLEAN: NO_SYSTEMATIC_PERTURBATION declared for the block.

Correlated groups. Inside a jointly re-whitened correlation group g the estimator's
response to a block perturbation eta_t is y_t^T eta_t with y = Sigma_g^{-1} X_g beta (the
block's slice), not D_t^T Sigma_t^{-1} eta_t. Per-block rows computed with the block's own
covariance are therefore valid only while the block is a singleton group. For blocks in
non-singleton groups the terms are recomputed from the retained raw design and joint
covariance: DIRECTIONS gives c_max ||G_b^T y_t||_1, and RHO uses
|y_t^T eta_t| <= rho_t sqrt(y_t^T Sigma_t y_t), combined over the partition by
Cauchy-Schwarz. A whitened per-block bound does not transfer to the joint whitening.

A block with none of these is structurally valid and is retained, but its partition is
UNBOUNDED: any inference that puts weight on it is refused by the epistemic governor.

Merging adds the statistics and rho^2 and concatenates direction rows. Nominal
inference is preserved exactly. The RHO bound for any target can only grow
(Cauchy-Schwarz), and individual revocability of the merged sources is lost unless
their raw evidence is retained. Both losses are reported, never hidden.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from .contracts import BiasModel, NuisanceUncertainty, nonnegative
from .exact import (ZERO, SpecificationError, Vec, canonical, dot, l1, matvec, quad, solve_pd,
                    solve_pd_matrix, transpose)
from .resources import Meter
from .sufficient_state import (EvidenceBlock, StreamState, add_block, joint_system, new_stream,
                               stats_add)


def provenance_bias_bound(w: Vec, bias: BiasModel, meter: Meter | None = None) -> Fraction:
    """B_prov(w) = c_max ||G_b^T w||_1 for the same estimator w used for V and tau_hat."""
    if not isinstance(bias, BiasModel):
        raise SpecificationError("bias", "BiasModel required")
    if len(bias.directions) != len(w):
        raise SpecificationError("bias.directions", "row count must equal the observation count")
    return bias.radius * l1(matvec(transpose(bias.directions), tuple(w), meter))


def worst_case_perturbation(w: Vec, bias: BiasModel, meter: Meter | None = None) -> Vec:
    """eta = G_b c* with c* = c_max sign(G_b^T w); attains B_prov(w) exactly (adversarial control)."""
    s = matvec(transpose(bias.directions), tuple(w), meter)
    c = tuple(bias.radius * (1 if x > 0 else (-1 if x < 0 else 0)) for x in s)
    return matvec(bias.directions, c, meter)


def nuisance_rho_squared(unc: NuisanceUncertainty) -> Fraction:
    """With ||Sigma^{-1/2} Delta_H||_op <= delta and ||beta||_2 <= beta_max, the residual nuisance
    perturbation Sigma^{-1/2} Delta_H beta has Euclidean norm <= delta * beta_max: a RHO bound."""
    return (unc.operator_bound * unc.magnitude_bound) ** 2


@dataclass(frozen=True)
class BlockProvenance:
    bias: BiasModel | None = None
    rho_sq: Fraction | None = None
    clean: bool = False

    def __post_init__(self):
        if self.bias is not None and not isinstance(self.bias, BiasModel):
            raise SpecificationError("provenance.bias", "BiasModel required")
        if self.rho_sq is not None:
            object.__setattr__(self, "rho_sq", nonnegative(self.rho_sq, "provenance.rho_sq"))
        if type(self.clean) is not bool:
            raise SpecificationError("provenance.clean", "bool")
        if self.clean and (self.bias is not None or self.rho_sq is not None):
            raise SpecificationError("provenance", "CLEAN excludes declared perturbations")

    @property
    def bounded(self) -> bool:
        return self.clean or self.bias is not None or self.rho_sq is not None

    def canonical(self) -> str:
        return "Prov" + canonical((self.bias, self.rho_sq, self.clean))


UNBOUNDED = BlockProvenance()


def block_bias_rows(block: EvidenceBlock, bias: BiasModel, meter: Meter | None = None) -> tuple:
    """Rows of G_b^T Sigma^{-1} D for a block, each paired with the declared radius."""
    if len(bias.directions) != block.n:
        raise SpecificationError("bias.directions", "rows must match the block's observations")
    T = solve_pd_matrix(block.covariance, bias.directions, meter)  # Sigma^{-1} G_b (n x r)
    return tuple((matvec(transpose(block.design), col, meter), bias.radius) for col in transpose(T))


@dataclass(frozen=True)
class Partition:
    pid: str
    sources: frozenset
    stream: StreamState
    rho_sq: Fraction | None = None
    block_rows: tuple = ()  # ((block_id, ((s_r, radius), ...)), ...) from each block's own covariance
    clean_blocks: int = 0
    unbounded_blocks: int = 0
    provenance: tuple = ()  # ((block_id, BlockProvenance), ...) for every block, in order

    def canonical(self) -> str:
        return "Partition" + canonical((self.pid, self.sources, self.stream, self.rho_sq, self.block_rows,
                                        self.clean_blocks, self.unbounded_blocks, self.provenance))

    @property
    def stats(self):
        return self.stream.stats

    @property
    def unbounded(self) -> bool:
        return self.unbounded_blocks > 0

    def fully_retained(self) -> bool:
        return self.stream.retained_ids() == self.stream.block_ids()


def new_partition(pid: str, d: int, *, retain_raw: bool = False) -> Partition:
    if not isinstance(pid, str) or not pid:
        raise SpecificationError("partition.pid", "non-empty str")
    return Partition(pid, frozenset(), new_stream(d, retain_raw=retain_raw))


def partition_add(part: Partition, block: EvidenceBlock, prov: BlockProvenance,
                  meter: Meter | None = None) -> Partition:
    """Pure. Raises UnsupportedCorrelation / SpecificationError on invalid evidence."""
    if not isinstance(prov, BlockProvenance):
        raise SpecificationError("provenance", "BlockProvenance required")
    stream = add_block(part.stream, block, meter)
    rows = part.block_rows
    if prov.bias is not None:
        rows = rows + ((block.block_id, block_bias_rows(block, prov.bias, meter)),)
    rho = part.rho_sq
    if prov.rho_sq is not None:
        rho = (rho or ZERO) + prov.rho_sq
    return Partition(part.pid, part.sources | {block.source_id}, stream, rho, rows,
                     part.clean_blocks + int(prov.clean), part.unbounded_blocks + int(not prov.bounded),
                     part.provenance + ((block.block_id, prov),))


def partition_bias_terms(part: Partition, beta: Vec, meter: Meter | None = None):
    """(rational DIRECTIONS bound, squared RHO term, influence) for dictionary coefficients beta.

    influence = beta^T W_j beta; zero means the estimator does not use this partition
    (W_j PSD, so W_j beta = 0 and every block's contribution to beta^T c_j vanishes).
    """
    beta = tuple(beta)
    influence = quad(beta, part.stats.W, meter)
    prov = dict(part.provenance)
    rows = dict(part.block_rows)
    have = {b.block_id: b for b in part.stream.retained}
    rational = ZERO
    rho_x = influence
    for g in part.stream.groups:
        if len(g) == 1:
            for s, radius in rows.get(g[0], ()):
                rational += radius * abs(dot(s, beta, meter))
            continue
        blocks = [have[i] for i in g]  # correlated groups always retain their raw evidence
        X, S, _ = joint_system(blocks, meter)
        Xb = matvec(X, beta, meter)
        y = solve_pd(S, Xb, meter)
        rho_x -= dot(Xb, y, meter)  # remove beta^T W_g beta, replaced by the per-block terms
        offset = 0
        for b in blocks:
            y_t = y[offset:offset + b.n]
            offset += b.n
            rho_x += quad(y_t, b.covariance, meter)
            bias = prov[b.block_id].bias
            if bias is not None:
                rational += bias.radius * l1(matvec(transpose(bias.directions), y_t, meter))
    sq = ZERO if part.rho_sq is None else part.rho_sq * rho_x
    return rational, sq, influence


def revocable_sources(parts) -> frozenset:
    """Sources removable exactly: the sole source of a partition, or replayable from raw evidence."""
    out = set()
    for p in parts:
        if len(p.sources) == 1 or p.fully_retained():
            out |= p.sources
    return frozenset(out)


def merge_partitions(a: Partition, b: Partition, pid: str) -> Partition:
    """Exact merge of statistics. Retained raw blocks are kept (correlation groups need them);
    individual revocability survives only if the merged partition is fully retained."""
    if a.stats.d != b.stats.d:
        raise SpecificationError("merge", "dictionary dimension mismatch")
    if a.sources & b.sources:
        raise SpecificationError("merge", "partitions share a source")
    rho = None if a.rho_sq is None and b.rho_sq is None else (a.rho_sq or ZERO) + (b.rho_sq or ZERO)
    s = a.stream
    t = b.stream
    stream = StreamState(stats_add(s.stats, t.stats), s.groups + t.groups, s.retained + t.retained,
                         s.retain_raw and t.retain_raw)
    return Partition(pid, a.sources | b.sources, stream, rho, a.block_rows + b.block_rows,
                     a.clean_blocks + b.clean_blocks, a.unbounded_blocks + b.unbounded_blocks,
                     a.provenance + b.provenance)


def merge_resolution_certificate(rho_i_sq: Fraction, x_i: Fraction, rho_j_sq: Fraction, x_j: Fraction) -> bool:
    """Exact check of sqrt((rho_i^2+rho_j^2)(x_i+x_j)) >= rho_i sqrt(x_i) + rho_j sqrt(x_j).

    Squaring both (nonnegative) sides reduces it to A >= 2 rho_i rho_j sqrt(x_i x_j) with
    A = rho_i^2 x_j + rho_j^2 x_i, i.e. A >= 0 and A^2 >= 4 rho_i^2 rho_j^2 x_i x_j.
    """
    A = rho_i_sq * x_j + rho_j_sq * x_i
    return A >= 0 and A * A >= 4 * rho_i_sq * rho_j_sq * x_i * x_j


def replay_without_source(part: Partition, source: str, pid: str | None = None,
                          meter: Meter | None = None) -> Partition | None:
    """Exact rebuild of a fully retained partition without one source. None if nothing remains.

    Cross-covariance declarations that point at revoked blocks are dropped: the kept blocks
    are then whitened with their own marginal joint covariance, which is exactly the
    distribution they would have had if the revoked evidence had never been ingested.
    """
    if not part.fully_retained():
        raise SpecificationError("replay", "partition evidence is not fully retained")
    prov = dict(part.provenance)
    keep = [b for b in part.stream.retained if b.source_id != source]
    if not keep:
        return None
    ids = {b.block_id for b in keep}
    out = new_partition(pid or part.pid, part.stats.d, retain_raw=True)
    for b in keep:
        cross = tuple((o, C) for o, C in b.cross_covariance if o in ids)
        if cross != b.cross_covariance:
            b = replace(b, cross_covariance=cross)
        out = partition_add(out, b, prov[b.block_id], meter)
    return out
