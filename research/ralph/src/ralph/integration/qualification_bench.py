"""R10F bench: independent qualification of the R10 inference procedures on new evidence-level worlds.

R10C varied one failure at a time over one fixed registry of five instruments, so its 20 seeds
measured variation within one generator. R10F varies the experimental world. A world is a
``WorldConfig`` from one of three new generator families. Every configuration is declared in
``WORLDS``, with its split (``development`` or ``held_out``), before the evaluation runs:

* **GA, sensor arrays.** Independent sensors. Varies:
  * the number of sources and readings;
  * the noise distribution: uniform, two-point, contaminated (rare large values) or skewed. An
    honest sensor's noise always has variance at most its declared variance;
  * the declared variances and bias bounds;
  * the number of faults, their magnitude beyond the bound, and whether they collude;
  * misdeclared variance.
* **GB, nuisance chains.** Sensors on calibration chains share a nuisance direction. Varies:
  * whether one chain is off by a common amount beyond its members' bounds (a joint violation);
  * whether the chains are declared, so that F1_cm can name them;
  * whether independent anchors are available, and whether an anchor's declaration is false;
  * correlation of readings within a source that is declared independent.
* **GC, identity and provenance.** Varies:
  * exact re-deliveries and conflicting duplicates;
  * mirror sources that re-publish another source's readings under their own declared label
    (identity collision), one or two at a time, possibly of a faulty source;
  * ambiguous attribution and undeclared sources;
  * missing evidence, at random or selective by value;
  * a retrieval budget that truncates the delivery, and a computation budget (``max_hypotheses``)
    above which a family is refused before any assessment.

**Truth (evaluator only).** The truth of a task is theta, plus each source's realized offset, true
noise variance and correlation, and the origin of every delivered reading. Procedures never read it.
A source *holds* when four things are true of its intake evidence:

* its offset is within its declared bound;
* its noise variance is within its declared variance;
* it withheld no reading by value;
* no two of its readings share a random effect.

Two sources *share errors* when they deliver copies of the same reading, or readings that carry the
same random effect. A hypothesis (a leave-out set S) is *valid* when every kept source holds and no
two kept sources share errors. A family is *in scope* when one of its hypotheses is valid.

**Procedures** are the R9F, R10B and R10C procedures, unchanged, through the R10C intake
(``robust_bench.intake``: exact mirrors merged, a conflicting duplicate blocks the task, undeclared
sources excluded, an ambiguous reading under the envelope of its candidates' declarations):

| procedure | what it does | error budget |
|---|---|---|
| ``no_check`` | all evidence, fixed-time admission | alpha = 1/4 |
| ``check_abstain`` | the R9F pairwise check; abstains on any contradiction | alpha = 1/4 |
| ``naive_intake`` | negative control: every delivered copy counted, then the check | alpha = 1/4 |
| ``resolve_geometry`` | the R10B adjudication and GEOMETRY allocation | alpha − 1/20, test 1/20 |
| ``robust_F1``, ``robust_F2``, ``robust_F1_cm`` | the R10C hull | answer level alpha − 1/20, elimination 1/20 |

F1_cm names every *declared* calibration group that has at least two members present. The robust
procedures run on the R10E path: ``TaskState`` and the scalar specialization. General BunnyNet is the
oracle of every robust assessment. In the decision grid (``run_task``), each robust decision is the
general report's, and the scalar report must equal it (digest), which is the warm check of
``TaskState.verify``. In the isolated end-to-end runs (``run_procedure``), a robust commitment needs
``verify_robust`` (cold).

``oracle_model`` is an evaluator reference, never a procedure. It revokes a minimal set of
violators and answers at alpha.
"""
from __future__ import annotations

import hashlib
import random
import time
import tracemalloc
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
from math import isqrt

from ..bunnynet import Disposition as D, RevokeSource
from ..bunnynet.incremental import TaskState
from ..bunnynet.robust import Hypothesis, ModelFamily, robust_assess, verify_robust
from ..bunnynet.sufficient_state import EvidenceBlock
from .active_bench import FAULT_BINS
from .robust_bench import ALPHA, ANSWER_ALPHA, DELTA, ENVELOPE, _answer, _check_abstain, _fixed, _resolve_geometry, intake
from .tower_active import ASSUMPTIONS, SourceDeclaration, _bunnynet, _reading_id, adjudicate, consistency_edges

NOISES = ("uniform", "two_point", "contaminated", "skewed")
SPLITS = ("development", "held_out")
KINDS = {"robust_F1": "F1", "robust_F2": "F2", "robust_F1_cm": "F1_cm"}
SCOPES = {"F1": "AT_MOST_ONE_SOURCE_VIOLATES_ITS_DECLARATION",
          "F2": "AT_MOST_TWO_SOURCES_VIOLATE_THEIR_DECLARATIONS",
          "F1_cm": "AT_MOST_ONE_SOURCE_VIOLATES_OR_ONLY_ONE_DECLARED_CALIBRATION_GROUP_IS_OFF"}
PROCEDURES = ("no_check", "check_abstain", "naive_intake", "resolve_geometry") + tuple(KINDS)
REFERENCES = ("oracle_model",)
ERROR_BUDGET = {"no_check": (ALPHA, Fraction(0)), "check_abstain": (ALPHA, Fraction(0)),
                "naive_intake": (ALPHA, Fraction(0)), "resolve_geometry": (ANSWER_ALPHA, DELTA)} | {
    p: (ANSWER_ALPHA, DELTA) for p in KINDS}
U_GRID = (2, 3, 4, 6, 9)  # tolerances: the risk-coverage frontier
TIMED_U = (3, 6)  # end-to-end runs of every procedure, timed in isolation
VERDICTS = ("CORRECT", "FALSE_CLAIM", "ABSTAIN")


# --------------------------------------------------------------------------- worlds

@dataclass(frozen=True)
class WorldConfig:
    name: str
    family: str  # GA, GB or GC
    split: str  # development or held_out
    note: str  # what the world varies, in words
    sources: tuple = (4, 6)  # independent sensors per task, inclusive range
    readings: tuple = (1, 3)  # readings per sensor or chain member, inclusive range
    noise: str = "uniform"
    variances: tuple = (1, 4)  # declared variance choices (integers >= 1)
    clean_share: Fraction = Fraction(1, 3)  # share of sensors declared clean (bias bound 0)
    bounds: tuple = (1, 2)  # bias bound choices of bounded sensors
    faults: tuple = (0,)  # choices of the number of offset faults among the independent sensors
    fault_bins: tuple = FAULT_BINS  # magnitude beyond the declared bound
    collusion: bool = False  # the faulty sensors share one offset
    variance_faults: tuple = (0,)  # choices of the number of sensors with misdeclared variance
    variance_factor: int = 16  # their true variance over the declared one (two-point noise)
    chains: tuple = ()  # one (lo, hi) size range per calibration chain
    chain_offset: tuple = (3, 8)  # magnitude of an off chain's common offset
    p_chain_off: Fraction = Fraction(0)  # probability that one chain (chosen uniformly) is off
    chains_declared: bool = True  # the chains are declared calibration groups
    anchors: tuple = (1, 1)  # number of independent anchors when present
    p_anchor: Fraction = Fraction(0)
    p_anchor_fault: Fraction = Fraction(0)  # an anchor's offset leaves its declared bound
    correlated: tuple = (0,)  # choices of the number of sensors whose readings share one random effect
    mirror_count: int = 0  # 1: one mirror, 2: two mirrors of the same original
    p_mirror: Fraction = Fraction(0)
    p_mirror_of_fault: Fraction = Fraction(0)
    p_duplicate: Fraction = Fraction(0)  # each delivered item re-delivered exactly
    p_conflict: Fraction = Fraction(0)  # one item re-delivered with another value
    p_ambiguous: Fraction = Fraction(0)  # one extra reading with ambiguous attribution
    p_undeclared: Fraction = Fraction(0)
    p_missing: Fraction = Fraction(0)  # each reading lost at random
    p_selective: Fraction = Fraction(0)  # one sensor withholds its readings with negative error
    retrieval_budget: int | None = None  # only the first items delivered reach intake
    max_hypotheses: int | None = None  # largest family a robust procedure may assess

    def __post_init__(self):
        if self.family not in ("GA", "GB", "GC") or self.split not in SPLITS or self.noise not in NOISES:
            raise ValueError(f"world {self.name!r}: family, split or noise invalid")
        if min(self.variances) < 1:
            raise ValueError(f"world {self.name!r}: declared variances must be at least 1")

    def canonical(self) -> tuple:
        return tuple((f, str(getattr(self, f))) for f in self.__dataclass_fields__)


F = Fraction
WORLD_LIST = (
    # GA: sensor arrays ------------------------------------------------------------------------
    WorldConfig("GA_dense_uniform", "GA", "development", "6 to 9 sensors, uniform noise, at most one fault",
                sources=(6, 9), readings=(1, 3), noise="uniform", faults=(0, 1)),
    WorldConfig("GA_colluding_three", "GA", "development", "three colluding faults (outside F2)",
                sources=(6, 9), readings=(1, 2), noise="uniform", faults=(3,), collusion=True),
    WorldConfig("GA_wide_two_point", "GA", "held_out",
                "10 to 14 sensors, two-point noise at the declared variance, at most one fault",
                sources=(10, 14), readings=(1, 2), noise="two_point", variances=(1, 2, 4), clean_share=F(1, 4),
                bounds=(1, 2, 3), faults=(0, 1, 1)),
    WorldConfig("GA_small_contaminated", "GA", "held_out",
                "3 to 5 sensors, heavy-tailed noise within the declared variance, small faults near the bound",
                sources=(3, 5), readings=(2, 5), noise="contaminated", clean_share=F(1, 2), faults=(0, 1),
                fault_bins=((1, 2), (3, 5))),
    WorldConfig("GA_two_faults_skewed", "GA", "held_out", "two independent faults (inside F2), skewed noise",
                sources=(6, 10), readings=(1, 3), noise="skewed", faults=(2,)),
    WorldConfig("GA_misdeclared_variance", "GA", "held_out",
                "one sensor's noise variance is 16 times its declaration, no offset faults",
                sources=(4, 7), readings=(2, 4), noise="two_point", variance_faults=(1,)),
    # GB: nuisance chains and calibration ------------------------------------------------------
    WorldConfig("GB_one_chain_anchor", "GB", "development",
                "one declared chain of 3 to 5, off half the time; an anchor half the time",
                sources=(1, 3), readings=(1, 3), chains=((3, 5),), p_chain_off=F(1, 2), p_anchor=F(1, 2)),
    WorldConfig("GB_two_chains", "GB", "held_out",
                "two declared chains of 2 to 4, one off two times in three; one or two anchors, often",
                sources=(0, 2), readings=(1, 3), noise="two_point", chains=((2, 4), (2, 4)), p_chain_off=F(2, 3),
                anchors=(1, 2), p_anchor=F(3, 4)),
    WorldConfig("GB_undeclared_chain", "GB", "held_out",
                "one chain of 3 to 5, off half the time, not declared; an anchor half the time",
                sources=(2, 3), readings=(1, 3), chains=((3, 5),), p_chain_off=F(1, 2), chains_declared=False,
                p_anchor=F(1, 2)),
    WorldConfig("GB_false_calibration", "GB", "held_out",
                "one declared chain, off half the time; an anchor always, its declaration false half the time",
                sources=(1, 2), readings=(1, 3), noise="skewed", chains=((3, 4),), p_chain_off=F(1, 2),
                p_anchor=F(1), p_anchor_fault=F(1, 2)),
    WorldConfig("GB_correlated_within", "GB", "held_out",
                "4 to 7 sensors with 4 to 8 readings; one or two share a random effect while declared independent",
                sources=(4, 7), readings=(4, 8), variances=(4, 9), clean_share=F(1, 2), correlated=(1, 2)),
    # GC: identity and provenance ---------------------------------------------------------------
    WorldConfig("GC_mirror_duplicates", "GC", "development",
                "one mirror half the time, exact re-deliveries, undeclared readings",
                sources=(4, 7), readings=(1, 3), faults=(0, 1), mirror_count=1, p_mirror=F(1, 2),
                p_duplicate=F(3, 10), p_undeclared=F(1, 4)),
    WorldConfig("GC_fan_mirrors", "GC", "held_out",
                "two mirrors of one source, two times in three, often of the faulty one",
                sources=(5, 8), readings=(1, 3), noise="two_point", faults=(0, 1), mirror_count=2,
                p_mirror=F(2, 3), p_mirror_of_fault=F(1, 2), p_duplicate=F(1, 5)),
    WorldConfig("GC_ambiguous_missing", "GC", "held_out",
                "ambiguous attribution, a quarter of the readings missing, conflicting duplicates",
                sources=(4, 8), readings=(1, 4), noise="skewed", faults=(0, 1), p_ambiguous=F(1, 2),
                p_missing=F(1, 4), p_conflict=F(1, 10), p_undeclared=F(1, 4)),
    WorldConfig("GC_selective_budget", "GC", "held_out",
                "selective reporting half the time; the first 10 items only; families above 24 hypotheses refused",
                sources=(5, 9), readings=(2, 4), faults=(0, 1), p_selective=F(1, 2), p_duplicate=F(3, 10),
                retrieval_budget=10, max_hypotheses=24),
)
WORLDS = {w.name: w for w in WORLD_LIST}


@dataclass(frozen=True)
class TowerWorld:
    """A Tower world: the R9F suite generator (``active_bench.make_suite``) with its own knobs, run on a
    real Tower Session through ``Session.select`` only. It varies the alias topology, duplicate (mirror)
    prevalence, fault and conflict rates, and the per-task retrieval budget."""
    name: str
    split: str
    note: str
    select_budget: int
    p_fault: Fraction
    p_alias: Fraction
    p_chain: Fraction
    p_mirror: Fraction
    p_conflict: Fraction

    def __post_init__(self):
        if self.split not in SPLITS or self.select_budget < 1:
            raise ValueError(f"tower world {self.name!r}: split or budget invalid")

    def suite_kwargs(self) -> dict:
        return {"select_budget": self.select_budget, "p_fault": self.p_fault, "p_alias": self.p_alias,
                "p_chain": self.p_chain, "p_mirror": self.p_mirror, "p_conflict": self.p_conflict}


# The R10A suite ran p_fault 35/100, p_alias 2/5, p_chain 1/4, p_mirror 3/10, p_conflict 1/20, budget 4.
TOWER_WORLD_LIST = (
    TowerWorld("TW_alias_heavy", "development", "most entities aliased, alias chains common, budget 4",
               4, F(35, 100), F(85, 100), F(3, 5), F(1, 2), F(1, 20)),
    TowerWorld("TW_fault_conflict", "held_out", "faults two times in three, conflicting copies common, budget 3",
               3, F(65, 100), F(2, 5), F(1, 4), F(2, 5), F(3, 20)),
    TowerWorld("TW_tight_budget", "held_out", "aliases and chains common, two selects per task",
               2, F(35, 100), F(7, 10), F(1, 2), F(3, 10), F(1, 20)),
    TowerWorld("TW_rich_budget", "held_out", "mirrors common, faults rarer, eight selects per task",
               8, F(1, 5), F(1, 2), F(2, 5), F(3, 5), F(1, 50)),
)
TOWER_WORLDS = {w.name: w for w in TOWER_WORLD_LIST}


def tower_suite_seed(world: str, seed: int) -> int:
    """The suite seed of one Tower world and bank seed. Each world draws from its own stream, so no
    draw is shared between worlds of one bank seed (no shared seed effect across worlds)."""
    return int.from_bytes(hashlib.sha256(f"R10F:{world}:{seed}".encode()).digest()[:6], "big")


# --------------------------------------------------------------------------- noise

def noise_sampler(kind: str, variance) -> tuple:
    """(sampler, true variance): zero-mean integer noise with variance at most ``variance`` (>= 1)."""
    v = Fraction(variance)
    if kind == "uniform":
        a = 0
        while Fraction((a + 1) * (a + 2), 3) <= v:
            a += 1
        return (lambda rng: rng.randint(-a, a)), Fraction(a * (a + 1), 3)
    if kind == "two_point":
        a = isqrt(int(v))
        return (lambda rng: rng.choice((-a, a))), Fraction(a * a)
    if kind == "contaminated":  # 0 with probability 15/16, +-L otherwise
        big = isqrt(int(16 * v))
        return (lambda rng: rng.choice((-big, big)) if rng.random() < 1 / 16 else 0), Fraction(big * big, 16)
    if kind == "skewed":  # -1 with probability k / (k + 1), +k otherwise
        k = int(v)
        return (lambda rng: k if rng.random() < 1 / (k + 1) else -1), Fraction(k)
    raise ValueError(f"unknown noise {kind!r}")


# --------------------------------------------------------------------------- tasks

@dataclass(frozen=True)
class SourceTruth:
    offset: int  # the systematic offset of every reading of the source, relative to theta
    variance: Fraction  # the true noise variance of one reading
    selective: bool = False  # readings withheld by the sign of their error
    copies: str = ""  # the source whose readings this mirror re-publishes


@dataclass(frozen=True)
class QualTask:
    world: str
    seed: int
    index: int
    theta: int
    groups: tuple  # declared calibration groups (procedure-visible)
    delivered: tuple  # ((label, index, value), ...) in delivery order, after any retrieval budget
    origins: tuple  # per delivered item: (origin reading, random effect or ""), evaluator only
    tags: tuple
    registry: dict = field(compare=False)  # declared sources (procedure-visible)
    truth: dict = field(compare=False)  # source -> SourceTruth, evaluator only
    ambiguous: str = ""  # the true source of the ambiguous reading, evaluator only


def _names(prefix: str, k: int) -> list:
    return [prefix + chr(65 + i) for i in range(k)]


def make_task(world, seed: int, index: int) -> QualTask:
    """One task of ``world`` (a name or a WorldConfig); deterministic in (world, seed, index)."""
    cfg = WORLDS[world] if isinstance(world, str) else world
    rng = random.Random(f"R10F:{cfg.name}:{seed}:{index}")
    theta = rng.randint(-100, 100)
    registry, truth, samplers, effects, tags = {}, {}, {}, {}, []
    sensors = _names("S", rng.randint(*cfg.sources))
    chains = [_names("KLN"[g], rng.randint(lo, hi)) for g, (lo, hi) in enumerate(cfg.chains)]
    offsets = {}
    for s in sensors + [m for c in chains for m in c]:
        variance = Fraction(rng.choice(cfg.variances))
        bound = None if rng.random() < cfg.clean_share else Fraction(rng.choice(cfg.bounds))
        registry[s] = SourceDeclaration(s, variance, bound, f"R10F {cfg.family} declaration")
        offsets[s] = 0 if bound is None else rng.randint(-int(bound), int(bound))
        samplers[s] = noise_sampler(cfg.noise, variance)
    if chains and rng.random() < cfg.p_chain_off:
        g = rng.randrange(len(chains))
        c = rng.choice((-1, 1)) * rng.randint(*cfg.chain_offset)
        for s in chains[g]:
            offsets[s] += c
        tags.append(("chain_off", g, c))
    groups = tuple(tuple(c) for c in chains if len(c) >= 2) if cfg.chains_declared else ()
    anchors = []
    if rng.random() < cfg.p_anchor:
        anchors = _names("R", rng.randint(*cfg.anchors))
        for s in anchors:
            registry[s] = SourceDeclaration(s, 1, 1, "R10F independent calibration anchor")
            offsets[s] = rng.randint(-1, 1)
            samplers[s] = noise_sampler("uniform", 1)
        if rng.random() < cfg.p_anchor_fault:
            s = rng.choice(anchors)
            offsets[s] = rng.choice((-1, 1)) * rng.randint(3, 8)
            tags.append(("anchor_fault", s))
        tags.append(("anchors", len(anchors)))
    faulty = rng.sample(sensors, min(rng.choice(cfg.faults), len(sensors)))
    if faulty:
        sign, (lo, hi) = rng.choice((-1, 1)), rng.choice(cfg.fault_bins)
        shared = max(registry[s].bias_bound or 0 for s in faulty) + rng.randint(lo, hi)
        for s in faulty:
            if cfg.collusion:
                offsets[s] = sign * int(shared)
            else:
                lo2, hi2 = rng.choice(cfg.fault_bins)
                offsets[s] = rng.choice((-1, 1)) * (int(registry[s].bias_bound or 0) + rng.randint(lo2, hi2))
        tags.append(("faults", tuple(faulty)))
    rest = [s for s in sensors if s not in faulty]
    for s in rng.sample(rest, min(rng.choice(cfg.variance_faults), len(rest))):
        samplers[s] = noise_sampler("two_point", cfg.variance_factor * registry[s].variance)
        tags.append(("variance_fault", s))
    rest = [s for s in rest if registry[s].variance >= 2 and ("variance_fault", s) not in tags]
    for s in rng.sample(rest, min(rng.choice(cfg.correlated), len(rest))):
        half = registry[s].variance / 2
        part, part_var = noise_sampler("uniform", max(half, Fraction(1)))
        if part_var > half:  # keep the marginal variance within the declaration
            continue
        effects[s] = part(rng)  # one draw shared by every reading of s
        samplers[s] = (part, 2 * part_var)
        tags.append(("correlated", s))
    # readings: (label, index, value, origin, effect)
    items, errors = [], {}
    for s in sensors + [m for c in chains for m in c] + anchors:
        count = rng.randint(1, 2) if s in anchors else rng.randint(*cfg.readings)
        for k in range(count):
            e = samplers[s][0](rng) + effects.get(s, 0)
            errors[(s, k)] = e
            items.append([s, k, theta + offsets[s] + e, (s, k), s if s in effects else ""])
    selective = ""
    if rng.random() < cfg.p_selective:
        pool = [s for s in sensors if s not in faulty and sum(1 for it in items if it[0] == s) >= 2]
        if pool:
            selective = rng.choice(pool)
            items = [it for it in items if not (it[0] == selective and errors[(it[0], it[1])] < 0)]
            tags.append(("selective", selective))
    mirror_of = {}
    if cfg.mirror_count and sensors and rng.random() < cfg.p_mirror:
        honest = [s for s in sensors if s not in faulty and s != selective]
        original = (rng.choice(faulty) if faulty and rng.random() < cfg.p_mirror_of_fault
                    else rng.choice(honest) if honest else rng.choice(sensors))
        copied = [it for it in items if it[0] == original]
        for m in _names("M", cfg.mirror_count):  # a mirror re-publishes every reading of the original
            d = registry[original]
            registry[m] = SourceDeclaration(m, d.variance, d.bias_bound, "R10F mirror declaration (its own)")
            mirror_of[m] = original
            items += [[m, it[1], it[2], it[3], it[4]] for it in copied]
        tags.append(("mirrors", original, cfg.mirror_count))
    for s in registry:
        src = mirror_of.get(s, s)
        truth[s] = SourceTruth(offsets[src], samplers[src][1], bool(selective) and src == selective,
                               mirror_of.get(s, ""))
    if cfg.p_missing:
        items = [it for it in items if rng.random() >= cfg.p_missing]
    ambiguous = ""
    if rng.random() < cfg.p_ambiguous and len(sensors) >= 2:
        a, b = rng.sample(sensors, 2)
        ambiguous = a
        e = samplers[a][0](rng) + effects.get(a, 0)
        items.append(["|".join(sorted((a, b))), 0, theta + offsets[a] + e, ("amb", a), a if a in effects else ""])
        tags.append(("ambiguous", a))
    extra = [list(it) for it in items if rng.random() < cfg.p_duplicate]
    if extra:
        tags.append(("duplicates", len(extra)))
    items += extra
    if items and rng.random() < cfg.p_conflict:
        it = list(rng.choice(items))
        it[2] += rng.choice((-1, 1)) * rng.randint(3, 10)
        items.append(it)
        tags.append(("conflict", it[0]))
    if rng.random() < cfg.p_undeclared:
        for k in range(rng.randint(1, 3)):
            items.append(["UA", k, theta + rng.randint(-30, 30), ("UA", k), ""])
        tags.append(("undeclared",))
    rng.shuffle(items)
    if cfg.retrieval_budget is not None and len(items) > cfg.retrieval_budget:
        tags.append(("truncated", len(items) - cfg.retrieval_budget))
        items = items[:cfg.retrieval_budget]
    return QualTask(cfg.name, seed, index, theta, groups, tuple((it[0], it[1], it[2]) for it in items),
                    tuple((it[3], it[4]) for it in items), tuple(tags), registry, truth, ambiguous)


def make_world(world: str, seed: int, n_tasks: int) -> tuple:
    cfg = WORLDS[world]
    return tuple(make_task(cfg, seed, i) for i in range(n_tasks))


# --------------------------------------------------------------------------- truth (evaluator only)

@dataclass(frozen=True)
class IntakeTruth:
    holds: dict  # intake source -> bool
    shared: tuple  # pairs of intake sources whose readings share errors
    violators: tuple  # a minimal set whose revocation leaves only holding, unshared sources

    def valid(self, S) -> bool:
        kept = set(self.holds) - set(S)
        return all(self.holds[s] for s in kept) and not any(set(p) <= kept for p in self.shared)


def intake_truth(task: QualTask, take) -> IntakeTruth:
    """Which intake sources hold their declarations and which share errors; computed from the truth."""
    first = {}
    for (label, idx, _), origin in zip(task.delivered, task.origins):
        first.setdefault((ENVELOPE if "|" in label else label, idx), origin)
    by = {}
    for r in take.readings:
        by.setdefault(r.source, []).append(first[(r.source, r.index)])
    holds = {}
    for s, origins in by.items():
        t = task.truth[task.ambiguous] if s == ENVELOPE else task.truth[s]
        d = take.registry[s]
        effects = [e for _, e in origins if e]
        holds[s] = (abs(t.offset) <= (d.bias_bound or 0) and t.variance <= d.variance and not t.selective
                    and len(effects) == len(set(effects)))
    shared = []
    for a, b in combinations(sorted(by), 2):
        oa, ob = {o for o, _ in by[a]}, {o for o, _ in by[b]}
        ea, eb = {e for _, e in by[a] if e}, {e for _, e in by[b] if e}
        if oa & ob or ea & eb:
            shared.append((a, b))
    violators = {s for s, ok in holds.items() if not ok}
    for a, b in shared:  # revoke the copy (a mirror or the envelope) rather than the original
        if a not in violators and b not in violators:
            ta = task.truth.get(a)
            copy_a = a == ENVELOPE or (ta is not None and ta.copies)
            violators.add(a if copy_a else b)
    return IntakeTruth(holds, tuple(shared), tuple(sorted(violators)))


# --------------------------------------------------------------------------- families

def family_sets(kind: str, sources, groups=()) -> tuple:
    """Leave-out sets of a declared family kind: a function of the delivered design and the declared groups."""
    sources = tuple(sorted(sources))
    sets = [()] + [(s,) for s in sources]
    if kind == "F2":
        sets += list(combinations(sources, 2))
    elif kind == "F1_cm":
        for g in groups:
            members = tuple(s for s in sources if s in g)
            if len(members) >= 2 and members not in sets:
                sets.append(members)
    elif kind != "F1":
        raise ValueError(f"unknown family kind {kind!r}")
    return tuple(sets)


def set_name(S: tuple, kind: str) -> str:
    if not S:
        return "all"
    if kind == "F1_cm" and len(S) >= 2:
        return "-GROUP[" + ",".join(S) + "]"
    return "-" + "-".join(S)


def build_family(state, kind: str, sources, groups=()) -> ModelFamily:
    hyps = []
    for S in family_sets(kind, sources, groups):
        if not S:
            statement = "every declaration holds"
        elif kind == "F1_cm" and len(S) >= 2:
            statement = "this declared calibration group is off by one unknown common amount; the rest hold"
        else:
            statement = " and ".join(S) + " may violate their declarations arbitrarily; the rest hold"
        hyps.append(Hypothesis(set_name(S, kind), tuple(RevokeSource(s) for s in S), statement))
    return ModelFamily(f"R10F:{kind}:{','.join(sorted(sources))}", SCOPES[kind], state.digest(), hyps, DELTA)


# --------------------------------------------------------------------------- procedures

def _row(decision: str, reason: str, lower=None, upper=None, **extra) -> dict:
    return {"decision": decision, "reason": reason, "lower": lower, "upper": upper, **extra}


def _blocks(take) -> tuple:
    return tuple((EvidenceBlock(_reading_id(r), r.source, ((1,),), ((take.registry[r.source].variance,),),
                                (r.value,)), take.registry[r.source].provenance()) for r in take.readings)


def _robust_extra(rep) -> dict:
    return {"consistency": rep.consistency, "hypotheses": len(rep.results), "eliminated": list(rep.eliminated()),
            "surviving": list(rep.surviving()), "tested": [r.name for r in rep.results if r.tested_pairs > 0],
            "pair_tests": sum(r.tested_pairs for r in rep.results), "evaluations": len(rep.results),
            "hull": None if rep.lower is None else [str(rep.lower), str(rep.upper)]}


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


def _count(procedure: str, row: dict, n: int, n_naive: int) -> dict:
    """Internal evaluations and pairwise tests of one decision; the same accounting on every path.

    BunnyNet evaluations: no_check one admission; check_abstain and naive_intake one single-source
    state per source for the pairwise check, plus the admission unless a contradiction stopped them;
    resolve_geometry the per-source states, the GEOMETRY family members and the answer; a robust
    procedure one evaluation per hypothesis. A blocked task and a refused family cost none."""
    if row.get("reason", "").startswith("BLOCKED:") or row.get("reason") == "COMPUTATION_BUDGET":
        return {"evaluations": 0, "pair_tests": 0}
    if procedure == "no_check":
        return {"evaluations": 1, "pair_tests": 0}
    if procedure in ("check_abstain", "naive_intake"):
        k = n if procedure == "check_abstain" else n_naive
        return {"evaluations": k + (row.get("reason") != "CONTRADICTION_DETECTED"), "pair_tests": _pairs(k)}
    if procedure == "resolve_geometry":
        return {"evaluations": n + (n + 1 if n >= 3 else 1) + 1, "pair_tests": _pairs(n)}
    if procedure in KINDS:
        return {"evaluations": row.get("evaluations", 0), "pair_tests": row.get("pair_tests", 0)}
    raise ValueError(f"unknown procedure {procedure!r}")


def run_procedure(procedure: str, task: QualTask, u, max_hypotheses=None) -> dict:
    """One procedure, end to end, from the delivered evidence to its decision at tolerance u. This is the
    path that is timed: intake, state, assessment and, for a commitment, BunnyNet's re-verification."""
    if procedure == "naive_intake":
        naive = intake(task.delivered, task.registry, dedup=False)
        row = _check_abstain(naive, u)
        return row | _count(procedure, row, 0, len(naive.sources))
    take = intake(task.delivered, task.registry)
    if take.blocked:
        return _row("ABSTAIN", "BLOCKED:" + take.blocked, evaluations=0, pair_tests=0)
    readings, registry, sources = take.readings, take.registry, take.sources
    n = len(sources)
    if procedure == "no_check":
        bn = _bunnynet(readings, registry, values=True, block_id=_reading_id)
        row = _answer(bn, _fixed(u, ALPHA))
        row["state_bytes"] = bn.state.representation_bytes()
        return row | _count(procedure, row, n, 0)
    if procedure in ("check_abstain", "resolve_geometry"):
        edges, _ = consistency_edges(readings, registry)
        if procedure == "check_abstain":
            if edges:
                row = _row("ABSTAIN", "CONTRADICTION_DETECTED", edges=len(edges))
                return row | _count(procedure, row, n, 0)
            bn = _bunnynet(readings, registry, values=True, block_id=_reading_id)
            row = _answer(bn, _fixed(u, ALPHA))
            row.update(edges=0, state_bytes=bn.state.representation_bytes())
            return row | _count(procedure, row, n, 0)
        revoked, resolved = adjudicate(edges, sources)
        row = _resolve_geometry(readings, registry, sources, u, revoked, resolved)
        row["edges"] = len(edges)
        return row | _count(procedure, row, n, 0)
    if procedure in KINDS:
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        disposition, obligation = ts.ingest(_blocks(take))
        if disposition is not D.COMMITTED:
            return _row("ABSTAIN", "INGEST_REFUSED:" + disposition.value, evaluations=0, pair_tests=0)
        family = build_family(ts.state, KINDS[procedure], sources, task.groups)
        if max_hypotheses is not None and len(family.hypotheses) > max_hypotheses:
            return _row("ABSTAIN", "COMPUTATION_BUDGET", evaluations=0, pair_tests=0,
                        family_size=len(family.hypotheses), state_bytes=ts.state.representation_bytes())
        rep, method = ts.robust(family, alpha=ANSWER_ALPHA, u_max=u)
        extra = _robust_extra(rep) | {"method": method, "state_bytes": ts.state.representation_bytes(),
                                      "family_bytes": len(family.canonical())}
        if rep.certified:
            bad = verify_robust(rep, ts.state, family, alpha=ANSWER_ALPHA, u_max=u)
            if bad:
                return _row("ABSTAIN", "VERIFY_FAILED", verified=False, **extra)
            return _row("COMMIT", rep.disposition, rep.lower, rep.upper, verified=True, **extra)
        return _row("ABSTAIN", rep.disposition, rep.lower, rep.upper, **extra)
    raise ValueError(f"unknown procedure {procedure!r}")


def oracle_row(task: QualTask, take, it: IntakeTruth, u) -> dict:
    """Evaluator reference: the intake evidence with a minimal set of violators revoked, at alpha."""
    if take.blocked:
        return _row("ABSTAIN", "BLOCKED:" + take.blocked)
    bn = _bunnynet(take.readings, take.registry, values=True, block_id=_reading_id)
    for s in it.violators:
        if bn.apply(RevokeSource(s)).disposition is not D.COMMITTED:
            return _row("ABSTAIN", "REVOCATION_REFUSED")
    return _answer(bn, _fixed(u, ALPHA))


# --------------------------------------------------------------------------- one task

def _timed(procedure: str, task: QualTask, u, max_hypotheses) -> tuple:
    t0 = time.perf_counter_ns()
    row = run_procedure(procedure, task, u, max_hypotheses)
    return row, (time.perf_counter_ns() - t0) / 1e6


def _same(a: dict, b: dict) -> bool:
    return (a["decision"], a.get("lower"), a.get("upper")) == (b["decision"], b.get("lower"), b.get("upper"))


def run_task(task: QualTask, *, timed: bool = True, memory: bool = False) -> dict:
    """Every procedure and the reference at every tolerance of ``U_GRID`` (decisions); with ``timed``,
    each procedure end to end in isolation at ``TIMED_U`` (latency, and parity with the grid); with
    ``memory``, the tracemalloc peak of the isolated run at u_max 3. Procedures never see the truth.

    The grid shares one ``TaskState`` across tolerances, and every robust decision in it comes from the
    general ``robust_assess`` (the oracle), whose report digest must equal the scalar specialization's.
    The isolated runs repeat each decision from the delivered evidence; their decisions must equal the
    grid's."""
    cfg = WORLDS[task.world]
    take = intake(task.delivered, task.registry)
    naive = intake(task.delivered, task.registry, dedup=False)
    n, n_naive = len(take.sources), len(naive.sources)
    rec = {"world": task.world, "seed": task.seed, "index": task.index, "blocked": take.blocked,
           "sources": list(take.sources), "delivered": len(task.delivered), "excluded": len(take.excluded),
           "mirrors_merged": take.mirrors_merged, "tags": [list(map(str, t)) for t in task.tags], "rows": {},
           "mismatches": [], "ms": {}, "peak_kib": {}, "family_size": {}}
    rows = {p: {} for p in PROCEDURES + REFERENCES}
    it = intake_truth(task, take) if not take.blocked else IntakeTruth({}, (), ())
    rec["violators"] = list(it.violators)
    rec["in_scope"] = {k: any(it.valid(S) for S in family_sets(k, take.sources, task.groups))
                       for k in KINDS.values()} if not take.blocked else {k: False for k in KINDS.values()}
    if take.blocked:
        for p in PROCEDURES + REFERENCES:
            rows[p] = {str(u): _row("ABSTAIN", "BLOCKED:" + take.blocked) for u in U_GRID}
        if not naive.blocked:
            rows["naive_intake"] = {str(u): _check_abstain(naive, u) for u in U_GRID}
    else:
        readings, registry, sources = take.readings, take.registry, take.sources
        edges, _ = consistency_edges(readings, registry)
        revoked, resolved = adjudicate(edges, sources)
        rec["edges"] = [list(e) for e in edges]
        rec["adjudication"] = {"revoked": revoked, "resolved": resolved}
        ts = TaskState(1, assumptions=ASSUMPTIONS)
        if ts.ingest(_blocks(take))[0] is not D.COMMITTED:
            rec["mismatches"].append("ingest")
        families = {p: build_family(ts.state, k, sources, task.groups) for p, k in KINDS.items()}
        rec["family_size"] = {p: len(f.hypotheses) for p, f in families.items()}
        gcache: dict = {}
        for u in U_GRID:
            key = str(u)
            rows["no_check"][key] = _answer(_bunnynet(readings, registry, values=True, block_id=_reading_id),
                                            _fixed(u, ALPHA))
            rows["check_abstain"][key] = (_row("ABSTAIN", "CONTRADICTION_DETECTED") if edges else
                                          _answer(_bunnynet(readings, registry, values=True, block_id=_reading_id),
                                                  _fixed(u, ALPHA)))
            rows["naive_intake"][key] = _check_abstain(naive, u)
            rows["resolve_geometry"][key] = _resolve_geometry(readings, registry, sources, u, revoked, resolved)
            for p, fam in families.items():
                if cfg.max_hypotheses is not None and len(fam.hypotheses) > cfg.max_hypotheses:
                    rows[p][key] = _row("ABSTAIN", "COMPUTATION_BUDGET", family_size=len(fam.hypotheses))
                    continue
                rep, method = ts.robust(fam, alpha=ANSWER_ALPHA, u_max=u)
                general = robust_assess(ts.state, fam, alpha=ANSWER_ALPHA, u_max=u, cache=gcache)
                if rep.digest() != general.digest():
                    rec["mismatches"].append(f"robust:{p}:{u}")
                extra = _robust_extra(general) | {"method": method}
                rows[p][key] = (_row("COMMIT", general.disposition, general.lower, general.upper, **extra)
                                if general.certified else
                                _row("ABSTAIN", general.disposition, general.lower, general.upper, **extra))
            rows["oracle_model"][key] = oracle_row(task, take, it, u)
    for p in PROCEDURES:
        for row in rows[p].values():
            row.update(_count(p, row, n, n_naive))
    rec["rows"] = rows
    for p in PROCEDURES:
        for u in TIMED_U if timed else ():
            row, ms = _timed(p, task, u, cfg.max_hypotheses)
            rec["ms"][f"{p}|{u}"] = round(ms, 4)
            grid = rows[p][str(u)]
            if not _same(row, grid) or (row["evaluations"], row["pair_tests"]) != (grid["evaluations"],
                                                                                 grid["pair_tests"]):
                rec["mismatches"].append(f"timed:{p}:{u}")
            for k in ("state_bytes", "family_bytes", "verified"):
                if k in row:
                    grid[k] = row[k]
        if memory:
            tracemalloc.start()
            tracemalloc.reset_peak()
            base, _ = tracemalloc.get_traced_memory()
            run_procedure(p, task, TIMED_U[0], cfg.max_hypotheses)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rec["peak_kib"][p] = round((peak - base) / 1024, 1)
    return score(rec, task, it)


# --------------------------------------------------------------------------- scoring (evaluator only)

def score(rec: dict, task: QualTask, it: IntakeTruth) -> dict:
    theta = Fraction(task.theta)
    faulty = bool(it.violators)
    single = it.violators[0] if len(it.violators) == 1 else None
    for p, by_u in rec["rows"].items():
        for key, row in by_u.items():
            if row["decision"] == "COMMIT":
                lo, hi = Fraction(row["lower"]), Fraction(row["upper"])
                row["verdict"] = "CORRECT" if lo <= theta <= hi else "FALSE_CLAIM"
                row["abs_error"] = float(abs((lo + hi) / 2 - theta))
                row["width"] = float(hi - lo)
            else:
                row["verdict"] = "ABSTAIN"
            if rec["blocked"]:
                continue
            if p == "check_abstain":
                row["detected"] = bool(rec.get("edges"))
            elif p == "resolve_geometry":
                row["detected"] = bool(rec.get("edges"))
                rv = row.get("revoked")
                row["incorrect_revocation"] = rv is not None and rv not in it.violators
                row["localized"] = single is not None and rv == single
            elif p in KINDS:
                kind = KINDS[p]
                sets = family_sets(kind, rec["sources"], task.groups)
                valid = [set_name(S, kind) for S in sets if it.valid(S)]
                eliminated, tested = set(row.get("eliminated", ())), set(row.get("tested", ()))
                row["in_scope"] = bool(valid)
                row["valid"] = len(valid)
                row["valid_eliminated"] = sum(1 for n in valid if n in eliminated)
                row["valid_tested"] = sum(1 for n in valid if n in tested)
                if row["reason"] == "COMPUTATION_BUDGET":
                    continue  # refused before any assessment: nothing detected or localized, nothing missed
                row["detected"] = bool(eliminated) or row.get("consistency") in ("INCONSISTENT", "FAMILY_REFUTED")
                surviving = row.get("surviving")
                row["localized"] = (single is not None and surviving is not None and bool(surviving) and
                                    all(single in n.strip("-").replace("GROUP[", "").replace("]", "").replace(",", "-")
                                        .split("-") for n in surviving))
                if row.get("hull") is not None:
                    row["hull_width"] = float(Fraction(row["hull"][1]) - Fraction(row["hull"][0]))
            if "detected" in row:
                row["false_alarm"] = row["detected"] and not faulty
    rec["faulty"] = faulty
    rec["single_violator"] = single
    return rec


# --------------------------------------------------------------------------- aggregation

def two_stage_bootstrap(cells: dict, *, resamples: int = 2000, seed: int = 0, level=0.95) -> tuple:
    """Mean over worlds of the mean over seeds, with a percentile interval from resampling worlds and
    then seeds within each resampled world. ``cells``: {world: [per-seed value, ...]}. Deterministic.
    The interval reflects variation between worlds (generator effects) and between seeds."""
    worlds = sorted(cells)
    if not worlds:
        return (None, None, None)
    rng = random.Random(seed)

    def mean(xs):
        return sum(xs) / len(xs)

    point = mean([mean(cells[w]) for w in worlds])
    stats = []
    for _ in range(resamples):
        picked = [worlds[rng.randrange(len(worlds))] for _ in worlds]
        stats.append(mean([mean([cells[w][rng.randrange(len(cells[w]))] for _ in cells[w]]) for w in picked]))
    stats.sort()
    lo = stats[int((1 - level) / 2 * resamples)]
    hi = stats[min(resamples - 1, int((1 + level) / 2 * resamples))]
    return (round(point, 6), round(lo, 6), round(hi, 6))


def stratified_bootstrap(cells: dict, *, resamples: int = 2000, seed: int = 0, level=0.95) -> tuple:
    """The same mean, with worlds fixed (strata) and seeds resampled within each world."""
    worlds = sorted(cells)
    if not worlds:
        return (None, None, None)
    rng = random.Random(seed)

    def mean(xs):
        return sum(xs) / len(xs)

    point = mean([mean(cells[w]) for w in worlds])
    stats = sorted(mean([mean([cells[w][rng.randrange(len(cells[w]))] for _ in cells[w]]) for w in worlds])
                   for _ in range(resamples))
    lo = stats[int((1 - level) / 2 * resamples)]
    hi = stats[min(resamples - 1, int((1 + level) / 2 * resamples))]
    return (round(point, 6), round(lo, 6), round(hi, 6))


def utility(row: dict, lam) -> int:
    v = row.get("verdict")
    return 1 if v == "CORRECT" else -lam if v == "FALSE_CLAIM" else 0


__all__ = ["ERROR_BUDGET", "IntakeTruth", "KINDS", "NOISES", "PROCEDURES", "QualTask", "REFERENCES", "SCOPES",
           "SPLITS", "SourceTruth", "TIMED_U", "TOWER_WORLDS", "TOWER_WORLD_LIST", "TowerWorld", "U_GRID", "VERDICTS",
           "WORLDS", "WORLD_LIST", "WorldConfig", "tower_suite_seed",
           "build_family", "family_sets", "intake_truth", "make_task", "make_world", "noise_sampler", "oracle_row",
           "run_procedure", "run_task", "score", "set_name", "stratified_bootstrap", "two_stage_bootstrap", "utility"]
