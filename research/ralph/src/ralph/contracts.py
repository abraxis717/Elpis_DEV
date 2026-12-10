"""RALPH controller contracts (R9D): actions, rewards, episode records and claim scopes.

RALPH is a bounded deliberative controller. It may ACQUIRE evidence, REVISE the inference
state through a typed BunnyNet transition, CONTINUE (yield without acting, for example to a
host that is still producing evidence), COMMIT to an answer, or ABSTAIN.

Hard epistemic constraint: COMMIT exists only as the result of BunnyNet's own answer
commitment (``BunnyNet.admit`` followed by ``BunnyNet.commit_answer`` returning COMMITTED on
the live state). There is no reward entry, action or code path for an unsupported
commitment; a controller that cannot obtain admission abstains.

Values are exact Fractions under the declared rewards, costs and action-outcome model. They
are model-relative: if the declared outcome model is not calibrated, they are not empirical
values, and no optimality claim beyond the declared model is made.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .bunnynet.exact import SpecificationError, q


class Act(str, Enum):
    ACQUIRE = "ACQUIRE"
    REVISE = "REVISE"
    CONTINUE = "CONTINUE"
    COMMIT = "COMMIT"
    ABSTAIN = "ABSTAIN"


VALUE_SCOPE = "EXACT_UNDER_DECLARED_REWARDS_COSTS_AND_OUTCOME_MODEL"
INFORMATION_SCOPE = ("INFORMATION_GAIN_UNDER_DECLARED_GAUSSIAN_PRIOR: a heuristic baseline criterion; "
                     "entropy reduction is not task value and no optimal-EIG claim is made")
DESIGN_DETERMINED_SCOPE = ("DESIGN_DETERMINED: planning used identifiability, variance, bias terms and admission, "
                           "which under the declared linear model with known covariances depend only on designs, "
                           "covariances and provenance; observed values were read once, at commitment; "
                           "acquisition failures are assumed independent of the observation noise")


@dataclass(frozen=True)
class TerminalRewards:
    """Rewards of the two terminal actions. There is deliberately no unsupported-commitment entry."""

    commit: Fraction
    abstain: Fraction

    def __post_init__(self):
        object.__setattr__(self, "commit", q(self.commit, "rewards.commit"))
        object.__setattr__(self, "abstain", q(self.abstain, "rewards.abstain"))
        if self.commit <= self.abstain:
            raise SpecificationError("rewards", "commit reward must exceed abstain reward, or nothing is worth admitting")


@dataclass(frozen=True)
class Step:
    act: Act
    candidate: str | None
    cost: Fraction
    disposition: str  # BunnyNet outcome of the step (COMMITTED, REJECTED_*, ...) or ACQUISITION_FAILED
    detail: tuple = ()


@dataclass(frozen=True)
class Episode:
    policy: str
    steps: tuple
    final: Act  # COMMIT or ABSTAIN
    reason: str  # the disposition that decided the final act
    total_cost: Fraction
    reward: Fraction
    estimate: Fraction | None
    radius_upper: Fraction | None
    data_looks: int
    coverage_claim: str
    planning_nodes: int
    resource_limited: bool  # some planning branch was cut by a resource bound

    @property
    def net(self) -> Fraction:
        return self.reward - self.total_cost

    def acquired(self) -> tuple:
        return tuple(s.candidate for s in self.steps if s.act is Act.ACQUIRE and s.disposition == "COMMITTED")
