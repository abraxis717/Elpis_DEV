"""R20N0AA: public-model analytic terminal-READ reduction.

INFERENCE-ONLY: no offline exact VOI teacher, latent truth, training, data writes,
RNG, or filesystem access.  O(number of unread sources) with at most 16 sources.
Frozen 50-param R20N0X heads remain unchanged; no new fitted parameters.
"""
from __future__ import annotations
import math
from n0x_public_residual_policy import choose, _context, FEATURES

EPS = 1e-11
MAX_TOTAL_READS = 4


def one_read_value(scene, state, index):
    """Expected terminal reward minus read cost, using only the public posterior.

    Posterior mean update for a binary latent z with observation reliability p:
      m' = (m + sign*(2*p-1)) / (1 + sign*(2*p-1)*m).
    Impossible outcome branches have exactly zero predictive mass.
    """
    ma, mb, used, _ = _context(scene, state)
    if index in used or index < 0 or index >= len(scene.sources):
        raise ValueError('index must be an unread source')
    s=scene.sources[index]
    if s.role not in ('A','B'):
        raise ValueError('neutral source is not eligible')
    m,other = (ma,mb) if s.role=='A' else (mb,ma)
    q=2.0*s.reliability-1.0
    value=-s.cost
    for sign in (-1,+1):
        den=1.0+sign*q*m
        probability=0.5*den
        if probability<=0:
            continue
        posterior=(m+sign*q)/den
        terminal=max(0.30,abs(posterior*other))
        value+=probability*terminal
    if not math.isfinite(value):
        raise AssertionError('non-finite public value')
    return value


def choose_last_public(scene,state,margin=0.0):
    """Cost-aware one-read Bayes action; None means EXIT.

    A strictly positive improvement is selected with margin=0, and exact ties
    favor EXIT. No offline finite-horizon planner is called.
    """
    if not isinstance(margin,(float,int)) or not math.isfinite(margin) or margin<0:
        raise ValueError('margin must be nonnegative')
    ma,mb,used,stop = _context(scene,state)
    if len(used)<2 or len(used)>=min(scene.max_reads,MAX_TOTAL_READS):
        return None
    best=None;best_value=stop+margin
    for index,source in enumerate(scene.sources):
        if index in used or source.role not in ('A','B'):
            continue
        value=one_read_value(scene,state,index)
        if value>best_value+EPS:
            best,best_value=index,value
    return best


def choose_hybrid(scene,state,frozen_heads,arm='all_last_public_opt'):
    """A/B pair root uses frozen learned 50-param policy unless one read remains.

    budget3_public: replace ONLY budget-three root with analytic final read.
    all_last_public_005: replace any one-read remaining action at +.005 margin.
    all_last_public_opt: replace any one-read remaining action at zero margin.
    legacy: exact frozen 50-param policy.
    """
    if arm not in ('legacy','budget3_public','all_last_public_005','all_last_public_opt'):
        raise ValueError('invalid arm')
    if len(frozen_heads)!=2 or any(len(w)!=FEATURES for w in frozen_heads):
        raise ValueError('frozen head shape mismatch')
    observations=len(state.observations)
    if observations<2 or observations>=min(scene.max_reads,MAX_TOTAL_READS):
        return None
    remaining=min(scene.max_reads,MAX_TOTAL_READS)-observations
    replace=(remaining==1 and (
        arm in ('all_last_public_005','all_last_public_opt') or
        (arm=='budget3_public' and observations==2)))
    if replace:
        return choose_last_public(scene,state,0.005 if arm=='all_last_public_005' else 0.0)
    return choose(scene,state,*frozen_heads)
