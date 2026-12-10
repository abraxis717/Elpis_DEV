"""R20N0Z public-only inference seam: horizon-aware post-pair READ/EXIT.

The historical 50-parameter two-head controller is untouched. If exactly one
read remains *at two observations*, this seam can reuse the last-read head or
use a newly fitted 25-param last-read head. Zero exact-teacher imports here.
"""
from __future__ import annotations
from n0x_public_residual_policy import choose, _context, FEATURES


def choose_horizon(scene, state, historical_heads, arm='trained_final', final_head=None):
    if arm not in ('legacy','reuse_last','trained_final'):
        raise ValueError('unknown frozen arm')
    if len(historical_heads)!=2 or any(len(w)!=FEATURES for w in historical_heads):
        raise ValueError('historical head shape')
    if len(state.observations)<2 or len(state.observations)>=min(scene.max_reads,4):
        return None
    remaining=min(scene.max_reads,4)-len(state.observations)
    # Policy invariant for all four-read branches and for the legacy arm.
    if arm=='legacy' or remaining!=1 or len(state.observations)!=2:
        return choose(scene,state,*historical_heads)
    # Absolute posterior certainty: a further positive-cost READ is dominated.
    if _context(scene,state)[-1]>=1.0-1e-12:
        return None
    if arm=='reuse_last':
        w=historical_heads[1]
    else:
        if final_head is None or len(final_head)!=FEATURES:
            raise ValueError('missing 25-parameter last-read head')
        w=final_head
    return choose(scene,state,w,historical_heads[1])
