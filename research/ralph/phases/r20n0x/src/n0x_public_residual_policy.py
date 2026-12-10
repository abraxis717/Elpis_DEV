"""R20N0X inference boundary: public-only linear residual read scorer.

No teacher, ExactVOI, target/latent Y, RNG, runtime learning or filesystem access.
This synthetic component is not an authentic native RALPH integration.
"""
from __future__ import annotations
import math

MARGIN=0.005
FEATURES=25
UNKNOWN=0.30


def _role_mean(scene,state,role):
    logodds=0.0
    hard=0
    for index,sign in state.observations:
        s=scene.sources[index]
        if s.role!=role: continue
        if s.reliability==1.0:
            if hard and hard!=sign: raise ValueError('impossible perfect observations')
            hard=sign
        elif not hard:
            logodds+=sign*math.log(s.reliability/(1.0-s.reliability))
    return float(hard) if hard else math.tanh(logodds/2.0)


def _context(scene,state):
    ma=_role_mean(scene,state,'A')
    mb=_role_mean(scene,state,'B')
    used={i for i,_ in state.observations}
    seen={scene.sources[i].role for i in used}
    terminal=max(UNKNOWN,abs(ma*mb)) if 'A' in seen and 'B' in seen else UNKNOWN
    return ma,mb,used,terminal


def _features(scene,state,index,ctx=None):
    if ctx is None:ctx=_context(scene,state)
    ma,mb,used,stop=ctx
    s=scene.sources[index]
    if s.role not in ('A','B') or index in used:raise ValueError('not an unread informative source')
    own=abs(ma) if s.role=='A' else abs(mb)
    other=abs(mb) if s.role=='A' else abs(ma)
    q=2*s.reliability-1
    own_u=1-own*own
    remain=[scene.sources[i] for i in range(len(scene.sources)) if i not in used and i!=index]
    same_avail=max((2*x.reliability-1 for x in remain if x.role==s.role),default=0.)
    other_avail=max((2*x.reliability-1 for x in remain if x.role!=s.role and x.role in ('A','B')),default=0.)
    n_same=sum(x.role==s.role for x in remain)
    n_other=sum(x.role!=s.role and x.role in ('A','B') for x in remain)
    gap=max(0.,UNKNOWN-own*other)
    is_a=float(s.role=='A')
    cost=s.cost
    # Bounded public features; no inference-time exact value computations.
    out=(1., q, q*q, cost, own,other,own*other,own_u,1.-other*other,
         q*own_u, q*other, q*own_u*other,
         q*q*own_u*other,q*own_u*max(other,other_avail),
         q*gap, gap, float(stop>UNKNOWN+1e-11),stop,
         same_avail,other_avail, n_same/16.,n_other/16.,
         cost*q, is_a, float(len(used)==2))
    if len(out)!=FEATURES or not all(math.isfinite(v) for v in out):raise AssertionError('invalid features')
    return out


def terminal_action(scene,state):
    """Public Bayes EXIT, using observed signs only; never latent truth."""
    ma,mb,used,stop=_context(scene,state)
    if stop<=UNKNOWN+1e-11:return 'EXIT(UNKNOWN)'
    return 'EXIT(+1)' if ma*mb>0 else 'EXIT(-1)'


def score(scene,state,index,weights):
    if len(weights)!=FEATURES:raise ValueError('head shape mismatch')
    return sum(a*b for a,b in zip(_features(scene,state,index),weights))


def choose(scene,state,head2,head3):
    """READ(index) or EXIT, no model mutations; tie stable by source index."""
    ma,mb,used,stop=_context(scene,state)
    if len(used)<2 or len(used)>=min(scene.max_reads,4):return None
    weights=head2 if len(used)==2 else head3
    ctx=(ma,mb,used,stop)
    best_idx=None;best_q=MARGIN
    for i,s in enumerate(scene.sources):
        if i in used or s.role not in ('A','B'):continue
        val=sum(a*b for a,b in zip(_features(scene,state,i,ctx),weights))
        if val>best_q+1e-11:
            best_idx=i;best_q=val
    return best_idx
