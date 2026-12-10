"""Synthetic intentionally defective policies for negative-control verification.

NEVER deploy in native Elpis; these are diagnostic instruments only.
"""
from __future__ import annotations
from .voi_reference import (PublicScene, predictive_sign_probability,
                            expected_terminal)
from .trace_bridge import EvidenceTrace
from .rollout_audit import Scores

class OneStepUnderreader:
    """One-step lookahead: misses valuable A-then-B plans at depth zero."""
    def score(self,scene:PublicScene,trace:EvidenceTrace)->Scores:
        st=trace.bayesian_state(scene)
        exit_val,action=expected_terminal(scene,st)
        out=[]
        if len(trace.events)<scene.max_reads:
            for idx,src in enumerate(scene.sources):
                if idx in dict(trace.events):continue
                pp=predictive_sign_probability(scene,st,idx)
                plus=expected_terminal(scene,st.append(scene,idx,+1))[0]
                minus=expected_terminal(scene,st.append(scene,idx,-1))[0]
                out.append((idx,-src.cost+pp*plus+(1-pp)*minus))
        return Scores(tuple(out),exit_val,action)

class CostBlindOverreader:
    """Artificial overvalued read-Q with bounded legal interface."""
    def score(self,scene:PublicScene,trace:EvidenceTrace)->Scores:
        st=trace.bayesian_state(scene)
        val,action=expected_terminal(scene,st)
        indices=() if len(trace.events)>=scene.max_reads else tuple(
            (i,2.0) for i in range(len(scene.sources)) if i not in dict(trace.events))
        return Scores(indices,val,action)
