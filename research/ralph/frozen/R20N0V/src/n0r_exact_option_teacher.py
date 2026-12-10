"""R20N0R OFFLINE ONLY: exact expected returns of *frozen* public policies.

The recursive planner integrates public predictive observation probabilities, not
hidden outcomes.  Policy.score sees only the original scene and observed signs.
Never import this module in the inference controller or deploy it at runtime.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .voi_reference import PublicScene,predictive_sign_probability
from .trace_bridge import EvidenceTrace
from .rollout_audit import choose
from .exact_policy_value import value_of_exit

MAX_EXACT_NODES=128

@dataclass(frozen=True)
class ExactFrozenReturn:
    value:float
    visited_nodes:int


def exact_policy_root_return(scene:PublicScene,policy:object,*,max_nodes:int=MAX_EXACT_NODES)->ExactFrozenReturn:
    """Expected terminal reward minus future costs, for fixed policy, from root.

    At most 2**(MAX_READS+1)-1 binary observation nodes on a deterministic
    four-read path. No enumeration of every alternative action (not Q*).
    A policy's root decision can be READ or EXIT; after each observed sign we
    follow exactly the same frozen public action selection used in rollouts.
    """
    if type(max_nodes) is not int or not 1<=max_nodes<=MAX_EXACT_NODES:
        raise ValueError('unbounded exact-policy budget')
    if scene.max_reads>4 or len(scene.sources)>16:
        raise ValueError('scene outside bounded exact-evaluation contract')
    nodes=0
    with torch.no_grad():
        def visit(trace:EvidenceTrace)->float:
            nonlocal nodes
            nodes+=1
            if nodes>max_nodes:raise RuntimeError('exact policy node budget exceeded')
            trace.validate(scene)
            state=trace.bayesian_state(scene)
            scores=policy.score(scene,trace)
            scores.validate(scene,state)
            action=choose(scene,state,scores,mode='joint_mask')
            if action.startswith('EXIT('):
                return value_of_exit(scene,trace,action)
            if len(trace.events)>=scene.max_reads:
                raise AssertionError('policy illegally READ at horizon')
            idx=int(action[5:-1]);src=scene.sources[idx]
            prob=predictive_sign_probability(scene,state,idx)
            if not math.isfinite(prob) or not 0<=prob<=1:
                raise AssertionError('invalid public branch probability')
            result=-src.cost
            if prob>0:result+=prob*visit(trace.append(scene,idx,+1))
            if prob<1:result+=(1-prob)*visit(trace.append(scene,idx,-1))
            return result
        result=visit(EvidenceTrace())
    if not math.isfinite(result):raise AssertionError('nonfinite exact teacher')
    return ExactFrozenReturn(result,nodes)
