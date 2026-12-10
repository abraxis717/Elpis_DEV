"""R20M0H: exact on-policy-occupancy decomposition of policy regret.

Complement to frozen R20M0G's OPTIMAL-occupancy decomposition.  This one
follows the actual frozen policy and evaluates its selected actions using
Bayes-optimal Q* strictly inside the OFFLINE reference evaluator:

  V*(s0)-Vpi(s0) = E_{trajectory ~ pi} sum_t [V*(s_t)-Q*(s_t,a_pi)].

This expression is nonnegative at each public decision state. It separates
*where the deployed policy actually makes its mistakes* from where optimal
trajectories would reveal a failure. Not a production inference component.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

from .voi_reference import (PublicScene,PublicState,expected_terminal,
                            feasible_after,predictive_sign_probability)
from .trace_bridge import EvidenceTrace, OrderedPublicPolicy
from .rollout_audit import Scores, choose
from .exact_policy_value import value_of_exit, evaluate_frozen_policy
from .regret_flow import MAX_FLOW_SOURCES, MAX_FLOW_NODES, TOLERANCE


@dataclass(frozen=True)
class OnPolicyDepth:
    depth: int
    reach_mass: float
    regret: float
    max_local_regret: float
    wrong_action_mass: float
    premature_exit_mass: float
    overread_mass: float
    selected_read_mass: float
    histories: int


@dataclass(frozen=True)
class OnPolicyRegret:
    policy_value: float
    optimal_value: float
    total_regret: float
    identity_error: float
    depths: tuple[OnPolicyDepth,...]
    root_policy_action: str
    root_optimal_action: str
    frozen_policy_histories: int
    optimal_posterior_states: int
    occupied_histories: int
    tail_reach_mass: float


def decompose_on_policy(scene:PublicScene,trace:EvidenceTrace,
                        policy:OrderedPublicPolicy,*,mode:str='post_guard',
                        max_nodes:int=12000)->OnPolicyRegret:
    """Exact, bounded, chronology-preserving policy occupancy decomposition.

    Policy receives no synthetic latent variables or offline posterior. Q* is
    computed in the evaluator only. Read costs from prior decisions are sunk.
    """
    trace.validate(scene)
    if mode not in ('post_guard','joint_mask'):raise ValueError('invalid selection mode')
    if len(scene.sources)>MAX_FLOW_SOURCES:raise ValueError('on-policy reference limited to six sources')
    if type(max_nodes) is not int or not 1<=max_nodes<=MAX_FLOW_NODES:
        raise ValueError('invalid node budget')
    optimal_states=0
    policy_histories=0
    occupied_histories=0

    @lru_cache(maxsize=MAX_FLOW_NODES)
    def optimal(obs:tuple[tuple[int,int],...])->tuple[float,str]:
        nonlocal optimal_states
        optimal_states+=1
        if optimal_states>max_nodes:raise RuntimeError('optimal state budget exhausted')
        state=PublicState(obs)
        state.validate(scene)
        exit_q,exit_action=expected_terminal(scene,state)
        best,action=exit_q,exit_action
        if len(obs)>=scene.max_reads:return best,action
        for i in range(len(scene.sources)):
            if not feasible_after(scene,state,i):continue
            q=qstar_read(obs,i)
            if q>best+1e-11:best,action=q,f'READ({i})'
        return best,action

    @lru_cache(maxsize=MAX_FLOW_NODES)
    def qstar_read(obs:tuple[tuple[int,int],...],i:int)->float:
        state=PublicState(obs)
        state.validate(scene)
        if type(i) is not int or i<0 or i>=len(scene.sources) or \
           i in {x for x,_ in obs} or len(obs)>=scene.max_reads:
            raise ValueError('physically illegal forced READ')
        prob=predictive_sign_probability(scene,state,i)
        q=-scene.sources[i].cost
        if prob>0:q+=prob*optimal(state.append(scene,i,1).observations)[0]
        if prob<1:q+=(1-prob)*optimal(state.append(scene,i,-1).observations)[0]
        return q

    @lru_cache(maxsize=MAX_FLOW_NODES)
    def policy_action(events:tuple[tuple[int,int],...])->str:
        nonlocal policy_histories
        policy_histories+=1
        if policy_histories>max_nodes:raise RuntimeError('policy history budget exhausted')
        t=EvidenceTrace(events)
        scores=policy.score(scene,t)
        if not isinstance(scores,Scores):raise TypeError('score must be Scores')
        scores.validate(scene,t.bayesian_state(scene))
        if len(events)>=scene.max_reads and scores.read_values:
            raise ValueError('READ emitted after budget exhaustion')
        return choose(scene,t.bayesian_state(scene),scores,mode=mode)

    def local_qstar(events:tuple[tuple[int,int],...],action:str)->float:
        t=EvidenceTrace(events)
        if action.startswith('EXIT('):return value_of_exit(scene,t,action)
        if action.startswith('READ('):return qstar_read(t.bayesian_state(scene).observations,int(action[5:-1]))
        raise ValueError('invalid chosen action')

    root=trace.events
    root_obs=trace.bayesian_state(scene).observations
    optimal_value,optimal_root=optimal(root_obs)
    root_action=policy_action(root)
    by_depth:dict[int,dict]={}
    tail_mass=0.

    def walk(events:tuple[tuple[int,int],...],mass:float)->None:
        nonlocal occupied_histories,tail_mass
        occupied_histories+=1
        if occupied_histories>max_nodes:raise RuntimeError('occupancy node budget exhausted')
        t=EvidenceTrace(events)
        obs=t.bayesian_state(scene).observations
        action=policy_action(events)
        best,best_act=optimal(obs)
        chosen=local_qstar(events,action)
        regret=best-chosen
        if not isfinite(regret) or regret< -TOLERANCE:
            raise AssertionError('Q* chosen action exceeds V* or is nonfinite')
        if regret<0:regret=0.
        depth=len(events)
        d=by_depth.setdefault(depth,dict(reach=0.,regret=0.,max_regret=0.,wrong=0.,
                    early_exit=0.,overread=0.,reads=0.,histories=0))
        d['reach']+=mass
        d['regret']+=mass*regret
        d['max_regret']=max(d['max_regret'],regret)
        d['wrong']+=mass*(regret>1e-10)
        d['early_exit']+=mass*(action.startswith('EXIT(') and best_act.startswith('READ(') and regret>1e-10)
        d['overread']+=mass*(action.startswith('READ(') and best_act.startswith('EXIT(') and regret>1e-10)
        d['reads']+=mass*action.startswith('READ(')
        d['histories']+=1
        if action.startswith('EXIT('):
            tail_mass+=mass
            return
        i=int(action[5:-1])
        pp=predictive_sign_probability(scene,t.bayesian_state(scene),i)
        if pp>0:walk(events+((i,+1),),mass*pp)
        if pp<1:walk(events+((i,-1),),mass*(1-pp))

    walk(root,1.)
    reference=evaluate_frozen_policy(scene,trace,policy,mode=mode,max_nodes=max_nodes)
    if reference.policy_action!=root_action:raise AssertionError('root policy mismatch')
    summed=sum(d['regret'] for d in by_depth.values())
    error=(optimal_value-reference.policy_value)-summed
    if abs(error)>TOLERANCE:raise AssertionError('on-policy advantage identity failed')
    if abs(tail_mass-1.)>TOLERANCE:raise AssertionError('terminal occupancy mass drift')
    rows=tuple(OnPolicyDepth(depth,d['reach'],d['regret'],d['max_regret'],
                         d['wrong'],d['early_exit'],d['overread'],d['reads'],d['histories'])
               for depth,d in sorted(by_depth.items()))
    return OnPolicyRegret(reference.policy_value,optimal_value,
                          optimal_value-reference.policy_value,error,rows,root_action,
                          optimal_root,policy_histories,optimal_states,occupied_histories,tail_mass)
