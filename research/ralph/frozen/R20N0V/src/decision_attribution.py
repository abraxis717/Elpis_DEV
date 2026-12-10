"""R20M0E: offline calibration and policy-consistent action attribution.

Every score comes from an OrderedPublicPolicy receiving only the public scene and
chronological revealed signs. Privileged synthetic posterior/hidden-world access
is confined to this OFFLINE diagnostic, never the native frozen policy.

This layer differentiates predicted Q^pi, simulated Q^pi of the same policy,
and the privileged Bayes-optimal V*; none are interchangeable.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from math import isfinite, sqrt
from typing import Iterable

from .voi_reference import PublicScene, posterior, ExactVOI, feasible_after
from .trace_bridge import EvidenceTrace, OrderedPublicPolicy
from .rollout_audit import choose
from .conditional_outcomes import estimate_conditional_q

MAX_AUDIT_CANDIDATES = 16
MAX_AUDIT_WORLDS = 128
MAX_EXACT_N = 8


def exact_value_of_chosen_exit(scene: PublicScene, trace: EvidenceTrace, action: str) -> float:
    """Evaluate the actual EXIT choice under public posterior, not optimal EXIT."""
    trace.validate(scene)
    if action == 'EXIT(UNKNOWN)':
        return 0.30
    roles={scene.sources[i].role for i,_ in trace.events}
    if not {'A','B'}.issubset(roles):
        raise ValueError('unsupported signed exit')
    product_mean=posterior(scene,trace.bayesian_state(scene))[2]
    if action=='EXIT(+1)':return product_mean
    if action=='EXIT(-1)':return -product_mean
    raise ValueError('invalid EXIT action')


def confidence_direction(mean: float, se: float | None, *, z: float = 1.96,
                         tolerance: float = 1e-8) -> str:
    """Conservative classification: 1 sample never proves a signed advantage."""
    if not isfinite(mean) or (se is not None and (not isfinite(se) or se < 0)):
        raise ValueError('nonfinite uncertainty')
    if se is None:
        return 'UNCERTAIN'
    if mean-z*se > tolerance:return 'PROFITABLE'
    if mean+z*se < -tolerance:return 'UNPROFITABLE'
    return 'UNCERTAIN'


@dataclass(frozen=True)
class ActionCalibration:
    family: str
    episode_id: int
    depth: int
    source_index: int
    source_role: str
    source_count: int
    cost: float
    feasible: bool
    selected: bool
    predicted_read_q: float
    predicted_exit_q: float
    exact_exit_q: float
    conditional_read_q: float
    conditional_exit_q: float
    predicted_advantage: float
    conditional_advantage: float
    advantage_bias: float
    advantage_se: float | None
    opportunity: str
    label: str


@dataclass(frozen=True)
class DecisionCalibration:
    family: str
    episode_id: int
    depth: int
    action: str
    policy_conditioned_value: float | None
    bayes_optimal_value: float | None
    bayes_optimal_choice: str | None
    expected_policy_gap: float | None
    candidate_coverage: str
    rows: tuple[ActionCalibration,...]
    evaluated_worlds: int
    evaluated_rollouts: int


def audit_public_decision(scene: PublicScene, trace: EvidenceTrace,
                          policy: OrderedPublicPolicy, *, family: str,
                          episode_id: int, base_seed: int = 20261106,
                          worlds: int = 64, max_candidates: int = 16,
                          mode: str = 'post_guard', compute_exact: bool = True,
                          exact_max_nodes: int = 80000) -> DecisionCalibration:
    """Inspect the frozen policy at one specified public state, no training.

    Paired hidden-world samples are CONDITIONAL on the observed signs, so the
    estimates target Q^pi from this decision point. Past read costs are sunk.
    Full candidate coverage is explicitly disclosed; sampled top-k alternatives
    cannot justify a claim of global best-action value.
    """
    trace.validate(scene)
    if type(episode_id) is not int or episode_id<0:
        raise ValueError('bad episode id')
    if type(worlds) is not int or not 2 <= worlds <= MAX_AUDIT_WORLDS:
        raise ValueError('world draw bound')
    if type(max_candidates) is not int or not 1 <= max_candidates <= MAX_AUDIT_CANDIDATES:
        raise ValueError('candidate bound')
    if mode not in ('post_guard','joint_mask'):
        raise ValueError('invalid selection mode')
    scores=policy.score(scene,trace)
    state=trace.bayesian_state(scene)
    scores.validate(scene,state)
    selected=choose(scene,state,scores,mode=mode)
    q=dict(scores.read_values)
    if not q or len(trace.events)>=scene.max_reads:
        exact=None
        if compute_exact and len(scene.sources)<=MAX_EXACT_N:
            exact=ExactVOI(scene,max_nodes=exact_max_nodes).solve(state)
        selected_val=exact_value_of_chosen_exit(scene,trace,selected) if selected.startswith('EXIT(') else None
        return DecisionCalibration(family,episode_id,len(trace.events),selected,
                                   selected_val,None if exact is None else exact.value,
                                   None if exact is None else exact.choice,
                                   None if exact is None or selected_val is None else exact.value-selected_val,
                                   'NONE',(),0,0)
    ranked=sorted(q,key=lambda i:(-q[i],i))
    picked=ranked[:max_candidates]
    if selected.startswith('READ('):
        selected_i=int(selected[5:-1])
        if selected_i not in picked:
            picked[-1]=selected_i
    picked=tuple(sorted(picked))
    audit=estimate_conditional_q(scene,trace,policy,base_seed=base_seed,
                                  context=f'{family}/{episode_id}/{mode}',draws=worlds,
                                  candidates=picked,selection_mode=mode)
    exact_exit=exact_value_of_chosen_exit(scene,trace,scores.exit_action)
    rows=[]
    for r in audit.results:
        src=scene.sources[r.source_index]
        feasible=feasible_after(scene,state,r.source_index)
        label=confidence_direction(r.conditioned_advantage,r.advantage_se)
        if not feasible:
            opportunity='STRUCTURALLY_INFEASIBLE'
        elif selected==f'READ({r.source_index})' and label=='UNPROFITABLE':
            opportunity='OVERREAD'
        elif selected.startswith('EXIT(') and label=='PROFITABLE':
            opportunity='MISSED_PROFITABLE_READ'
        elif label=='UNCERTAIN':
            opportunity='UNRESOLVED'
        else:
            opportunity='OTHER'
        rows.append(ActionCalibration(family,episode_id,len(trace.events),r.source_index,
            src.role,len(scene.sources),src.cost,feasible,
            selected==f'READ({r.source_index})',
            r.predicted_read_q,r.predicted_exit_q,exact_exit,
            r.conditioned_read_q,r.conditioned_exit_q,
            r.predicted_advantage,r.conditioned_advantage,r.advantage_bias,
            r.advantage_se,opportunity,label))
    if selected.startswith('READ('):
        selected_val=next(r.conditional_read_q for r in rows if r.selected)
    elif selected==scores.exit_action:
        selected_val=audit.conditioned_exit_q
    else:
        # The R20K post-proposal guard may replace a READ with EXIT(UNKNOWN).
        selected_val=exact_value_of_chosen_exit(scene,trace,selected)
    exact=None
    if compute_exact and len(scene.sources)<=MAX_EXACT_N:
        exact=ExactVOI(scene,max_nodes=exact_max_nodes).solve(state)
    return DecisionCalibration(family,episode_id,len(trace.events),selected,
        selected_val,None if exact is None else exact.value,
        None if exact is None else exact.choice,
        None if exact is None else exact.value-selected_val,
        'FULL' if len(picked)==len(q) else 'PARTIAL',tuple(rows),
        audit.worlds,audit.rollout_count)


def clustered_summary(decisions: Iterable[DecisionCalibration]) -> list[dict]:
    """Episode-level confidence intervals, never candidate-level pseudoreplication.

    Results are descriptive normal 95% CIs over independent episode clusters;
    training-seed uncertainty is NOT represented here.
    """
    data=list(decisions)
    if not data:raise ValueError('no decisions')
    groups=defaultdict(list)
    for dec in data:
        groups[(dec.family,dec.depth)].append(dec)
    result=[]
    for (family,depth),items in sorted(groups.items()):
        episodes=defaultdict(list)
        for dec in items:
            if dec.rows:
                episodes[dec.episode_id].append(sum(r.advantage_bias for r in dec.rows)/len(dec.rows))
        biases=[sum(vals)/len(vals) for _,vals in sorted(episodes.items())]
        n=len(biases)
        avg=sum(biases)/n if n else None
        if n>=2:
            variance=sum((x-avg)**2 for x in biases)/(n-1)
            half=1.96*sqrt(variance/n)
            ci=[avg-half,avg+half]
        else:ci=None
        rows=[r for item in items for r in item.rows]
        result.append({'family':family,'depth':depth,'decisions':len(items),
            'independent_episode_clusters':n,'candidate_rows':len(rows),
            'mean_predicted_minus_conditional_advantage':avg,'cluster_ci95':ci,
            'overread':sum(r.opportunity=='OVERREAD' for r in rows),
            'missed_profitable_read':sum(r.opportunity=='MISSED_PROFITABLE_READ' for r in rows),
            'structurally_infeasible':sum(r.opportunity=='STRUCTURALLY_INFEASIBLE' for r in rows),
            'unresolved':sum(r.opportunity=='UNRESOLVED' for r in rows),
            'full_coverage_decisions':sum(item.candidate_coverage=='FULL' for item in items)})
    return result
