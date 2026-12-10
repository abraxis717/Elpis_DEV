"""R20N0B: OFFLINE ONLY matched decision-intervention assay on trained R20N0A.

Source address and continuation/exit are separate causal interventions. An
ExactVOI teacher is deliberately privileged *to public statistics only* and is
NEVER part of a deployable policy. A hidden sampled world is supplied solely
to the evaluation executor, not the action-selection function.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
from typing import Literal
from .voi_reference import PublicScene, ExactVOI, expected_terminal, feasible_after
from .trace_bridge import EvidenceTrace
from .rollout_audit import HiddenWorld, choose, terminal_reward
from .matched_action_gain import (FAMILIES, GainNet, LearnedPolicy,
                                  generate_scene, public_pair_policy)
from .rollout_audit import sample_world

Mode = Literal['baseline','address_only','gate_only','both']
MODES=('baseline','address_only','gate_only','both')

@dataclass(frozen=True)
class Step:
    depth:int
    mode:str
    baseline:str
    decision:str
    oracle_action:str
    oracle_regret:float
    oracle_nodes:int


def decide_public(scene:PublicScene,trace:EvidenceTrace,model:GainNet,mode:Mode,*,ref_cache:dict|None=None)->Step:
    """No world, hidden state, unread signs or truth can enter this API."""
    if mode not in MODES:raise ValueError('unknown intervention')
    trace.validate(scene)
    state=trace.bayesian_state(scene)
    scores=LearnedPolicy(model).score(scene,trace)
    ordinary=choose(scene,state,scores,mode='joint_mask')
    if ref_cache is not None and state in ref_cache:
        ref=ref_cache[state]
    else:
        ref=ExactVOI(scene,max_nodes=12000).solve(state)
        if ref_cache is not None:
            if len(ref_cache)>=1024:raise RuntimeError("oracle cache bound exceeded")
            ref_cache[state]=ref
    if mode=='baseline':
        action=ordinary
    elif mode=='both':
        action=ref.choice
    elif mode=='address_only':
        if ordinary.startswith('READ('):
            # Replace the *selected address*, never the read/exit decision.
            if not ref.read_q:raise AssertionError('base READ but no reference READ')
            idx=max(ref.read_q,key=lambda p:(p[1],-p[0]))[0]
            action=f'READ({idx})'
        else:
            action=ordinary
    elif mode=='gate_only':
        # Ref decides *whether* to read, baseline scorer decides *which* one.
        if ref.choice.startswith('READ('):
            candidates=[(i,q) for i,q in scores.read_values if feasible_after(scene,state,i)]
            if not candidates:raise AssertionError('ref read but no candidate')
            idx=max(candidates,key=lambda p:(p[1],-p[0]))[0]
            action=f'READ({idx})'
        else:
            action=scores.exit_action
    else:
        raise AssertionError('unreachable intervention')
    q=dict(ref.read_q)
    val=q[int(action[5:-1])] if action.startswith('READ(') else ref.exit_value
    regret=ref.value-val
    if regret < -1e-8 or not math.isfinite(regret):raise AssertionError('invalid offline regret')
    return Step(len(trace.events),mode,ordinary,action,ref.choice,max(0.,regret),ref.visited_states)


def execute_mode(scene:PublicScene,world:HiddenWorld,model:GainNet,mode:Mode,*,ref_cache:dict|None=None)->tuple[float,int,tuple[Step,...]]:
    """Executor *alone* reads sampled hidden signs and computes realized reward."""
    world.validate(scene)
    trace=EvidenceTrace()
    steps=[];cost=0.
    for _ in range(scene.max_reads+1):
        st=decide_public(scene,trace,model,mode,ref_cache=ref_cache)
        steps.append(st)
        if st.decision.startswith('EXIT('):
            return terminal_reward(scene,world,trace.bayesian_state(scene),st.decision)-cost,len(trace.events),tuple(steps)
        idx=int(st.decision[5:-1])
        if not feasible_after(scene,trace.bayesian_state(scene),idx):raise AssertionError('infeasible or repeated read')
        cost+=scene.sources[idx].cost
        trace=trace.append(scene,idx,world.signs[idx])
    raise AssertionError('read budget exceeded')


def scenes_worlds(seed:int,count:int,families=FAMILIES):
    """Independent paired fixture generator; never uses the consumed N0A bank."""
    if not (2<=count<=128):raise ValueError('scene count out of bounds')
    if not families or any(f not in FAMILIES for f in families):raise ValueError('unknown family')
    for fam in families:
        for i in range(count):
            # Split constants deliberately differ from the N0A prospective generator.
            s=generate_scene(seed*1087151+i*9013+FAMILIES.index(fam)*17749,fam)
            w=sample_world(s,random.Random(seed*11939+i*1031+FAMILIES.index(fam)*673))
            yield fam,i,s,w


def eval_modes(model:GainNet,seed:int,count:int=8,families=FAMILIES)->list[dict]:
    result=[]
    for fam,i,scene,world in scenes_worlds(seed,count,families):
        pair,pairreads=public_pair_policy(scene,world)
        row={'family':fam,'episode':i,'seed':seed,'pair':pair,'pair_reads':pairreads}
        cache={}  # bounded ephemeral public-state cache for one scene/world only
        for mode in MODES:
            v,n,steps=execute_mode(scene,world,model,mode,ref_cache=cache)
            row[mode]=v
            row[mode+'_reads']=n
            row[mode+'_depth_regret']=tuple(s.oracle_regret for s in steps)
            row[mode+'_root_regret']=steps[0].oracle_regret
            row[mode+'_oracle_nodes']=sum(s.oracle_nodes for s in steps)
            row[mode+'_decisions']=tuple(s.decision for s in steps)
        result.append(row)
    return result


def summarize(rows:list[dict]):
    if not rows:raise ValueError('empty evaluation')
    out={}
    for fam in FAMILIES:
        subset=[r for r in rows if r['family']==fam]
        if not subset:continue
        n=len(subset)
        d={}
        for k in ('pair',*MODES):
            d[k]=sum(r[k] for r in subset)/n
        for k in MODES:
            d[k+'_reads']=sum(r[k+'_reads'] for r in subset)/n
            d[k+'_root_regret']=sum(r[k+'_root_regret'] for r in subset)/n
        for k in ('address_only','gate_only','both'):
            d[k+'_gain']=d[k]-d['baseline']
        d['pair_gap']=d['baseline']-d['pair']
        d['n']=n
        out[fam]=d
    return out
