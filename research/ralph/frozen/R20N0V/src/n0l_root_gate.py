"""R20N0L: root READ gate learned versus public viable-pair intervention.

Fully public and bounded. This is a heuristic intervention, NOT an action
value oracle or a general-dominance theorem. It changes only the root READ/EXIT
threshold if public pair evidence has positive expected value. Its address is
chosen by the underlying frozen scorer. The joint arm additionally applies the
R20N0K role-completion address heuristic at each actual READ.
"""
from __future__ import annotations
from dataclasses import dataclass
import math, statistics
from .rollout_audit import Scores, choose
from .voi_reference import PublicScene, feasible_after
from .trace_bridge import EvidenceTrace, execute_ordered
from .matched_action_gain import LearnedPolicy, public_pair_policy
from .n0g_neutral_dominance import NoNeutralReads, neutral_stats
from .n0k_informative_address import FAMILIES_K, FAMILIES_K as FAMILIES_L, TARGETS, fresh_worlds, RerankInformative

ARMS=('learned_guard','root_gate','role_address','joint','pair')

def viable_pair(scene:PublicScene) -> tuple[bool,float]:
    """Public prior two-read pair return, never consumes hidden observations."""
    aa=[s for s in scene.sources if s.role=='A']
    bb=[s for s in scene.sources if s.role=='B']
    if not aa or not bb or scene.max_reads<2:return False,0.3
    a=max(aa,key=lambda s:(s.reliability,-s.cost))
    b=max(bb,key=lambda s:(s.reliability,-s.cost))
    val=abs((2*a.reliability-1)*(2*b.reliability-1))-a.cost-b.cost
    return val>0.30+1e-11,val

@dataclass(frozen=True)
class RootViabilityGate:
    base:object
    def score(self,scene:PublicScene,trace:EvidenceTrace)->Scores:
        trace.validate(scene)
        st=trace.bayesian_state(scene)
        scores=self.base.score(scene,trace)
        scores.validate(scene,st)
        if trace.events:return scores  # never touch continuation or terminal scores
        yes,_=viable_pair(scene)
        if not yes:return scores
        previous=choose(scene,st,scores,mode='joint_mask')
        if previous.startswith('READ('):return scores
        legal=[(i,v) for i,v in scores.read_values if scene.sources[i].role in ('A','B') and feasible_after(scene,st,i)]
        if not legal:return scores
        winner=max(legal,key=lambda iv:(iv[1],-iv[0]))[0]
        adjusted=dict(scores.read_values)
        adjusted[winner]=max(adjusted[winner],scores.exit_value+0.0001)
        new=Scores(tuple((i,adjusted[i]) for i,_ in scores.read_values),scores.exit_value,scores.exit_action)
        new.validate(scene,st)
        assert choose(scene,st,new,mode='joint_mask').startswith('READ(')
        return new


def arms(model):
    base=NoNeutralReads(LearnedPolicy(model))
    root=RootViabilityGate(base)
    return {'learned_guard':base,'root_gate':root,
            'role_address':RerankInformative(base,'role_completion'),
            'joint':RerankInformative(root,'role_completion')}


def paired_eval(model,seed:int,*,count:int=96,families=FAMILIES_L):
    if len(set(families))!=len(families):raise ValueError('duplicate families')
    policies=arms(model)
    out=[]
    for family,episode,scene,world in fresh_worlds(seed,count=count,families=families):
        pair,_=public_pair_policy(scene,world)
        viable,prior=viable_pair(scene)
        row={'seed':seed,'family':family,'episode':episode,'pair':pair,'viable':int(viable),'prior_pair':prior}
        for arm,policy in policies.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),policy,selection_mode='joint_mask')
            stat=neutral_stats(scene,actions)
            row[arm]=reward;row[arm+'_reads']=stat['total_reads']
            row[arm+'_neutral_reads']=stat['neutral_reads']
            row[arm+'_root']=actions[0]
            row[arm+'_exit_root']=int(actions[0].startswith('EXIT('))
            if not math.isfinite(reward) or stat['neutral_reads']!=0:raise AssertionError('invariant')
        row['root_forced']=int(row['learned_guard_root'].startswith('EXIT(') and row['root_gate_root'].startswith('READ('))
        row['root_unchanged_after']=int(not viable and row['learned_guard_root']==row['root_gate_root'])
        out.append(row)
    return out


def aggregate(rows):
    if not rows:raise ValueError('empty rows')
    result={}
    for fam in FAMILIES_L:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        s={'n':len(sub),'viable_rate':statistics.mean(r['viable'] for r in sub),
           'root_forced_rate':statistics.mean(r['root_forced'] for r in sub)}
        for arm in ARMS:
            s[arm]=statistics.mean(r[arm] for r in sub)
            if arm!='pair':
                s[arm+'_reads']=statistics.mean(r[arm+'_reads'] for r in sub)
                s[arm+'_neutral_reads']=statistics.mean(r[arm+'_neutral_reads'] for r in sub)
                s[arm+'_exit_root']=statistics.mean(r[arm+'_exit_root'] for r in sub)
        for arm in ('root_gate','role_address','joint'):
            s['delta_'+arm]=s[arm]-s['learned_guard']
            s['pair_gap_'+arm]=s[arm]-s['pair']
        s['joint_interaction']=s['joint']-s['root_gate']-s['role_address']+s['learned_guard']
        result[fam]=s
    return result


def gates(agg,per,parity):
    target=[agg[f] for f in TARGETS]
    mean=lambda k:statistics.mean(r[k] for r in target)
    return {
      'historical_n0i_hashes_3of3':bool(parity),
      'zero_neutral_reads_all_arms':all(agg[f][arm+'_neutral_reads']==0 for f in FAMILIES_L for arm in ('learned_guard','root_gate','role_address','joint')),
      'root_intervention_acts_n16':agg['n16_informative']['root_forced_rate']>.1,
      'joint_n16_gain_ge_0_08':agg['n16_informative']['delta_joint']>=.08,
      'joint_n16_pair_gap_ge_minus_0_11':agg['n16_informative']['pair_gap_joint']>=-.11,
      'joint_mean_target_gain_ge_0_02':mean('delta_joint')>=.02,
      'joint_target_family_wins_ge_8of13':sum(r['delta_joint']>0 for r in target)>=8,
      'joint_two_of_three_seed_positive':sum(per[k]['joint']>0 for k in per)>=2,
      'joint_worst_target_regression_ge_minus_0_025':min(r['delta_joint'] for r in target)>=-.025,
      'n16_neutral_nonregression':agg['n16_neutral_twelve']['delta_joint']>=-.015,
      'no_neutral_control_nonregression':agg['n6_no_neutral_control']['delta_joint']>=-.025,
    }
