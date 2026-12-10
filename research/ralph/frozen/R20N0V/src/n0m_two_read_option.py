"""R20N0M: public pair-option completion and continuation diagnostic.

All interventions are READ/EXIT decisions using only public source metadata
and already-observed evidence. No ExactVOI or unobserved signs are used by the
policy. They are non-dominance heuristics, not deployable learned RALPH gates.
The executor alone handles the hidden world for realized-reward evaluation.
"""
from __future__ import annotations
from dataclasses import dataclass
import math, statistics, random
from .rollout_audit import Scores, choose
from .voi_reference import PublicScene, posterior, expected_terminal, feasible_after
from .trace_bridge import EvidenceTrace, execute_ordered
from .matched_action_gain import LearnedPolicy, public_pair_policy, generate_scene
from .n0g_neutral_dominance import NoNeutralReads, neutral_stats
from .n0k_informative_address import FAMILIES_K, TARGETS, fresh_worlds
from .rollout_audit import sample_world
from .n0l_root_gate import RootViabilityGate, viable_pair

NEW_FAMILIES=('weak_negative','redundant_negative')
FAMILIES_M=(*FAMILIES_K,*NEW_FAMILIES)

ARMS=('learned_guard','root_gate','completion_only','root_completion',
      'pair_start_completion','pair_start_completion_exit','pair')


def public_pair_indices(scene: PublicScene):
    """Choose a public *two-read plan*, maximizing prior net pair value."""
    if scene.max_reads<2:return None
    candidates=[(abs((2*scene.sources[a].reliability-1)*
                     (2*scene.sources[b].reliability-1))
                  -scene.sources[a].cost-scene.sources[b].cost,a,b)
                for a in range(len(scene.sources)) if scene.sources[a].role=='A'
                for b in range(len(scene.sources)) if scene.sources[b].role=='B']
    if not candidates:return None
    val,a,b=max(candidates,key=lambda x:(x[0],-x[1],-x[2]))
    return (a,b,val)


def complement_candidate(scene:PublicScene,trace:EvidenceTrace):
    """Cost-aware public *one-step* complement estimate, not optimal Q.

    Only applies at depth one, before complementary support. A positive margin
    guarantees improvement over immediate abstention if that candidate alone
    is read and the analytical best terminal action is then taken. This does
    NOT guarantee improvement over the actual learned continuation policy.
    """
    if len(trace.events)!=1:return None
    idx,_=trace.events[0]
    prev=scene.sources[idx]
    if prev.role not in ('A','B'):return None
    other='B' if prev.role=='A' else 'A'
    st=trace.bayesian_state(scene)
    ma,mb,_=posterior(scene,st)
    known=abs(ma if prev.role=='A' else mb)
    stop=expected_terminal(scene,st)[0]
    candidates=[]
    for i,s in enumerate(scene.sources):
        if s.role!=other or not feasible_after(scene,st,i):continue
        expected=max(.30, known*(2*s.reliability-1))-s.cost
        candidates.append((expected-stop,i))
    if not candidates:return None
    gain,i=max(candidates,key=lambda x:(x[0],-x[1]))
    if gain<=1e-11:return None
    return i,gain


def _force_read(scene,trace,orig,index):
    st=trace.bayesian_state(scene)
    orig.validate(scene,st)
    vals=dict(orig.read_values)
    if index not in vals or not feasible_after(scene,st,index):raise ValueError('illegal forced candidate')
    prev=max([orig.exit_value,*vals.values()])
    vals[index]=max(vals[index],prev+.0001)
    out=Scores(tuple((i,vals[i]) for i,_ in orig.read_values),orig.exit_value,orig.exit_action)
    if choose(scene,st,out,mode='joint_mask')!=f'READ({index})':raise AssertionError('failed to force read')
    return out

@dataclass(frozen=True)
class PublicOption:
    base:object
    root:bool=False
    completion:bool=False
    pair_start:bool=False
    exit_after_pair:bool=False

    def __post_init__(self):
        if self.pair_start and not self.root:raise ValueError('pair start requires root')
        if self.exit_after_pair and not self.completion:raise ValueError('terminal requires completion')

    def score(self,scene:PublicScene,trace:EvidenceTrace)->Scores:
        trace.validate(scene)
        st=trace.bayesian_state(scene)
        orig=self.base.score(scene,trace)
        orig.validate(scene,st)
        if self.exit_after_pair and len(trace.events)==2:
            roles={scene.sources[i].role for i,_ in trace.events}
            if roles=={'A','B'}:
                return Scores((),orig.exit_value,orig.exit_action)
        # Root: force only if root learned EXIT and a publicly profitable pair exists.
        if not trace.events and self.root and choose(scene,st,orig,mode='joint_mask').startswith('EXIT('):
            if self.pair_start:
                plan=public_pair_indices(scene)
                if plan is not None and plan[2]>.30+1e-11:
                    return _force_read(scene,trace,orig,plan[0])
            else:
                return RootViabilityGate(self.base).score(scene,trace)
        # Conditional one-step complementary support after the first observation.
        if self.completion and len(trace.events)==1:
            comp=complement_candidate(scene,trace)
            if comp is not None:
                i,_=comp
                if choose(scene,st,orig,mode='joint_mask')!=f'READ({i})':
                    return _force_read(scene,trace,orig,i)
        return orig


def arms(model):
    base=NoNeutralReads(LearnedPolicy(model))
    return {
      'learned_guard':base,
      'root_gate':RootViabilityGate(base),
      'completion_only':PublicOption(base,completion=True),
      'root_completion':PublicOption(base,root=True,completion=True),
      'pair_start_completion':PublicOption(base,root=True,completion=True,pair_start=True),
      'pair_start_completion_exit':PublicOption(base,root=True,completion=True,pair_start=True,exit_after_pair=True),
    }


def _completion_depth(actions,scene):
    seen=set()
    for d,a in enumerate(actions):
        if a.startswith('READ('):
            idx=int(a[5:-1]); seen.add(scene.sources[idx].role)
            if {'A','B'}<=seen:return d+1
    return 0


def fresh_worlds_m(seed:int,*,count=96,families=FAMILIES_M):
    if not 2<=count<=128 or not families or len(set(families))!=len(families):
        raise ValueError('invalid families/count')
    for family in families:
        if family in FAMILIES_K:
            yield from fresh_worlds(seed,count=count,families=(family,))
        elif family in NEW_FAMILIES:
            fi=FAMILIES_M.index(family)
            for episode in range(count):
                scene=generate_scene(seed*11071+episode*3019+fi*1009,
                                     'weak' if family=='weak_negative' else 'redundant')
                world=sample_world(scene,random.Random(seed*6007+episode*709+fi*1061))
                yield family,episode,scene,world
        else:raise ValueError('unknown family')


def paired_eval(model,seed:int,*,count=96,families=FAMILIES_M):
    if len(set(families))!=len(families):raise ValueError('duplicate families')
    policies=arms(model)
    rows=[]
    for family,episode,scene,world in fresh_worlds_m(seed,count=count,families=families):
        pair,_=public_pair_policy(scene,world)
        row={'family':family,'seed':seed,'episode':episode,'pair':pair,
             'viable':int(viable_pair(scene)[0])}
        for name,policy in policies.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),policy,selection_mode='joint_mask')
            stats=neutral_stats(scene,actions)
            if stats['neutral_reads']!=0:raise AssertionError('neutral guard violated')
            if not math.isfinite(reward):raise AssertionError('nonfinite reward')
            row[name]=reward
            row[name+'_root']=actions[0]
            row[name+'_reads']=stats['total_reads']
            row[name+'_neutral_reads']=stats['neutral_reads']
            row[name+'_depth2']=int(_completion_depth(actions,scene)==2)
            row[name+'_completed']=int(_completion_depth(actions,scene)>0)
            row[name+'_exit_after_one']=int(len(actions)>=2 and actions[0].startswith('READ(')
                                             and actions[1].startswith('EXIT('))
        row['root_forced']=int(row['learned_guard_root'].startswith('EXIT(') and
                              row['root_gate_root'].startswith('READ('))
        row['root_pair_forced']=int(row['learned_guard_root'].startswith('EXIT(') and
                                   row['pair_start_completion_root'].startswith('READ('))
        rows.append(row)
    return rows


def aggregate(rows):
    if not rows:raise ValueError('empty')
    result={}
    for fam in FAMILIES_M:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        s={'n':len(sub),'viable_rate':statistics.mean(r['viable'] for r in sub),
           'root_forced_rate':statistics.mean(r['root_forced'] for r in sub),
           'root_pair_forced_rate':statistics.mean(r['root_pair_forced'] for r in sub)}
        for arm in ARMS:
            s[arm]=statistics.mean(r[arm] for r in sub)
            if arm!='pair':
                for stat in ('reads','neutral_reads','depth2','completed','exit_after_one'):
                    s[arm+'_'+stat]=statistics.mean(r[arm+'_'+stat] for r in sub)
        for arm in ARMS[1:-1]:
            s['delta_'+arm]=s[arm]-s['learned_guard']
            s['pair_gap_'+arm]=s[arm]-s['pair']
        s['continuation_gain']=s['root_completion']-s['root_gate']
        s['root_gain']=s['root_gate']-s['learned_guard']
        s['joint_interaction']=s['root_completion']-s['root_gate']-s['completion_only']+s['learned_guard']
        s['address_gain']=s['pair_start_completion']-s['root_completion']
        s['post_pair_exit_gain']=s['pair_start_completion_exit']-s['pair_start_completion']
        result[fam]=s
    return result


def gates(agg,per,parity):
    target=[agg[f] for f in TARGETS]
    mean=lambda k:statistics.mean(x[k] for x in target)
    return {
      'historical_n0i_hashes_3of3':bool(parity),
      'zero_neutral_reads':all(s[a+'_neutral_reads']==0 for s in agg.values() for a in ARMS if a!='pair'),
      'completion_intervention_exposed_n16':agg['n16_informative']['root_completion_completed']>
                agg['n16_informative']['learned_guard_completed']+.1,
      'pair_start_n16_reward_gain_ge_0_10':agg['n16_informative']['delta_pair_start_completion']>=.10,
      'pair_start_n16_gap_ge_minus_0_10':agg['n16_informative']['pair_gap_pair_start_completion']>=-.10,
      'pair_start_mean_gain_ge_0_025':mean('delta_pair_start_completion')>=.025,
      'pair_start_target_family_wins_ge_8of13':sum(x['delta_pair_start_completion']>0 for x in target)>=8,
      'pair_start_seed_gains_2of3':sum(x['pair_start_completion']>0 for x in per.values())>=2,
      'pair_start_worst_target_delta_ge_minus_0_035':min(x['delta_pair_start_completion'] for x in target)>=-.035,
      'weak_return_ge_0_275':agg['weak_negative']['pair_start_completion']>=.275,
      'redundant_return_ge_0_299':agg['redundant_negative']['pair_start_completion']>=.299,
      'no_forced_root_on_negative_controls':all(agg[x]['root_pair_forced_rate']==0 for x in NEW_FAMILIES),
      'n16_neutral_nonregression':agg['n16_neutral_twelve']['delta_pair_start_completion']>=-.02,
      'no_neutral_control_nonregression':agg['n6_no_neutral_control']['delta_pair_start_completion']>=-.035,
    }
