"""R20N0AF offline C2a model-misspecification audit. No learned inference module.

All values are conditional EXPECTED UTILITY under the true C2a generative law.
The deliberately misspecified baseline computes its own C1 Bayesian policy and
receives the public per-source *marginal* accuracy, but no group metadata.

Do not turn this evaluator, its C2 reference, or exact DP into native RALPH.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import random
import statistics
from functools import lru_cache
from pathlib import Path
import n0ae_correlated_reference as c2
from src.voi_reference import PublicSource,PublicScene,PublicState,ExactVOI,expected_terminal

PHASE='R20N0AF_C2A_MISSPECIFICATION_VALUE_DIAGNOSTIC_R0'
STREAMS=(95831021,95831039,95831057)  # Never used by previous C1/2 phases.
FAMILIES=(
    'zero_flip_single_control','zero_flip_multi_control',
    'crossrole_shared','same_role_repeated','mixed_groups',
    'high_flip','role_imbalance_A','role_imbalance_B',
    'cost_pressure','low_cost','neutral_group','mixed_reliability',
)
CONTROLS=FAMILIES[:2]
TARGETS=FAMILIES[2:]
PER_FAMILY=5
MAX_NODES=20000
EPS=2e-9
FIRST_PAIR=(0,1)
ARMS=('grouped_exact','marginal_naive','marginal_true_exit','grouped_myopic')


def seed_for(stream:int,family:str,index:int)->int:
    if stream not in STREAMS or family not in FAMILIES or type(index) is not int or index not in range(PER_FAMILY):
        raise ValueError('unregistered scene ID')
    return stream*1000000007+FAMILIES.index(family)*100003+index*7993+131071


def scene_for(stream:int,family:str,index:int)->c2.Scene:
    """Prospective generator; do not inspect bank until protocol/controls frozen."""
    r=random.Random(seed_for(stream,family,index))
    p=(0.0,) if family=='zero_flip_single_control' else ((0.0,0.0) if family=='zero_flip_multi_control' else None)
    if p is None:
        if family in ('crossrole_shared','cost_pressure','neutral_group'):
            p=(r.uniform(.12,.35),)
        elif family=='high_flip':p=(r.uniform(.33,.46),r.uniform(.08,.20))
        elif family=='low_cost':p=(r.uniform(.15,.4),r.uniform(.05,.24))
        else:p=(r.uniform(.1,.35),r.uniform(.02,.30))
    groups=len(p)
    def grp(n):return 0 if groups==1 else n%groups
    if family in ('crossrole_shared','high_flip','cost_pressure','neutral_group','low_cost'):
        assigned=(0,0,0,0,grp(1),grp(1),0,grp(1))
    elif family=='same_role_repeated':
        assigned=(0,grp(1),0,0,grp(1),grp(1),0,grp(1))
    else:
        assigned=(0,grp(1),0,grp(1),0,grp(1),0,grp(1))
    roles=['A','B','A','B','A','B','A','B']
    if family=='role_imbalance_A':roles=['A','B','B','B','B','B','B','B']
    elif family=='role_imbalance_B':roles=['A','B','A','A','A','A','A','A']
    elif family=='neutral_group':roles=['A','B','N','B','N','A','N','A']
    acc=[]
    for j in range(8):
        if family in ('crossrole_shared','same_role_repeated'):
            accuracy=r.uniform(.91,1.0)
        elif family=='high_flip':
            accuracy=r.uniform(.92,1.0) if j<4 else r.uniform(.65,.86)
        elif family=='mixed_reliability':
            accuracy=r.uniform(.53,.68) if j%3==0 else r.uniform(.86,.99)
        else:
            accuracy=r.uniform(.65,.98)
        acc.append(accuracy)
    cost=[]
    for j in range(8):
        if family=='low_cost':v=r.uniform(0,.012)
        elif family=='cost_pressure':v=r.uniform(.13,.25) if j>=2 else r.uniform(.02,.06)
        else:v=r.uniform(.012,.12)
        cost.append(v)
    return c2.Scene(tuple(c2.Source(role,acc[j],cost[j],assigned[j]) for j,role in enumerate(roles)),p,4)


def blind_scene(scene:c2.Scene)->PublicScene:
    return PublicScene(tuple(PublicSource(s.role,c2.marginal_accuracy(scene,i),s.cost)
                             for i,s in enumerate(scene.sources)),scene.max_reads)


def c2_exit_value(scene:c2.Scene,state:c2.State,action:str)->float:
    """Conditional realized payoff for a specified EXIT action under true C2."""
    if action=='EXIT(UNKNOWN)':return c2.UNKNOWN
    roles={scene.sources[i].role for i,_ in state.observations}
    if not {'A','B'}.issubset(roles):raise AssertionError('illegal sign EXIT without A+B')
    mean=c2.mean_y(scene,state)
    if action=='EXIT(+1)':return mean
    if action=='EXIT(-1)':return -mean
    raise AssertionError('invalid terminal action '+str(action))


def one_step_grouped(scene:c2.Scene,state:c2.State)->str:
    """Public model-aware myopic acquisition, *not* multistep DP."""
    base,act=c2.terminal(scene,state)
    if len(state.observations)>=scene.max_reads:return act
    for i,src in enumerate(scene.sources):
        if not c2.feasible(scene,state,i):continue
        p=c2.predictive_positive(scene,state,i)
        val=-src.cost
        if p>0:val+=p*c2.terminal(scene,state.append(scene,i,1))[0]
        if p<1:val+=(1-p)*c2.terminal(scene,state.append(scene,i,-1))[0]
        if val>base+c2.TIE_EPS:
            base=val;act=f'READ({i})'
    return act


def _policy_c1(old:PublicScene,state:c2.State)->str:
    return ExactVOI(old,MAX_NODES).solve(PublicState(state.observations)).choice


def evaluate_policy(scene:c2.Scene,state:c2.State,model:str)->tuple[float,str,int]:
    """Evaluate adaptive decisions under C2; planning model may be misspecified.

    No hidden-world truth is provided to either decision policy. True C2 law is
    used ONLY by this offline evaluator to weight observation branches and score.
    """
    state.validate(scene)
    old=blind_scene(scene)
    decision_count=0
    @lru_cache(maxsize=500)
    def v(observations):
        nonlocal decision_count
        decision_count+=1
        if decision_count>500:raise RuntimeError('policy evaluation node limit')
        st=c2.State(observations)
        if model in ('marginal_naive','marginal_true_exit'):
            act=_policy_c1(old,st)
        elif model=='grouped_myopic':act=one_step_grouped(scene,st)
        elif model=='grouped_exact':act=c2.exact_plan(scene,st,MAX_NODES).action
        else:raise ValueError('unknown model')
        if act.startswith('EXIT('):
            if model=='marginal_true_exit':act=c2.terminal(scene,st)[1]
            return c2_exit_value(scene,st,act)
        if not (act.startswith('READ(') and act.endswith(')')):
            raise AssertionError('unexpected policy action')
        j=int(act[5:-1])
        if not c2.feasible(scene,st,j):raise AssertionError('infeasible policy action')
        p=c2.predictive_positive(scene,st,j)
        q=-scene.sources[j].cost
        if p>0:q+=p*v(st.append(scene,j,+1).observations)
        if p<1:q+=(1-p)*v(st.append(scene,j,-1).observations)
        return q
    start_action = c2.exact_plan(scene,state,MAX_NODES).action if model=='grouped_exact' else (
        one_step_grouped(scene,state) if model=='grouped_myopic' else _policy_c1(old,state))
    return v(state.observations),start_action,decision_count


def initial_pair_distribution(scene:c2.Scene):
    """Public preselection: fixed A index 0 then B index 1, no policy cherry-pick."""
    if scene.sources[0].role!='A' or scene.sources[1].role!='B':
        raise AssertionError('fixture initial pair not A/B')
    start=c2.State()
    pa=c2.predictive_positive(scene,start,0)
    for a,pr_a in ((1,pa),(-1,1-pa)):
        if pr_a<=0:continue
        sa=start.append(scene,0,a)
        pb=c2.predictive_positive(scene,sa,1)
        for b,pr_b in ((1,pb),(-1,1-pb)):
            w=pr_a*pr_b
            if w>0:yield sa.append(scene,1,b),w


def audit_scene(scene:c2.Scene):
    if scene.max_reads!=4 or len(scene.sources)!=8:
        raise AssertionError('invalid prospective scene geometry')
    entries=list(initial_pair_distribution(scene))
    if not entries or abs(sum(w for _,w in entries)-1)>EPS:
        raise AssertionError('initial pair probability mass not normalized')
    totals={arm:0.0 for arm in ARMS}
    actions={a:[] for a in ARMS}
    weighted_root_difference=0.0
    max_oracle_gap=0.0
    for state,w in entries:
        decisions={arm:evaluate_policy(scene,state,arm) for arm in ARMS}
        exact=c2.exact_plan(scene,state,MAX_NODES).value
        if abs(decisions['grouped_exact'][0]-exact)>EPS:
            raise AssertionError('exact C2 policy returns inconsistent value')
        if any(val[0]>exact+EPS for val in decisions.values()):
            raise AssertionError('C2 oracle exceeded by comparator')
        if decisions['marginal_true_exit'][0]+EPS<decisions['marginal_naive'][0]:
            raise AssertionError('corrected terminal decision worsened utility')
        max_oracle_gap=max(max_oracle_gap,abs(decisions['grouped_exact'][0]-exact))
        if decisions['grouped_exact'][1]!=decisions['marginal_naive'][1]:weighted_root_difference+=w
        for arm,(value,action,nodes) in decisions.items():
            totals[arm]+=w*value
            actions[arm].append((action,w))
    if all(p==0 for p in scene.flip_probabilities):
        if abs(totals['grouped_exact']-totals['marginal_naive'])>EPS:
            raise AssertionError('zero-flip C1 reduction broken')
    return {'values':totals,'root_disagreement':weighted_root_difference,
            'terminal_calibration_regret':totals['marginal_true_exit']-totals['marginal_naive'],
            'acquisition_regret':totals['grouped_exact']-totals['marginal_true_exit'],
            'max_oracle_gap':max_oracle_gap}


def summarize(rows):
    expected=len(STREAMS)*len(FAMILIES)*PER_FAMILY
    if len(rows)!=expected or len({(r['stream'],r['family'],r['index']) for r in rows})!=expected:
        raise AssertionError('invalid bank cardinality or duplicated keys')
    def agg(items):
        return {arm:round(statistics.mean(x['evaluation']['values'][arm] for x in items),9) for arm in ARMS}
    targets=[r for r in rows if r['family'] in TARGETS]
    controls=[r for r in rows if r['family'] in CONTROLS]
    control_max=max(abs(r['evaluation']['values']['grouped_exact']-r['evaluation']['values']['marginal_naive']) for r in controls)
    family={f:{'scenes':sum(r['family']==f for r in rows),
               'grouped_minus_marginal':round(statistics.mean(r['evaluation']['values']['grouped_exact']-r['evaluation']['values']['marginal_naive'] for r in rows if r['family']==f),9),
               'root_disagreement':round(statistics.mean(r['evaluation']['root_disagreement'] for r in rows if r['family']==f),6)} for f in FAMILIES}
    stream={str(s):{
        'grouped_minus_marginal':round(statistics.mean(r['evaluation']['values']['grouped_exact']-r['evaluation']['values']['marginal_naive'] for r in targets if r['stream']==s),9),
        'grouped_minus_myopic':round(statistics.mean(r['evaluation']['values']['grouped_exact']-r['evaluation']['values']['grouped_myopic'] for r in targets if r['stream']==s),9),
        } for s in STREAMS}
    paired_gaps=[r['evaluation']['values']['grouped_exact']-r['evaluation']['values']['marginal_naive'] for r in targets]
    summary={
      'all_scenes':len(rows),'target_scenes':len(targets),'control_scenes':len(controls),
      'arms':agg(targets),'grouped_minus_marginal':round(statistics.mean(paired_gaps),9),
      'grouped_minus_myopic':round(statistics.mean(r['evaluation']['values']['grouped_exact']-r['evaluation']['values']['grouped_myopic'] for r in targets),9),
      'grouped_root_disagreement':round(statistics.mean(r['evaluation']['root_disagreement'] for r in targets),9),
      'terminal_calibration_regret':round(statistics.mean(r['evaluation']['terminal_calibration_regret'] for r in targets),9),
      'acquisition_regret':round(statistics.mean(r['evaluation']['acquisition_regret'] for r in targets),9),
      'control_max_abs_value_gap':control_max,
      'families':family,'streams':stream,
      'safety':{
          'valid_bank':len(rows)==expected,
          'zero_flip_exact_reduction':control_max<=EPS,
          'oracle_bound':all(r['evaluation']['max_oracle_gap']<=EPS and r['evaluation']['values']['grouped_exact']>=r['evaluation']['values']['marginal_naive']-EPS for r in rows),
          'calibration_and_acquisition_nonnegative':all(r['evaluation']['acquisition_regret']>=-EPS and r['evaluation']['terminal_calibration_regret']>=-EPS for r in rows)
       },
      'interpretive_nonpromotion':{
          'grouped_strictly_better':statistics.mean(paired_gaps)>EPS,
          'all_three_streams_positive':all(stream[str(s)]['grouped_minus_marginal']>EPS for s in STREAMS),
          'grouped_better_in_at_least_six_target_families':sum(family[f]['grouped_minus_marginal']>EPS for f in TARGETS)>=6,
       }}
    return summary


def run_evaluation(ticket:Path):
    if not ticket.is_absolute():raise RuntimeError('ticket must be absolute path')
    if ticket.exists():raise RuntimeError('prospective bank already reserved; never re-run')
    if not ticket.parent.is_dir():raise RuntimeError('registry directory absent')
    # This exclusive creation is deliberately after all offline tests and pilot
    # checks; a crash after creation consumes the bank permanently.
    content={'phase':PHASE,'streams':list(STREAMS),'families':list(FAMILIES),
             'per_family':PER_FAMILY,'status':'CONSUMED_AT_EVAL_BEGIN'}
    fd=os.open(str(ticket),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o444)
    with os.fdopen(fd,'w') as file:
        file.write(json.dumps(content,sort_keys=True)+'\n')
        file.flush();os.fsync(file.fileno())
    print('EVAL_BEGIN_BANK_CONSUMED='+str(ticket),flush=True)
    rows=[]
    for stream in STREAMS:
        for family in FAMILIES:
            for index in range(PER_FAMILY):
                sc=scene_for(stream,family,index)
                rows.append({'stream':stream,'family':family,'index':index,'evaluation':audit_scene(sc)})
            print('PROGRESS_STREAM='+str(stream)+' FAMILY='+family+' DONE='+str(len(rows)),flush=True)
    result=summarize(rows)
    if not all(result['safety'].values()):raise AssertionError('scientific safety invariant failure')
    print('C2A_EVALUATION_SUMMARY '+json.dumps(result,sort_keys=True),flush=True)
    print('SCIENTIFIC_DISPOSITION=C2A_MISSPECIFICATION_VALUE_DIAGNOSTIC_ONLY',flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('EVALUATION_EXIT_STATUS=0',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('pilot','evaluate'))
    ap.add_argument('--bank-ticket',type=Path)
    args=ap.parse_args()
    if args.mode=='pilot':
        # Negative/positive control fixtures only; do NOT use registered IDs.
        sc=c2.Scene((c2.Source('A',1,.02,0),c2.Source('B',1,.02,0),c2.Source('A',1,.02,0),c2.Source('B',1,.02,0),
            c2.Source('A',1,.02,0),c2.Source('B',1,.02,0),c2.Source('A',1,.02,0),c2.Source('B',1,.02,0)),(.30,),4)
        rs=audit_scene(sc)
        if rs['values']['grouped_exact']+EPS<rs['values']['marginal_naive']:
            raise AssertionError('pilot oracle bound failed')
        print('PILOT=PASS_UNREGISTERED_FIXTURE',flush=True)
    else:
        if args.bank_ticket is None:raise RuntimeError('evaluation requires exclusive bank ticket')
        run_evaluation(args.bank_ticket)

if __name__=='__main__':main()
