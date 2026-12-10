"""R20N0A: matched one-step vs full-horizon READ advantage distillation.

SYNTHETIC PILOT ONLY. ExactVOI is an offline teacher, never a runtime policy.
The runtime receives only public source metadata and observed signs. The
synthetic analytical terminal rule is disclosed and matched across both arms.
No native R20L/R20C weight integration is claimed.
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass
from typing import Literal
import torch
from torch import nn
import torch.nn.functional as TF
from .voi_reference import (PublicScene,PublicSource,PublicState,ExactVOI,
                            expected_terminal,posterior,predictive_sign_probability,
                            feasible_after)
from .trace_bridge import EvidenceTrace
from .rollout_audit import Scores,choose,HiddenWorld,sample_world,terminal_reward

FAMILIES=('strong','weak','expensive','conflict','forced_AAAB','mixed','redundant','held_n6')
TRAIN_FAMILIES=('strong','weak','expensive','conflict','forced_AAAB','mixed','redundant')
F=22
MAX_SAMPLES=15000


def generate_scene(seed:int,family:str,*,n:int|None=None)->PublicScene:
    if family not in FAMILIES: raise ValueError('invalid scene family')
    rng=random.Random(seed)
    n = (6 if family=='held_n6' else 4) if n is None else n
    if n not in (4,6):raise ValueError('pilot supports n=4/6')
    if family=='redundant':roles=['A']*n
    elif family=='forced_AAAB':roles=['A']*(n-1)+['B']
    elif family=='conflict':roles=(['A','B']*(n//2))
    else:roles=['A','B']+(['A','B'] if n==4 else ['A','B','N','N'])
    rng.shuffle(roles)
    reliability={
      'strong':(.90,.99),'weak':(.54,.64),'expensive':(.85,.98),
      'conflict':(.70,.94),'forced_AAAB':(.83,.96),'mixed':(.56,.98),
      'redundant':(.82,.96),'held_n6':(.55,.99)
    }[family]
    cost={'strong':.045,'weak':.045,'expensive':.16,'conflict':.045,
          'forced_AAAB':.045,'mixed':.045,'redundant':.045,'held_n6':.045}[family]
    return PublicScene(tuple(PublicSource(r,rng.uniform(*reliability),cost) for r in roles),max_reads=4)


def features(scene:PublicScene,trace:EvidenceTrace,index:int)->torch.Tensor:
    """All 22 features are public, deterministic, permutation-compatible."""
    state=trace.bayesian_state(scene)
    if index in {j for j,_ in state.observations} or not 0<=index<len(scene.sources):
        raise ValueError('only unread candidate sources allowed')
    src=scene.sources[index]
    available=[(j,s) for j,s in enumerate(scene.sources) if j not in {i for i,_ in state.observations}]
    a_count=sum(scene.sources[j].role=='A' for j,_ in state.observations)
    b_count=sum(scene.sources[j].role=='B' for j,_ in state.observations)
    a_left=sum(s.role=='A' for _,s in available)
    b_left=sum(s.role=='B' for _,s in available)
    highest_a=max((s.reliability for _,s in available if s.role=='A'),default=.5)
    highest_b=max((s.reliability for _,s in available if s.role=='B'),default=.5)
    ma,mb,prod=posterior(scene,state)
    same_role=sum(s.role==src.role for _,s in available)
    relrank=sum(s.role==src.role and s.reliability>src.reliability for _,s in available)
    vals=[
      len(trace.events)/4.,(4-len(trace.events))/4.,len(scene.sources)/16.,
      a_count/4.,b_count/4.,a_left/6.,b_left/6.,
      float(a_count>0),float(b_count>0),
      ma,mb,prod,
      float(src.role=='A'),float(src.role=='B'),float(src.role=='N'),
      src.reliability,src.cost/.16,
      highest_a,highest_b,
      same_role/6.,relrank/6.,
      float(feasible_after(scene,state,index))]
    assert len(vals)==F
    x=torch.tensor(vals,dtype=torch.float32)
    if not bool(torch.isfinite(x).all()):raise ValueError('nonfinite features')
    return x


def one_step_q(scene:PublicScene,state:PublicState,index:int)->float:
    """One read followed by optimal *immediate* EXIT, no later reads."""
    if not feasible_after(scene,state,index):raise ValueError('infeasible candidate')
    p=predictive_sign_probability(scene,state,index)
    pos=expected_terminal(scene,state.append(scene,index,+1))[0]
    neg=expected_terminal(scene,state.append(scene,index,-1))[0]
    return -scene.sources[index].cost + p*pos+(1-p)*neg


def teacher_row(scene:PublicScene,trace:EvidenceTrace):
    st=trace.bayesian_state(scene)
    decision=ExactVOI(scene,max_nodes=12000).solve(st)
    stop=decision.exit_value
    qstar=dict(decision.read_q)
    out=[]
    for i in sorted(qstar):
        out.append((features(scene,trace,i),float(qstar[i]-stop),float(one_step_q(scene,st,i)-stop)))
    return out


def training_examples(seed:int,scenes:int=100,trajectories:int=2):
    if not 1<=scenes<=1000 or not 1<=trajectories<=4:raise ValueError('training data budget')
    rng=random.Random(seed+813)
    xs=[]; full=[]; myopic=[]
    families=list(TRAIN_FAMILIES)
    for j in range(scenes):
        fam=families[j%len(families)]
        scene=generate_scene(seed*123457+j*6491,fam)
        for rep in range(trajectories):
            world=sample_world(scene,rng)
            trace=EvidenceTrace()
            for depth in range(scene.max_reads+1):
                for x,qf,qm in teacher_row(scene,trace):
                    xs.append(x); full.append(qf); myopic.append(qm)
                    if len(xs)>MAX_SAMPLES:raise RuntimeError('max training rows exceeded')
                legal=[i for i in range(len(scene.sources)) if i not in {k for k,_ in trace.events} and feasible_after(scene,trace.bayesian_state(scene),i)]
                if not legal or depth==scene.max_reads:break
                i=rng.choice(legal)
                trace=trace.append(scene,i,world.signs[i])
    return torch.stack(xs),torch.tensor(full,dtype=torch.float32),torch.tensor(myopic,dtype=torch.float32)


class GainNet(nn.Module):
    """Small shared read scorer; EXACTLY same architecture for both teacher arms."""
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(F,48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):
        if x.shape[-1]!=F:raise ValueError('wrong feature dimension')
        return self.layers(x).squeeze(-1)
    def count(self):return sum(p.numel() for p in self.parameters())


class LearnedPolicy:
    def __init__(self,model:GainNet):self.model=model.eval()
    def score(self,scene:PublicScene,trace:EvidenceTrace)->Scores:
        st=trace.bayesian_state(scene)
        exit_val,exit_choice=expected_terminal(scene,st)
        idx=[i for i in range(len(scene.sources)) if i not in {j for j,_ in st.observations}]
        if not idx:return Scores((),exit_val,exit_choice)
        data=torch.stack([features(scene,trace,i) for i in idx])
        with torch.no_grad():pred=self.model(data).tolist()
        return Scores(tuple((i,float(exit_val+q)) for i,q in zip(idx,pred)),exit_val,exit_choice)


def fit(seed:int,*,scenes:int=100,trajectories:int=2,updates:int=240,batch_size:int=64,
        report:bool=False):
    if not 1<=updates<=1000 or not 1<=batch_size<=128:raise ValueError('training budget')
    torch.set_num_threads(1)
    x,y_full,y_myopic=training_examples(seed,scenes,trajectories)
    torch.manual_seed(seed*73+59)
    initial=GainNet()
    arms={'myopic':GainNet(),'full_horizon':GainNet()}
    opts={}
    for name,net in arms.items():
        net.load_state_dict(initial.state_dict())
        opts[name]=torch.optim.AdamW(net.parameters(),lr=0.0025,weight_decay=0.0)
    gen=torch.Generator().manual_seed(seed*97+5)
    checkpoint=max(1,updates//4)
    for j in range(updates):
        ids=torch.randint(0,len(x),(batch_size,),generator=gen)
        for name,net in arms.items():
            target=y_full if name=='full_horizon' else y_myopic
            pred=net(x[ids]);loss=F_smooth(pred,target[ids]);op=opts[name]
            op.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0);op.step()
        if report and ((j+1)%checkpoint==0 or j+1==updates):
            print(f'TRAIN seed={seed} update={j+1}/{updates} rows={len(x)} '+
                  f'loss_full={F_smooth(arms["full_horizon"](x[:128]),y_full[:128]).item():.5f} '+
                  f'loss_myopic={F_smooth(arms["myopic"](x[:128]),y_myopic[:128]).item():.5f}',flush=True)
    for net in arms.values():net.eval()
    return arms,len(x)


def F_smooth(x,y):return TF.smooth_l1_loss(x,y)


def public_pair_policy(scene:PublicScene,world:HiddenWorld):
    """Two-read feasible public heuristic; may abstain at root."""
    aset=[i for i,s in enumerate(scene.sources) if s.role=='A']
    bset=[i for i,s in enumerate(scene.sources) if s.role=='B']
    if not aset or not bset or scene.max_reads<2:return .30,0
    a=max(aset,key=lambda i:(scene.sources[i].reliability,-i))
    b=max(bset,key=lambda i:(scene.sources[i].reliability,-i))
    sa,sb=scene.sources[a],scene.sources[b]
    expected=abs((2*sa.reliability-1)*(2*sb.reliability-1))-(sa.cost+sb.cost)
    if expected<=.30+1e-11:return .30,0
    st=PublicState().append(scene,a,world.signs[a]).append(scene,b,world.signs[b])
    _,terminal=expected_terminal(scene,st)
    return terminal_reward(scene,world,st,terminal)-sa.cost-sb.cost,2


def evaluate(arms:dict,*,seed:int,count:int=24,families=FAMILIES):
    if not 2<=count<=256:raise ValueError('eval episode count out of bounds')
    rows=[]
    for fam in families:
        for i in range(count):
            scene=generate_scene(seed*1000003+i*7193+FAMILIES.index(fam)*11047,fam)
            rng=random.Random(seed*991+i*911+FAMILIES.index(fam)*501)
            world=sample_world(scene,rng)
            rec={'family':fam,'episode':i,'seed':seed}
            val,read=public_pair_policy(scene,world)
            rec.update(pair=val,pair_reads=read,unknown=.30)
            for name,net in arms.items():
                pol=LearnedPolicy(net)
                from .trace_bridge import execute_ordered
                reward,actions=execute_ordered(scene,world,EvidenceTrace(),pol,selection_mode='joint_mask')
                rec[name]=reward
                rec[name+'_reads']=sum(a.startswith('READ(') for a in actions)
            rows.append(rec)
    return rows


def aggregate(rows):
    if not rows:raise ValueError('no episodes')
    summary={}
    for fam in FAMILIES:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        summary[fam]={k:sum(r[k] for r in sub)/len(sub) for k in ('full_horizon','myopic','pair','unknown','full_horizon_reads','myopic_reads','pair_reads')}
        summary[fam]['delta_full_vs_myopic']=summary[fam]['full_horizon']-summary[fam]['myopic']
        summary[fam]['delta_full_vs_pair']=summary[fam]['full_horizon']-summary[fam]['pair']
    return summary


def exact_oracle_rollout(scene:PublicScene,world:HiddenWorld)->tuple[float,int,int]:
    """OFFLINE comparator, prohibited from learned policy runtime."""
    st=PublicState()
    future_cost=0.;reads=0;nodes=0
    for _ in range(scene.max_reads+1):
        decision=ExactVOI(scene,max_nodes=12000).solve(st)
        nodes+=decision.visited_states
        if decision.choice.startswith('EXIT('):
            return terminal_reward(scene,world,st,decision.choice)-future_cost,reads,nodes
        i=int(decision.choice[5:-1]);reads+=1
        future_cost+=scene.sources[i].cost
        st=st.append(scene,i,world.signs[i])
    raise RuntimeError('oracle exceeded read budget')


def root_attribution(scene:PublicScene,arms:dict)->dict:
    """Root action error versus offline V*, no hidden sign and no future rollout."""
    oracle=ExactVOI(scene,max_nodes=12000).solve(PublicState())
    q=dict(oracle.read_q)
    result={}
    for name,model in arms.items():
        scores=LearnedPolicy(model).score(scene,EvidenceTrace())
        decision=choose(scene,PublicState(),scores,mode='joint_mask')
        best_oracle_read=max(q.values(),default=oracle.exit_value)
        profitable=best_oracle_read > oracle.exit_value+1e-10
        selected_oracle_value=(q[int(decision[5:-1])] if decision.startswith('READ(')
                               else oracle.exit_value)
        result[name+'_root_action_regret']=oracle.value-selected_oracle_value
        result[name+'_premature_exit']=int(not decision.startswith('READ(') and profitable)
        result[name+'_overread']=int(decision.startswith('READ(') and not profitable)
        result[name+'_wrong_address']=int(decision.startswith('READ(') and
             selected_oracle_value < best_oracle_read-1e-10)
        result[name+'_root_pred_max_gain']=max((v-scores.exit_value for _,v in scores.read_values),default=float('-inf'))
    result['oracle_root_gain']=oracle.value-oracle.exit_value
    return result


def extended_evaluate(arms,*,seed:int,count:int=24,families=FAMILIES)->list[dict]:
    if not 2<=count<=256:raise ValueError('eval count out of bounds')
    from .trace_bridge import execute_ordered
    policies={name:LearnedPolicy(model) for name,model in arms.items()}
    rows=[]
    for fam in families:
        for i in range(count):
            scene=generate_scene(seed*1000003+i*7193+FAMILIES.index(fam)*11047,fam)
            rng=random.Random(seed*991+i*911+FAMILIES.index(fam)*501)
            world=sample_world(scene,rng)
            pair,pr=public_pair_policy(scene,world)
            oracle,orr,onodes=exact_oracle_rollout(scene,world)
            row={'family':fam,'seed':seed,'episode':i,'pair':pair,'pair_reads':pr,
                 'oracle':oracle,'oracle_reads':orr,'oracle_nodes':onodes,'unknown':.3}
            for name,policy in policies.items():
                ret,actions=execute_ordered(scene,world,EvidenceTrace(),policy,selection_mode='joint_mask')
                row[name]=ret;row[name+'_reads']=sum(x.startswith('READ(') for x in actions)
            row.update(root_attribution(scene,arms))
            rows.append(row)
    return rows


def summary_extended(rows):
    from math import sqrt
    if not rows:raise ValueError('no results')
    by={}
    for fam in FAMILIES:
        r=[x for x in rows if x['family']==fam]
        if not r:continue
        keys=('myopic','full_horizon','pair','oracle','unknown',
              'myopic_reads','full_horizon_reads','pair_reads','oracle_reads',
              'full_horizon_root_action_regret','myopic_root_action_regret',
              'full_horizon_premature_exit','full_horizon_overread','full_horizon_wrong_address')
        z={k:sum(x[k] for x in r)/len(r) for k in keys}
        deltas=[x['full_horizon']-x['myopic'] for x in r]
        diffs=[x['full_horizon']-x['pair'] for x in r]
        z['delta_vs_myopic']=sum(deltas)/len(deltas)
        z['delta_vs_pair']=sum(diffs)/len(diffs)
        z['count']=len(r)
        if len(deltas)>1:
            mu=z['delta_vs_myopic'];var=sum((v-mu)**2 for v in deltas)/(len(deltas)-1)
            z['paired_ci95']=(mu-1.96*sqrt(var/len(deltas)),mu+1.96*sqrt(var/len(deltas)))
        by[fam]=z
    return by


def executed_depth_regret(scene:PublicScene,world:HiddenWorld,policy:LearnedPolicy):
    """Offline on-policy depth regret under Q*, conditioned on visited public states.

    Unlike exact policy-regret expectation, a single realized path has stochastic
    residuals; do not assert per-episode telescoping identity.
    """
    trace=EvidenceTrace()
    regrets=[]
    for depth in range(scene.max_reads+1):
        state=trace.bayesian_state(scene)
        oracle=ExactVOI(scene,max_nodes=12000).solve(state)
        choice=choose(scene,state,policy.score(scene,trace),mode='joint_mask')
        if choice.startswith('READ('):
            idx=int(choice[5:-1]);qd=dict(oracle.read_q)
            if idx not in qd:raise ValueError('policy selected infeasible read')
            regret=oracle.value-qd[idx]
            overread=(oracle.exit_value>=oracle.value-1e-10)
            premature=False
        else:
            idx=-1
            regret=oracle.value-oracle.exit_value
            overread=False
            premature=(regret>1e-10)
        if regret < -1e-8:raise AssertionError('negative oracle action regret')
        regrets.append({'depth':depth,'regret':max(0.,regret),'overread':int(overread),
                        'premature_exit':int(premature),'action':choice})
        if idx==-1:return regrets
        trace=trace.append(scene,idx,world.signs[idx])
    raise RuntimeError('no terminal inside budget')


def inspected_evaluate(arms,*,seed:int,count:int=24,families=FAMILIES)->list[dict]:
    rows=extended_evaluate(arms,seed=seed,count=count,families=families)
    policy={name:LearnedPolicy(net) for name,net in arms.items()}
    for row in rows:
        fam=row['family'];i=row['episode']
        scene=generate_scene(seed*1000003+i*7193+FAMILIES.index(fam)*11047,fam)
        rng=random.Random(seed*991+i*911+FAMILIES.index(fam)*501)
        world=sample_world(scene,rng)
        for name,pol in policy.items():
            buckets=executed_depth_regret(scene,world,pol)
            row[name+'_depth_regrets']=tuple((b['depth'],b['regret']) for b in buckets)
            row[name+'_later_regret']=sum(b['regret'] for b in buckets if b['depth']>0)
            row[name+'_later_overread']=sum(b['overread'] for b in buckets if b['depth']>0)
    return rows
