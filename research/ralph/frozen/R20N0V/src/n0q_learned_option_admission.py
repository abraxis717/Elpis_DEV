"""R20N0Q: bounded, offline policy-relative option-value distillation.

Scientific boundaries:
- Targets are paired Monte Carlo option-minus-baseline realized rewards on OFFLINE worlds.
- All inference features are public scene metadata or historical model root scores.
- The already-qualified N exclusion and count>=8 public support boundary remain hard.
- The frozen R20N0O information-count policy is a reference; neither it nor the
  original frozen historical 2,705-parameter READ/EXIT scorer is modified.
- No offline value oracle, hidden signs or sampled worlds enter runtime scoring.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import math,random,statistics
import torch
from torch import nn
from .voi_reference import PublicScene,PublicSource
from .trace_bridge import EvidenceTrace,execute_ordered
from .rollout_audit import sample_world,choose
from .matched_action_gain import LearnedPolicy,public_pair_policy
from .n0g_neutral_dominance import NoNeutralReads,neutral_stats
from .n0m_two_read_option import PublicOption,public_pair_indices
from .n0o_selective_admission import eligible, policies, scene_for

F=14
TRAIN_SEED_OFFSET=7919931
TRAIN_FAMILIES=('n6_iid_alias','n7_informative','n8_informative','n9_informative',
                'n10_informative','n12_informative','n16_informative',
                'n10_expensive','n8_one_neutral','n16_neutral_twelve')
TRAIN_SCENES_PER_FAMILY=24
TRAIN_WORLDS_PER_SCENE=12
TRAIN_UPDATES=160
TRAIN_BATCH=48
CONSERVATIVE_MARGIN=.015
EVAL_SEEDS={11:13109111,23:13209223,37:13309337}
EVAL_COUNT=96
TARGETS=('n8_informative','n9_informative','n10_informative','n11_informative',
         'n12_informative','n13_informative','n16_informative')
CONTROLS=('n6_iid_alias','n7_informative','n10_expensive','n8_one_neutral',
          'n16_neutral_twelve','weak_negative','redundant_negative')
FAMILIES_Q=(*TARGETS,*CONTROLS)
ARMS=('learned_guard','info_gate','student_raw','student_conservative','pair')


def scene_q(seed:int,family:str)->PublicScene:
    if type(seed) is not int or seed<0:raise ValueError('bad scene seed')
    if family in ('n11_informative','n13_informative'):
        n=int(family.split('_')[0][1:]);rng=random.Random(seed)
        roles=['A']*(n//2)+['B']*(n-n//2)
        src=[PublicSource(r,rng.uniform(.55,.99),.045) for r in roles]
        rng.shuffle(src)
        return PublicScene(tuple(src),max_reads=4)
    return scene_for(seed,family)


def features(scene:PublicScene,base:object)->torch.Tensor:
    """14 bounded, public-only ex-ante option features; no hidden world."""
    src=scene.sources
    A=[s for s in src if s.role=='A'];B=[s for s in src if s.role=='B'];I=A+B
    pair=public_pair_indices(scene)
    pair_margin=(pair[2]-.30) if pair is not None else -1.
    root=EvidenceTrace(); st=root.bayesian_state(scene)
    scores=base.score(scene,root);scores.validate(scene,st)
    reads=[float(v) for _,v in scores.read_values]
    best=max(reads,default=float(scores.exit_value))
    root_margin=best-float(scores.exit_value)
    r=[s.reliability for s in I]; c=[s.cost for s in I]
    vals=(len(src)/16.,len(I)/16.,len(A)/16.,len(B)/16.,
          (len(src)-len(I))/16.,
          max((s.reliability for s in A),default=.5),
          max((s.reliability for s in B),default=.5),
          statistics.mean(r) if r else .5,
          statistics.pstdev(r) if len(r)>1 else 0.,
          statistics.mean(c)/.16 if c else 1.,
          min(c)/.16 if c else 1.,
          max(-1.,min(1.,pair_margin)),
          max(-1.,min(1.,root_margin)),
          float(choose(scene,st,scores,mode='joint_mask').startswith('EXIT(')))
    if len(vals)!=F or not all(math.isfinite(x) for x in vals):raise AssertionError('nonfinite features')
    return torch.tensor(vals,dtype=torch.float32)


class OptionValueNet(nn.Module):
    """Compact, independent scalar option-advantage head (257 parameters)."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(F,16),nn.Tanh(),nn.Linear(16,1))
    def forward(self,x):
        if x.shape[-1]!=F:raise ValueError('invalid option features')
        return self.net(x).squeeze(-1)
    def count(self):return sum(p.numel() for p in self.parameters())


@dataclass(frozen=True)
class LearnedOptionGate:
    base:object
    option:object
    selector:OptionValueNet
    threshold:float=0.
    def __post_init__(self):
        if not math.isfinite(self.threshold) or not 0<=self.threshold<=.05:
            raise ValueError('option gate threshold out of frozen bounds')
    def admitted(self,scene:PublicScene)->bool:
        # Hard public support condition retains exact n6/n7/neutral-heavy parity.
        if not eligible(scene,'info'):return False
        x=features(scene,self.base)
        with torch.no_grad():v=float(self.selector(x).item())
        if not math.isfinite(v):raise ValueError('nonfinite predicted option advantage')
        return v>self.threshold
    def score(self,scene:PublicScene,trace:EvidenceTrace):
        trace.validate(scene)
        return (self.option if self.admitted(scene) else self.base).score(scene,trace)


def policies_q(model,selector):
    existing=policies(model)
    base=existing['learned_guard']
    option=PublicOption(base,root=True,pair_start=True,completion=True)
    return {**{a:existing[a] for a in ('learned_guard','info_gate')},
            'student_raw':LearnedOptionGate(base,option,selector,0.),
            'student_conservative':LearnedOptionGate(base,option,selector,CONSERVATIVE_MARGIN)}


def offline_training_bank(model,trained_seed:int,*,scenes_per_family=TRAIN_SCENES_PER_FAMILY,
                          worlds_per_scene=TRAIN_WORLDS_PER_SCENE):
    if trained_seed not in EVAL_SEEDS:raise ValueError('unknown historical trained seed')
    if type(scenes_per_family) is not int or not 2<=scenes_per_family<=TRAIN_SCENES_PER_FAMILY:raise ValueError('scene budget')
    if type(worlds_per_scene) is not int or not 2<=worlds_per_scene<=TRAIN_WORLDS_PER_SCENE:raise ValueError('world budget')
    p=policies(model);base=p['learned_guard'];option=p['always_option']
    xs=[];ys=[];metadata=[]
    for fidx,fam in enumerate(TRAIN_FAMILIES):
        for j in range(scenes_per_family):
            scene_seed=TRAIN_SEED_OFFSET+trained_seed*198491317+fidx*32452843+j*15485867
            scene=scene_q(scene_seed,fam)
            x=features(scene,base)
            r=random.Random(scene_seed*1000003+731)
            diffs=[]
            for _ in range(worlds_per_scene):
                world=sample_world(scene,r)
                reward0,act0=execute_ordered(scene,world,EvidenceTrace(),base,selection_mode='joint_mask')
                reward1,act1=execute_ordered(scene,world,EvidenceTrace(),option,selection_mode='joint_mask')
                if neutral_stats(scene,act0)['neutral_reads'] or neutral_stats(scene,act1)['neutral_reads']:
                    raise AssertionError('neutral action in offline source')
                diffs.append(reward1-reward0)
            xs.append(x);ys.append(statistics.mean(diffs))
            metadata.append((fam,int(eligible(scene,'info')),len(scene.sources)))
    return torch.stack(xs),torch.tensor(ys,dtype=torch.float32),tuple(metadata)


def train_selector(trained_seed:int,x:torch.Tensor,y:torch.Tensor,*,updates=TRAIN_UPDATES,batch=TRAIN_BATCH):
    if trained_seed not in EVAL_SEEDS:raise ValueError('invalid historical seed')
    if type(updates) is not int or not 1<=updates<=TRAIN_UPDATES:raise ValueError('update bound')
    if type(batch) is not int or not 2<=batch<=TRAIN_BATCH:raise ValueError('batch bound')
    if x.ndim!=2 or x.shape[1]!=F or x.shape[0]!=y.numel() or x.shape[0]>300 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('training bank dimensions/validity')
    torch.manual_seed(trained_seed*2003+911)
    net=OptionValueNet();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=0.)
    gen=torch.Generator().manual_seed(trained_seed*2003+1013)
    net.train()
    for update in range(updates):
        ix=torch.randint(0,len(y),(batch,),generator=gen)
        pred=net(x[ix]);loss=torch.nn.functional.smooth_l1_loss(pred,y[ix],beta=.1)
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
    net.eval()
    with torch.no_grad():
        pred=net(x).flatten()
    return net,{
        'rows':len(y),'updates':updates,'parameters':net.count(),
        'target_mean':float(y.mean()),'target_positive_fraction':float((y>0).float().mean()),
        'pred_mean':float(pred.mean()),
        'pred_positive_fraction':float((pred>0).float().mean()),
        'mse':float(((pred-y)**2).mean()),
        'prediction_std':float(pred.std()),
    }


def fresh_worlds_q(trained_seed:int,family:str,*,count:int=EVAL_COUNT):
    if trained_seed not in EVAL_SEEDS or family not in FAMILIES_Q:raise ValueError('invalid bank')
    if type(count) is not int or not 2<=count<=EVAL_COUNT:raise ValueError('count outside frozen bounds')
    base=EVAL_SEEDS[trained_seed];fi=FAMILIES_Q.index(family)
    for j in range(count):
        scene_seed=base*15485867+fi*32452843+j*49979687+21017
        world_seed=base*1000003+fi*1000033+j*1000211+21119
        scene=scene_q(scene_seed,family)
        world=sample_world(scene,random.Random(world_seed))
        yield j,scene,world


def evaluate_panel_q(model,selector,trained_seed:int,family:str,*,count:int=EVAL_COUNT):
    p=policies_q(model,selector)
    rows=[]
    for episode,scene,world in fresh_worlds_q(trained_seed,family,count=count):
        pair,_=public_pair_policy(scene,world)
        row={'trained_seed':trained_seed,'family':family,'episode':episode,'pair':pair,
             'n_informative':sum(s.role in ('A','B') for s in scene.sources),
             'eligible_info':int(eligible(scene,'info')),
             'student_admitted':int(p['student_raw'].admitted(scene)),
             'conservative_admitted':int(p['student_conservative'].admitted(scene))}
        for arm,policy in p.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),policy,selection_mode='joint_mask')
            stat=neutral_stats(scene,actions)
            if stat['neutral_reads']!=0 or stat['total_reads']>4 or not math.isfinite(reward):raise AssertionError('runtime invariant')
            row[arm]=reward;row[arm+'_reads']=stat['total_reads'];row[arm+'_root']=actions[0]
        if not row['eligible_info']:
            for arm in ('info_gate','student_raw','student_conservative'):
                if any(row[arm+s]!=row['learned_guard'+s] for s in ('','_reads','_root')):
                    raise AssertionError('public support guard violated')
        row['delta_vs_base']=row['student_conservative']-row['learned_guard']
        row['delta_vs_fixed']=row['student_conservative']-row['info_gate']
        rows.append(row)
    return rows


def summarize_q(rows):
    out={}
    for fam in FAMILIES_Q:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        z={'n':len(sub),'n_informative':sub[0]['n_informative'],
           'eligible_info':statistics.mean(r['eligible_info'] for r in sub),
           'student_admitted':statistics.mean(r['student_admitted'] for r in sub),
           'conservative_admitted':statistics.mean(r['conservative_admitted'] for r in sub)}
        for name in ARMS:
            z[name]=statistics.mean(r[name] for r in sub)
            if name!='pair':z[name+'_reads']=statistics.mean(r[name+'_reads'] for r in sub)
        z['gain_vs_baseline']=z['student_conservative']-z['learned_guard']
        z['gain_vs_fixed']=z['student_conservative']-z['info_gate']
        z['fixed_gain']=z['info_gate']-z['learned_guard']
        z['pair_gap']=z['student_conservative']-z['pair']
        out[fam]=z
    return out


def frozen_gates_q(s:dict,per_seed:dict,historical_ok:bool,weights_ok:bool,*,selector_difference:float):
    if set(s)!=set(FAMILIES_Q) or set(per_seed)!=set(EVAL_SEEDS):raise ValueError('incomplete study')
    target=[s[f] for f in TARGETS]
    mean=lambda key:statistics.mean(v[key] for v in target)
    return {
       'historical_n0i_weights_3of3':bool(historical_ok),
       'both_model_weights_immutable':bool(weights_ok),
       'n6_n7_exact_nonintervention': all(s[f][a]==s[f]['learned_guard'] for f in ('n6_iid_alias','n7_informative') for a in ('student_raw','student_conservative')),
       'weak_redundant_abstain':all(s[f]['student_conservative']>=.299 for f in ('weak_negative','redundant_negative')),
       'n16_neutral_exact_nonintervention':s['n16_neutral_twelve']['student_conservative']==s['n16_neutral_twelve']['learned_guard'],
       'n10_expensive_nonregression':s['n10_expensive']['gain_vs_fixed']>=-.02,
       'n8_one_neutral_nonregression':s['n8_one_neutral']['gain_vs_fixed']>=-.02,
       'mean_gain_vs_baseline_ge_0_025':mean('gain_vs_baseline')>=.025,
       'mean_gain_vs_fixed_ge_0_005':mean('gain_vs_fixed')>=.005,
       'seed_gains_vs_fixed_positive_2of3':sum(v>0 for v in per_seed.values())>=2,
       'target_wins_vs_fixed_ge_4of7':sum(v['gain_vs_fixed']>0 for v in target)>=4,
       'n16_gain_vs_baseline_ge_0_10':s['n16_informative']['gain_vs_baseline']>=.10,
       'n16_gap_vs_pair_ge_minus_0_12':s['n16_informative']['pair_gap']>=-.12,
       'worst_target_regression_vs_fixed_ge_minus_0_025':min(v['gain_vs_fixed'] for v in target)>=-.025,
       'selector_nontrivial_vs_fixed_ge_0_025':selector_difference>=.025,
    }
