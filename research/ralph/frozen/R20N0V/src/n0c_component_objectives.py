"""R20N0C: matched per-state ranking and READ/EXIT gate supervision.

Synthetic experimental branch only. The offline finite-horizon Q* teacher generates
training labels; it is not imported or called by the execution policy. All
candidate scores use the frozen R20N0A 22-feature/2705-param GainNet.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import random
import torch
from torch import nn
import torch.nn.functional as F
from .matched_action_gain import (
    GainNet, TRAIN_FAMILIES, generate_scene, teacher_row,
    training_examples, LearnedPolicy, F as NUM_FEATURES,
)
from .trace_bridge import EvidenceTrace
from .rollout_audit import sample_world

ARMS = ('regression', 'address', 'gate', 'joint')
RANK_WEIGHT = 0.15
GATE_WEIGHT = 0.15
LOGIT_TEMPERATURE = 0.10
MAX_GROUPS = 8000
MAX_ROWS = 15000

@dataclass(frozen=True)
class Group:
    start: int
    end: int
    def __post_init__(self):
        if self.start < 0 or self.end <= self.start: raise ValueError('empty/invalid group')


def grouped_examples(seed:int, scenes:int=140, trajectories:int=2):
    """Byte/exact-tensor parity with frozen R20N0A training_examples()."""
    if not 1 <= scenes <= 1000 or not 1 <= trajectories <= 4:
        raise ValueError('training budget out of bounds')
    rng=random.Random(seed+813)
    xs=[]; yf=[]; ym=[];groups=[]
    for j in range(scenes):
        fam=TRAIN_FAMILIES[j%len(TRAIN_FAMILIES)]
        scene=generate_scene(seed*123457+j*6491,fam)
        for rep in range(trajectories):
            world=sample_world(scene,rng)
            trace=EvidenceTrace()
            for depth in range(scene.max_reads+1):
                start=len(xs)
                for x,qf,qm in teacher_row(scene,trace):
                    xs.append(x);yf.append(qf);ym.append(qm)
                    if len(xs)>MAX_ROWS:raise RuntimeError('training row budget exceeded')
                if len(xs)>start:
                    groups.append(Group(start,len(xs)))
                    if len(groups)>MAX_GROUPS:raise RuntimeError('training group budget exceeded')
                state=trace.bayesian_state(scene)
                from .voi_reference import feasible_after
                legal=[i for i in range(len(scene.sources)) if i not in {k for k,_ in trace.events} and feasible_after(scene,state,i)]
                if not legal or depth==scene.max_reads:break
                i=rng.choice(legal)
                trace=trace.append(scene,i,world.signs[i])
    if not xs or not groups:raise ValueError('no training examples')
    x=torch.stack(xs)
    y=torch.tensor(yf,dtype=torch.float32)
    my=torch.tensor(ym,dtype=torch.float32)
    if not all(math.isfinite(v) for v in yf):raise ValueError('nonfinite teacher')
    return x,y,my,tuple(groups)


def verify_group_parity(seed:int, scenes:int=4,trajectories:int=2):
    x,y,m,groups=grouped_examples(seed,scenes,trajectories)
    ox,oy,om=training_examples(seed,scenes,trajectories)
    if not (torch.equal(x,ox) and torch.equal(y,oy) and torch.equal(m,om)):
        raise AssertionError('grouped training examples drifted from frozen parent')
    if sum(g.end-g.start for g in groups)!=len(x):raise AssertionError('groups do not partition data')
    if any(a.end!=b.start for a,b in zip(groups,groups[1:])):raise AssertionError('gap in groups')
    return len(x),len(groups)


def head_losses(pred:torch.Tensor, truth:torch.Tensor):
    """Three independently inspectable scalar losses, all based on public Q* labels."""
    if pred.ndim!=1 or pred.shape!=truth.shape or pred.numel()<1:
        raise ValueError('invalid prediction group')
    if not bool(torch.isfinite(pred).all()) or not bool(torch.isfinite(truth).all()):
        raise ValueError('nonfinite prediction/teacher')
    # Average absolute advantage correctness; original R20N0A objective.
    regression=F.smooth_l1_loss(pred,truth)
    # Address: relative ordering of feasible actions, invariant to constant shift.
    if len(pred)>1:
        delta_p=pred[:,None]-pred[None,:]
        delta_t=truth[:,None]-truth[None,:]
        upper=torch.triu_indices(len(pred),len(pred),offset=1)
        margin=F.smooth_l1_loss(delta_p[upper[0],upper[1]],delta_t[upper[0],upper[1]])
        meaningful=(delta_t[upper[0],upper[1]].abs() > 1e-4)
        if bool(meaningful.any()):
            ranks=(delta_t[upper[0],upper[1]][meaningful].sign()
                   *delta_p[upper[0],upper[1]][meaningful]) / LOGIT_TEMPERATURE
            order=F.softplus(-ranks).mean()
        else:
            order=pred.sum()*0.0
        rank=margin+order*0.10
    else:
        rank=pred.sum()*0.0
    # Gate: measure whether BEST feasible read is profitable against EXIT (zero).
    max_pred=pred.max();max_true=truth.max()
    signed=F.binary_cross_entropy_with_logits(max_pred/LOGIT_TEMPERATURE,
                                                 (max_true>0).to(pred.dtype))
    gate=F.smooth_l1_loss(max_pred,max_true)+signed*0.10
    return regression,rank,gate


def objective(pred, truth, arm:str):
    if arm not in ARMS:raise ValueError('unknown training arm')
    base,rank,gate=head_losses(pred,truth)
    if arm in ('address','joint'):base=base+RANK_WEIGHT*rank
    if arm in ('gate','joint'):base=base+GATE_WEIGHT*gate
    return base


def fit_matched(seed:int, *, scenes:int=140,trajectories:int=2,
                updates:int=240,groups_per_batch:int=24, report:bool=False):
    if not 1<=updates<=1000 or not 1<=groups_per_batch<=32:
        raise ValueError('invalid train budget')
    torch.set_num_threads(1)
    x,y,_,groups=grouped_examples(seed,scenes,trajectories)
    # Independent datastream parity against the frozen R20N0A generator.
    frozen_x,frozen_y,_=training_examples(seed,scenes,trajectories)
    if not torch.equal(x,frozen_x) or not torch.equal(y,frozen_y):
        raise AssertionError('training input drift')
    torch.manual_seed(seed*73+59)
    initial=GainNet()
    arms={k:GainNet() for k in ARMS}
    optimizers={}
    for k,net in arms.items():
        net.load_state_dict(initial.state_dict())
        optimizers[k]=torch.optim.AdamW(net.parameters(),lr=0.0025,weight_decay=0.0)
    gen=torch.Generator().manual_seed(seed*97+5)
    checkpoint=max(1,updates//4)
    for it in range(updates):
        sampled=torch.randint(0,len(groups),(groups_per_batch,),generator=gen).tolist()
        # Identical groups, source examples, initial weights, updates and optimizer.
        # Only objective terms differ. Each group is a full public state.
        offsets=[0]
        indices=[]
        for j in sampled:
            g=groups[j]
            indices.extend(range(g.start,g.end))
            offsets.append(len(indices))
        batch_x=x[indices]
        batch_y=y[indices]
        for arm,net in arms.items():
            predicted=net(batch_x)
            losses=[objective(predicted[a:b],batch_y[a:b],arm)
                    for a,b in zip(offsets,offsets[1:])]
            loss=torch.stack(losses).mean()
            opt=optimizers[arm]
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
        if report and ((it+1)%checkpoint==0 or it+1==updates):
            print('TRAIN_N0C seed=%d updates=%d/%d groups=%d rows=%d loss_reg=%.6f loss_joint=%.6f'%(
                seed,it+1,updates,len(groups),len(x),
                F.smooth_l1_loss(arms['regression'](x[:128]),y[:128]).item(),
                F.smooth_l1_loss(arms['joint'](x[:128]),y[:128]).item()),flush=True)
    for net in arms.values():net.eval()
    return arms,dict(groups=len(groups),rows=len(x),updates=updates,groups_per_batch=groups_per_batch)
