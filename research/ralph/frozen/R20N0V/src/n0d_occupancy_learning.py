"""R20N0D: single-round frozen-donor occupancy data aggregation.

Exact Q* is a TRAINING-ONLY oracle. The evaluated policy uses only public
metadata, chronological observations, and a frozen 2705-parameter scorer.
Paired scene/world/depth examples isolate occupancy selection, not labels,
starting weights, architecture, optimizer, or gradient-update count.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math
import random
import torch
import torch.nn.functional as TF
from .matched_action_gain import (
    TRAIN_FAMILIES, GainNet, LearnedPolicy, generate_scene, teacher_row,
)
from .n0c_component_objectives import fit_matched
from .n0a_runner import weight_digest
from .trace_bridge import EvidenceTrace
from .rollout_audit import choose, sample_world
from .voi_reference import feasible_after

HISTORICAL_N0C_REGRESSION = {
  11: '998f24c8081ba1b731fc42b374239158f72bc5e782145b212113c0147d80a90a',
  23: 'd2dfd7ff736ade25e9d62078dc3937326fea3729950ab6f63efca8c5152415eb',
  37: '01ba60a091127344caea6c4cf387a75f0b18287e7edeab19e1dda9185c3f6c22',
}
ARMS = ('depth_random','frozen_occupancy')
SCENE_STREAM_OFFSET = 51731027  # disjoint from frozen N0C training scenes
MAX_SCENES=400
MAX_TRAJECTORIES=3
MAX_GROUPS=5000
MAX_ROWS=20000

@dataclass(frozen=True)
class StateGroup:
    x:torch.Tensor
    y:torch.Tensor
    depth:int
    family:str
    def __post_init__(self):
        if (self.x.ndim!=2 or self.x.shape[1]!=22 or self.y.ndim!=1
            or self.x.shape[0]!=self.y.shape[0] or self.x.shape[0]<1):
            raise ValueError('invalid state group dimensions')
        if not (bool(torch.isfinite(self.x).all()) and bool(torch.isfinite(self.y).all())):
            raise ValueError('nonfinite training group')
        if not 0<=self.depth<=4 or self.family not in TRAIN_FAMILIES:
            raise ValueError('invalid group metadata')

@dataclass(frozen=True)
class PairedBank:
    random_groups:tuple[StateGroup,...]
    occupancy_groups:tuple[StateGroup,...]
    donor_read_depths:tuple[int,...]
    random_addresses_changed:int
    def verify(self):
        if not self.random_groups or len(self.random_groups)!=len(self.occupancy_groups):
            raise ValueError('state-group-count mismatch')
        if len(self.random_groups)>MAX_GROUPS:
            raise ValueError('group budget exceeded')
        for a,b in zip(self.random_groups,self.occupancy_groups):
            if a.depth!=b.depth or a.family!=b.family:
                raise AssertionError('state-depth or family mismatch')
        for arm in (self.random_groups,self.occupancy_groups):
            if sum(len(g.y) for g in arm)>MAX_ROWS:raise ValueError('training row budget exceeded')
        if not self.donor_read_depths or any(d<0 or d>4 for d in self.donor_read_depths):
            raise ValueError('missing/invalid donor depths')


def allowed_read_indices(scene,trace):
    state=trace.bayesian_state(scene)
    seen={i for i,_ in trace.events}
    return tuple(i for i in range(len(scene.sources))
                 if i not in seen and feasible_after(scene,state,i))


def trace_pairs(scene,world,donor:LearnedPolicy,rng:random.Random):
    """Return paired traces at precisely the donor's visited depths.

    Both arms consume the same world; only source-address trajectories differ.
    Counterfactual continuation and exact teacher never enter the frozen donor.
    """
    donor_traces=[EvidenceTrace()]
    trace=donor_traces[0]
    actions=[]
    for depth in range(scene.max_reads):
        state=trace.bayesian_state(scene)
        scores=donor.score(scene,trace)
        decision=choose(scene,state,scores,mode='joint_mask')
        if decision.startswith('EXIT('):break
        if not decision.startswith('READ(') or not decision.endswith(')'):
            raise ValueError('invalid donor action')
        i=int(decision[5:-1])
        if i not in allowed_read_indices(scene,trace):raise AssertionError('donor action infeasible')
        actions.append(i)
        trace=trace.append(scene,i,world.signs[i])
        donor_traces.append(trace)
    random_traces=[EvidenceTrace()]
    random_actions=[]
    trace=random_traces[0]
    for depth in range(len(actions)):
        legal=allowed_read_indices(scene,trace)
        if not legal:raise AssertionError('depth-matched random cannot continue')
        i=rng.choice(legal)
        random_actions.append(i)
        trace=trace.append(scene,i,world.signs[i])
        random_traces.append(trace)
    assert len(random_traces)==len(donor_traces)
    return tuple(random_traces),tuple(donor_traces),tuple(random_actions),tuple(actions)


def _group(scene,trace,depth,family):
    rows=teacher_row(scene,trace)
    if not rows:return None
    # Train labels are exact reference Q* advantages, not on-policy Q^pi.
    return StateGroup(torch.stack([x for x,qf,qm in rows]),
                      torch.tensor([qf for x,qf,qm in rows],dtype=torch.float32),depth,family)


def paired_examples(seed:int,donor:GainNet,*,scenes:int=140,trajectories:int=2):
    if not 1<=scenes<=MAX_SCENES or not 1<=trajectories<=MAX_TRAJECTORIES:
        raise ValueError('data-collection budget exceeded')
    if donor.count()!=2705:raise ValueError('unexpected donor parameter count')
    rng=random.Random(seed*9137+47011)
    policy=LearnedPolicy(donor)
    random_groups=[];occupancy_groups=[];depths=[];changed=0
    for j in range(scenes):
        family=TRAIN_FAMILIES[j%len(TRAIN_FAMILIES)]
        scene=generate_scene(seed*123457+j*6491+SCENE_STREAM_OFFSET,family)
        for rep in range(trajectories):
            world=sample_world(scene,rng)
            random_path,donor_path,rand_actions,donor_actions=trace_pairs(scene,world,policy,rng)
            depths.append(len(donor_actions))
            changed+=sum(i!=j for i,j in zip(rand_actions,donor_actions))
            for depth,(rt,dt) in enumerate(zip(random_path,donor_path)):
                rg=_group(scene,rt,depth,family)
                dg=_group(scene,dt,depth,family)
                if (rg is None)!=(dg is None):
                    raise AssertionError('depth-matched states lack aligned teacher groups')
                if rg is not None:
                    random_groups.append(rg)
                    occupancy_groups.append(dg)
                if len(random_groups)>MAX_GROUPS:raise RuntimeError('group limit reached')
                if sum(len(g.y) for g in random_groups)>MAX_ROWS or sum(len(g.y) for g in occupancy_groups)>MAX_ROWS:
                    raise RuntimeError('row limit reached')
    bank=PairedBank(tuple(random_groups),tuple(occupancy_groups),tuple(depths),changed)
    bank.verify()
    return bank


def fit_occupancy(seed:int,donor:GainNet,bank:PairedBank,*,updates:int=120,
                  groups_per_batch:int=24,report:bool=False):
    if not 1<=updates<=400 or not 1<=groups_per_batch<=32:
        raise ValueError('training budget exceeded')
    bank.verify()
    torch.set_num_threads(1)
    old_digest=weight_digest(donor)
    initial={k:v.detach().clone() for k,v in donor.state_dict().items()}
    models={arm:GainNet() for arm in ARMS}
    optimizers={}
    for arm,m in models.items():
        m.load_state_dict(initial)
        optimizers[arm]=torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=0.)
    generator=torch.Generator().manual_seed(seed*739+5213)
    for update in range(updates):
        ids=torch.randint(0,len(bank.random_groups),(groups_per_batch,),generator=generator).tolist()
        for arm in ARMS:
            groups=bank.random_groups if arm=='depth_random' else bank.occupancy_groups
            net=models[arm]
            # Mean per-state loss: identical number and depth/family composition
            # of states, but intentionally different candidate addresses.
            loss=torch.stack([TF.smooth_l1_loss(net(groups[j].x),groups[j].y)
                              for j in ids]).mean()
            opt=optimizers[arm]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step()
        if report and ((update+1)%max(1,updates//4)==0 or update+1==updates):
            print('TRAIN_N0D seed=%d updates=%d/%d paired_groups=%d depth_random_rows=%d frozen_occupancy_rows=%d'%(seed,update+1,updates,len(bank.random_groups),sum(len(g.y) for g in bank.random_groups),sum(len(g.y) for g in bank.occupancy_groups)),flush=True)
    for m in models.values():m.eval()
    if weight_digest(donor)!=old_digest:raise AssertionError('donor weights mutated')
    return models


def reconstruct_donor(seed:int, *,scenes:int=140,trajectories:int=2,updates:int=240,
                      groups_per_batch:int=24,check_historical:bool=True,report:bool=False):
    if check_historical and (seed not in HISTORICAL_N0C_REGRESSION or
                             (scenes,trajectories,updates,groups_per_batch)!=(140,2,240,24)):
        raise ValueError('historical reconstruction contract mismatch')
    models,meta=fit_matched(seed,scenes=scenes,trajectories=trajectories,
                             updates=updates,groups_per_batch=groups_per_batch,report=report)
    donor=models['regression']
    digest=weight_digest(donor)
    if check_historical and digest!=HISTORICAL_N0C_REGRESSION[seed]:
        raise AssertionError('historical trained R20N0C regression hash mismatch: '+digest)
    return donor,meta,digest


def bank_meta(bank:PairedBank):
    hist=Counter(g.depth for g in bank.random_groups)
    return dict(paired_groups=len(bank.random_groups),
                depth_random_rows=sum(len(g.y) for g in bank.random_groups),
                frozen_occupancy_rows=sum(len(g.y) for g in bank.occupancy_groups),
                donor_read_mean=sum(bank.donor_read_depths)/len(bank.donor_read_depths),
                addresses_changed=bank.random_addresses_changed,
                depth_hist={str(i):hist.get(i,0) for i in range(5)})
