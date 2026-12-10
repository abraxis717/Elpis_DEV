"""R20N0E: Q* versus frozen-donor Q^pi on IDENTICAL ordered public states.

Offline finite-horizon model / frozen-policy evaluator is used only as a
training teacher. Students see public feature vectors, never synthetic truth,
future observations, teacher values, or counterfactual trees at inference.
This is NOT student-policy-consistent, iterative DAgger or native R20L.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math
import random
import torch
import torch.nn.functional as F
from .n0d_occupancy_learning import (
    StateGroup, reconstruct_donor, allowed_read_indices, HISTORICAL_N0C_REGRESSION,
)
from .matched_action_gain import (
    GainNet, LearnedPolicy, TRAIN_FAMILIES, generate_scene, teacher_row,
)
from .n0a_runner import weight_digest
from .rollout_audit import sample_world
from .trace_bridge import EvidenceTrace
from .exact_policy_value import evaluate_frozen_policy
from .voi_reference import expected_terminal

ARMS=('optimal_target','donor_policy_target')
STREAM_OFFSET=69427033
MAX_SCENES=400
MAX_TRAJECTORIES=3
MAX_GROUPS=5000
MAX_ROWS=20000
MAX_TEACHER_NODES=4000

@dataclass(frozen=True)
class TeacherPair:
    optimal:StateGroup
    policy:StateGroup
    label_omax:float
    label_pmax:float
    def __post_init__(self):
        a,b=self.optimal,self.policy
        if (a.depth,a.family,a.x.shape)!=(b.depth,b.family,b.x.shape):
            raise ValueError('paired group state mismatch')
        if not torch.equal(a.x,b.x):raise ValueError('teacher changed features')
        if not bool(torch.all(b.y<=a.y+2e-6)):
            raise AssertionError('frozen policy Q exceeds exact Q*')
        if abs(max(a.y).item()-self.label_omax)>1e-5 or abs(max(b.y).item()-self.label_pmax)>1e-5:
            raise ValueError('group sign metadata mismatch')

@dataclass(frozen=True)
class TargetBank:
    pairs:tuple[TeacherPair,...]
    read_depths:tuple[int,...]
    teacher_nodes:int
    def verify(self):
        if not self.pairs or not self.read_depths or len(self.pairs)>MAX_GROUPS:
            raise ValueError('missing/excessive training examples')
        if sum(len(p.optimal.y) for p in self.pairs)>MAX_ROWS:
            raise ValueError('row budget exceeded')
        if any(not 0<=d<=4 for d in self.read_depths):raise ValueError('bad read depth')
        if not 1<=self.teacher_nodes<=MAX_GROUPS*MAX_TEACHER_NODES:
            raise ValueError('teacher node budget exceeded')
        for p in self.pairs:
            if p.optimal.x.shape[1]!=22:raise ValueError('feature dimension drift')


def teacher_pair(scene,trace:EvidenceTrace,donor:LearnedPolicy,family:str)->tuple[TeacherPair|None,int]:
    """Measure both targets on identical source-address rows and ordered history.

    Q^pi forces one READ then follows the FROZEN donor thereafter; it does not
    update as the two students train. Both advantages subtract the same optimal
    immediate EXIT value. Past read costs are already sunk.
    """
    trace.validate(scene)
    rows=teacher_row(scene,trace)
    if not rows:return None,0
    evalp=evaluate_frozen_policy(scene,trace,donor,mode='joint_mask',
                                 max_nodes=MAX_TEACHER_NODES,
                                 check_score_stability=True)
    qpi=dict(evalp.read_q)
    baseline=expected_terminal(scene,trace.bayesian_state(scene))[0]
    # An invalid/missing Qpi candidate cannot silently be assigned zero.
    indices=allowed_read_indices(scene,trace)
    if len(indices)!=len(rows) or any(i not in qpi for i in indices):
        raise AssertionError('exact Qpi and Qstar candidate domains disagree')
    x=torch.stack([r[0] for r in rows]); yo=torch.tensor([r[1] for r in rows])
    yp=torch.tensor([qpi[i]-baseline for i in indices],dtype=torch.float32)
    a=StateGroup(x,yo,len(trace.events),family)
    b=StateGroup(x.clone(),yp,len(trace.events),family)
    paired=TeacherPair(a,b,float(yo.max()),float(yp.max()))
    return paired,evalp.visited_states


def construct_bank(seed:int,donor:GainNet,*,scenes:int=140,trajectories:int=2,
                   stream_offset:int=STREAM_OFFSET)->TargetBank:
    if not 1<=scenes<=MAX_SCENES or not 1<=trajectories<=MAX_TRAJECTORIES:
        raise ValueError('collection bounds invalid')
    if not 100000<=stream_offset<=100000000:raise ValueError('stream offset invalid')
    if donor.count()!=2705:raise ValueError('parent parameter count mismatch')
    original_digest=weight_digest(donor)
    pol=LearnedPolicy(donor)
    rng=random.Random(seed*9137+8119)
    pairs=[];depths=[];nodes=0
    for j in range(scenes):
        family=TRAIN_FAMILIES[j%len(TRAIN_FAMILIES)]
        scene=generate_scene(seed*123457+j*6491+stream_offset,family)
        for _ in range(trajectories):
            world=sample_world(scene,rng)
            trace=EvidenceTrace()
            visited=0
            for depth in range(scene.max_reads+1):
                pair,n=teacher_pair(scene,trace,pol,family)
                if pair is not None:
                    pairs.append(pair);nodes+=n
                if len(pairs)>MAX_GROUPS or sum(len(p.optimal.y) for p in pairs)>MAX_ROWS:
                    raise RuntimeError('collection budget exhausted')
                if depth==scene.max_reads:break
                # Match the R20N0D depth-random collection semantics exactly:
                # a random feasible read until no future complementary support.
                legal=allowed_read_indices(scene,trace)
                if not legal:break
                index=rng.choice(legal)
                trace=trace.append(scene,index,world.signs[index])
                visited+=1
            depths.append(visited)
    bank=TargetBank(tuple(pairs),tuple(depths),nodes)
    bank.verify()
    if weight_digest(donor)!=original_digest:raise AssertionError('donor mutated during teacher')
    return bank


def fit_targets(seed:int,donor:GainNet,bank:TargetBank,*,updates:int=120,
                groups_per_batch:int=24,report:bool=False):
    if not 1<=updates<=400 or not 1<=groups_per_batch<=32:
        raise ValueError('training budget invalid')
    bank.verify()
    torch.set_num_threads(1)
    digest=weight_digest(donor)
    sd={k:v.detach().clone() for k,v in donor.state_dict().items()}
    nets={name:GainNet() for name in ARMS}
    opts={}
    for name,net in nets.items():
        net.load_state_dict(sd)
        opts[name]=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=0.)
    gen=torch.Generator().manual_seed(seed*739+5213)
    for step in range(updates):
        selected=torch.randint(0,len(bank.pairs),(groups_per_batch,),generator=gen).tolist()
        for name in ARMS:
            net=nets[name]
            losses=[]
            for j in selected:
                group=(bank.pairs[j].optimal if name=='optimal_target' else bank.pairs[j].policy)
                losses.append(F.smooth_l1_loss(net(group.x),group.y))
            loss=torch.stack(losses).mean()
            opt=opts[name];opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
        if report and ((step+1)%max(1,updates//4)==0 or step+1==updates):
            print('TRAIN_N0E seed=%d step=%d/%d groups=%d teacher_nodes=%d'%(
                seed,step+1,updates,len(bank.pairs),bank.teacher_nodes),flush=True)
    for m in nets.values():m.eval()
    if weight_digest(donor)!=digest:raise AssertionError('training changed frozen parent')
    if any(net.count()!=2705 for net in nets.values()):raise AssertionError('parameter count drift')
    return nets


def bank_meta(bank:TargetBank):
    bank.verify()
    differences=[(p.optimal.y-p.policy.y).tolist() for p in bank.pairs]
    flattened=[d for row in differences for d in row]
    if not all(math.isfinite(d) and d>=-2e-6 for d in flattened):
        raise ValueError('invalid advantage difference')
    hist=Counter(p.optimal.depth for p in bank.pairs)
    return dict(groups=len(bank.pairs),candidate_rows=len(flattened),teacher_nodes=bank.teacher_nodes,
                depth_hist={str(i):hist.get(i,0) for i in range(5)},
                qstar_minus_qpi_mean=sum(flattened)/len(flattened),
                qstar_minus_qpi_max=max(flattened),
                read_profitability_disagreement=sum((p.label_omax>1e-10)!=(p.label_pmax>1e-10) for p in bank.pairs),
                positive_qstar_groups=sum(p.label_omax>1e-10 for p in bank.pairs),
                positive_qpi_groups=sum(p.label_pmax>1e-10 for p in bank.pairs),
                average_read_depth=sum(bank.read_depths)/len(bank.read_depths))
