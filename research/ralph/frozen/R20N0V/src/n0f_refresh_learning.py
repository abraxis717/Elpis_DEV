"""R20N0F: one teacher-refresh ablation on a FIXED ordered public-state bank.

Target-only intervention. No new state collection or occupancy change between
arms. Offline exact Q^pi teacher frozen at each target-generation boundary.
Neither student has an oracle at inference; no persistent model export.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import copy
import math
import random
import torch
import torch.nn.functional as F
from .matched_action_gain import GainNet, LearnedPolicy, TRAIN_FAMILIES, generate_scene, features
from .n0d_occupancy_learning import allowed_read_indices
from .n0e_frozen_target_learning import (TargetBank, TeacherPair, StateGroup, construct_bank,
    HISTORICAL_N0C_REGRESSION, MAX_GROUPS, MAX_ROWS, MAX_TEACHER_NODES,
    STREAM_OFFSET)
from .n0a_runner import weight_digest
from .rollout_audit import sample_world
from .trace_bridge import EvidenceTrace
from .exact_policy_value import evaluate_frozen_policy
from .voi_reference import expected_terminal

ARMS=('fixed_qpi','refreshed_qpi')
MAX_UPDATES=400
HISTORICAL_N0E_FIXED_QPI={
    11:'6b4bc3b5ea82b57ee29ec566ee40768c1dec17aae3d3ada5f5f512295328389a',
    23:'a9f851bc484c4ffe3dca1b856a4c5fc5e8efc47cc07db0e3533f8aaa7cc4f9a7',
    37:'f9067b9d241ed67faf6b09512c2a5452835e6e45671bc5b6cceefc87f8551ebf',
}

@dataclass(frozen=True)
class PublicExample:
    scene:object
    trace:EvidenceTrace
    family:str
    candidate_indices:tuple[int,...]


def replay_training_states(seed:int,bank:TargetBank,*,scenes:int=140,
                           trajectories:int=2,stream_offset:int=STREAM_OFFSET):
    """Reproduce the N0E state sampler byte-for-byte, without any new RNG.

    The matching is checked against the actual saved feature tensors, not just
    against group count or scalar metadata. Hidden worlds are *never* returned.
    """
    if not 1<=scenes<=400 or not 1<=trajectories<=3:
        raise ValueError('replay bounds invalid')
    if not 100000<=stream_offset<=100000000:
        raise ValueError('invalid training offset')
    bank.verify()
    rng=random.Random(seed*9137+8119)
    states=[];depths=[]
    for j in range(scenes):
        family=TRAIN_FAMILIES[j%len(TRAIN_FAMILIES)]
        scene=generate_scene(seed*123457+j*6491+stream_offset,family)
        for rep in range(trajectories):
            world=sample_world(scene,rng)
            trace=EvidenceTrace()
            visited=0
            for depth in range(scene.max_reads+1):
                legal=allowed_read_indices(scene,trace)
                if legal:
                    states.append(PublicExample(scene,trace,family,legal))
                if depth==scene.max_reads or not legal:break
                index=rng.choice(legal)
                trace=trace.append(scene,index,world.signs[index])
                visited+=1
            depths.append(visited)
    if tuple(depths)!=bank.read_depths:
        raise AssertionError('training replay read-depth stream differs')
    if len(states)!=len(bank.pairs):
        raise AssertionError('training replay state count differs')
    for j,(st,p) in enumerate(zip(states,bank.pairs)):
        a=p.policy
        if a.depth!=len(st.trace.events) or a.family!=st.family or len(st.candidate_indices)!=len(a.y):
            raise AssertionError('training replay state/domain mismatch at '+str(j))
        candidate_x=torch.stack([features(st.scene,st.trace,i) for i in st.candidate_indices])
        if not torch.equal(candidate_x,a.x):
            raise AssertionError('ordered replay feature mismatch at '+str(j))
    return tuple(states)


def relabel_policy(seed:int,bank:TargetBank,policy_net:GainNet,*,scenes:int=140,
                   trajectories:int=2,stream_offset:int=STREAM_OFFSET):
    """Freeze intermediate student; exact evaluate its continuation at OLD states.

    All target-generation computations are offline. Returned tensors detached;
    training states, selected candidate addresses, and Q* labels unchanged.
    """
    if policy_net.count()!=2705:raise ValueError('student parameter drift')
    before=weight_digest(policy_net)
    states=replay_training_states(seed,bank,scenes=scenes,trajectories=trajectories,
                                  stream_offset=stream_offset)
    snapshot=copy.deepcopy(policy_net).eval()
    policy=LearnedPolicy(snapshot)
    new_pairs=[];nodes=0;label_drift=[];profitability_flips=0;candidate_flips=0
    for state,original in zip(states,bank.pairs):
        res=evaluate_frozen_policy(state.scene,state.trace,policy,mode='joint_mask',
                                  max_nodes=MAX_TEACHER_NODES,check_score_stability=True)
        value_by_i=dict(res.read_q)
        if any(i not in value_by_i for i in state.candidate_indices):
            raise AssertionError('refreshed teacher candidate domain mismatch')
        terminal=expected_terminal(state.scene,state.trace.bayesian_state(state.scene))[0]
        new_y=torch.tensor([value_by_i[i]-terminal for i in state.candidate_indices],dtype=torch.float32)
        if not bool(torch.isfinite(new_y).all()):raise ValueError('nonfinite refreshed Qpi')
        a=original.optimal
        group=StateGroup(a.x.clone(),new_y,len(state.trace.events),state.family)
        pair=TeacherPair(a,group,original.label_omax,float(new_y.max().item()))
        new_pairs.append(pair)
        nodes+=res.visited_states
        label_drift.extend((new_y-original.policy.y).abs().tolist())
        profitability_flips+=int((new_y.max().item()>1e-10)!=(original.policy.y.max().item()>1e-10))
        candidate_flips+=int(int(new_y.argmax().item())!=int(original.policy.y.argmax().item()))
    new_bank=TargetBank(tuple(new_pairs),bank.read_depths,nodes)
    new_bank.verify()
    if weight_digest(policy_net)!=before:
        raise AssertionError('teacher recomputation mutated student weights')
    if nodes>MAX_GROUPS*MAX_TEACHER_NODES:
        raise AssertionError('teacher node budget exceeded')
    metrics=dict(groups=len(new_pairs),rows=len(label_drift),teacher_nodes=nodes,
                 labels_changed=sum(v>1e-7 for v in label_drift),
                 label_abs_change_mean=sum(label_drift)/len(label_drift),
                 label_abs_change_max=max(label_drift),
                 gate_label_flips=profitability_flips,
                 best_address_label_flips=candidate_flips)
    return new_bank,metrics


def fit_refresh(seed:int,donor:GainNet,bank:TargetBank,*,updates:int=120,
                midpoint:int=60,groups_per_batch:int=24,scenes:int=140,
                trajectories:int=2,stream_offset:int=STREAM_OFFSET,report:bool=False):
    if not 2<=updates<=MAX_UPDATES or not 1<=midpoint<updates or not 1<=groups_per_batch<=32:
        raise ValueError('training/refresh budget invalid')
    bank.verify()
    torch.set_num_threads(1)
    donor_hash=weight_digest(donor)
    donor_state={k:v.detach().clone() for k,v in donor.state_dict().items()}
    nets={arm:GainNet() for arm in ARMS}
    opts={}
    for arm,net in nets.items():
        net.load_state_dict(donor_state)
        opts[arm]=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=0.)
    generator=torch.Generator().manual_seed(seed*739+5213)
    refreshed=bank
    pre_hashes=None
    for step in range(updates):
        if step==midpoint:
            pre_hashes={arm:weight_digest(net) for arm,net in nets.items()}
            if len(set(pre_hashes.values()))!=1:
                raise AssertionError('matched arms diverged before teacher refresh')
            refreshed,refresh_meta=relabel_policy(seed,bank,nets['refreshed_qpi'],
                scenes=scenes,trajectories=trajectories,stream_offset=stream_offset)
            if report:
                import json
                print('N0F_REFRESH seed=%d '%seed+json.dumps(refresh_meta,sort_keys=True),flush=True)
        ids=torch.randint(0,len(bank.pairs),(groups_per_batch,),generator=generator).tolist()
        for arm in ARMS:
            net=nets[arm]
            labels=bank if arm=='fixed_qpi' else refreshed
            loss=torch.stack([F.smooth_l1_loss(net(labels.pairs[j].policy.x),labels.pairs[j].policy.y)
                              for j in ids]).mean()
            opt=opts[arm]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step()
        if report and ((step+1)%max(1,updates//4)==0 or step+1==updates):
            print('N0F_TRAIN seed=%d updates=%d/%d groups=%d'%(seed,step+1,updates,len(bank.pairs)),flush=True)
    for net in nets.values():net.eval()
    if weight_digest(donor)!=donor_hash:raise AssertionError('donor changed')
    if any(net.count()!=2705 for net in nets.values()):raise AssertionError('parameter count drift')
    return nets,dict(pre_refresh_hashes=pre_hashes,refresh=refresh_meta,
                     final_hashes={arm:weight_digest(net) for arm,net in nets.items()})
