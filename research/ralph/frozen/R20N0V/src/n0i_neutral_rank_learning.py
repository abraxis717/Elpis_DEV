"""R20N0I: matched supervised Qpi continuation with a neutral-action rank auxiliary.

Both students receive identical frozen N0E training groups (same public
features and frozen-donor Qpi targets), initial N0F weights, minibatch group
indices, gradient steps, optimizer and parameter count. Only the treatment
receives an additional public-only constraint: the score of an N source must
stay below the best feasible non-neutral source at that same public state.

This constraint is a known structural relation of the C1 A*B toy. No exact
oracle, private sign or future observation enters the auxiliary input or
inference. The qualified hard N guard remains a separate evaluation control.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as TF
from .matched_action_gain import GainNet,features
from .n0f_refresh_learning import replay_training_states
from .n0a_runner import weight_digest
from .voi_reference import PublicScene,PublicSource,feasible_after
from .n0e_frozen_target_learning import TargetBank

ARMS=('n_blind','n_rank_aux')
MAX_TRAIN_GROUPS=5000
MAX_AUX_ROWS=18000
MARGIN=.075
AUX_WEIGHT=1.5

@dataclass(frozen=True)
class AuxiliaryGroup:
    informative_x:torch.Tensor
    neutral_x:torch.Tensor
    def __post_init__(self):
        if (self.informative_x.ndim!=2 or self.informative_x.shape[1]!=22 or
            self.neutral_x.ndim!=2 or self.neutral_x.shape[1]!=22):
            raise ValueError('auxiliary features have incorrect dimensions')
        if not (bool(torch.isfinite(self.informative_x).all()) and
                bool(torch.isfinite(self.neutral_x).all())):
            raise ValueError('nonfinite auxiliary features')
        if not self.informative_x.shape[0] or not self.neutral_x.shape[0]:
            raise ValueError('auxiliary group requires both source classes')


def synthetic_neutral_extension(scene:PublicScene)->PublicScene:
    """Public n4->n6 feature support only; source indices 0..3 unchanged."""
    if len(scene.sources)!=4 or any(s.role not in ('A','B') for s in scene.sources):
        raise ValueError('training extension requires n4 all-A/B source scene')
    return PublicScene((*scene.sources,PublicSource('N',.5,.045),
                        PublicSource('N',.5,.16)),max_reads=scene.max_reads)


def aux_group(scene:PublicScene,trace)->AuxiliaryGroup|None:
    state=trace.bayesian_state(scene)
    available=[i for i in range(len(scene.sources)) if feasible_after(scene,state,i)]
    ab=[i for i in available if scene.sources[i].role in ('A','B')]
    ns=[i for i in available if scene.sources[i].role=='N']
    if not ns or not ab:return None
    return AuxiliaryGroup(torch.stack([features(scene,trace,i) for i in ab]),
                          torch.stack([features(scene,trace,i) for i in ns]))


def construct_aux_bank(seed:int,bank:TargetBank,*,scenes:int=140,trajectories:int=2):
    bank.verify()
    states=replay_training_states(seed,bank,scenes=scenes,trajectories=trajectories)
    if len(states)>MAX_TRAIN_GROUPS:raise ValueError('training state count unbounded')
    out=[];neutral_rows=0;covered=0
    for st in states:
        ext=synthetic_neutral_extension(st.scene)
        group=aux_group(ext,st.trace)
        out.append(group)
        if group is not None:
            covered+=1;neutral_rows+=len(group.neutral_x)
        if neutral_rows>MAX_AUX_ROWS:raise RuntimeError('neutral row budget exceeded')
    if len(out)!=len(bank.pairs) or not covered:raise AssertionError('aux group alignment error')
    return tuple(out),dict(states=len(out),covered=covered,neutral_rows=neutral_rows)


def rank_violation(model:GainNet,group:AuxiliaryGroup)->torch.Tensor:
    """Score-domain ranking, no teacher and no hidden world values.

    Detach the best A/B anchor to avoid directly raising A/B logits to
    satisfy the neutral penalty; gradients primarily suppress N scores.
    """
    best=model(group.informative_x).max().detach()
    neutral=model(group.neutral_x)
    return torch.relu(neutral-best+MARGIN).square().mean()


def audit_rank(model:GainNet,bank:tuple[AuxiliaryGroup|None,...]):
    total=0;viol=0;max_excess=0.;gap=0.
    with torch.no_grad():
        for g in bank:
            if g is None:continue
            ab=float(model(g.informative_x).max())
            for x in model(g.neutral_x).tolist():
                excess=x-ab+MARGIN
                total+=1;viol+=int(excess>1e-7)
                max_excess=max(max_excess,excess)
                gap+=ab-x
    if total==0:raise AssertionError('no auxiliary rows measured')
    return dict(rows=total,violation_rate=viol/total,max_margin_shortfall=max_excess,
                mean_ab_minus_neutral=gap/total)


def fit_rank_aux(seed:int,donor:GainNet,bank:TargetBank,aux,*,updates:int=120,
                 groups_per_batch:int=24,report:bool=False):
    if not 1<=updates<=400 or not 1<=groups_per_batch<=32:raise ValueError('update bound')
    bank.verify()
    if len(aux)!=len(bank.pairs) or not any(a is not None for a in aux):raise ValueError('invalid aux')
    if donor.count()!=2705:raise ValueError('wrong parameter count')
    torch.set_num_threads(1)
    before=weight_digest(donor)
    sd={k:v.detach().clone() for k,v in donor.state_dict().items()}
    nets={name:GainNet() for name in ARMS}
    opts={}
    for name,net in nets.items():
        net.load_state_dict(sd)
        opts[name]=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=0.)
    start={name:weight_digest(net) for name,net in nets.items()}
    if len(set(start.values()))!=1 or next(iter(start.values()))!=before:
        raise AssertionError('unmatched starting weights')
    gen=torch.Generator().manual_seed(seed*739+5213)
    for step in range(updates):
        ids=torch.randint(0,len(bank.pairs),(groups_per_batch,),generator=gen).tolist()
        for name,net in nets.items():
            main=torch.stack([TF.smooth_l1_loss(net(bank.pairs[j].policy.x),bank.pairs[j].policy.y)
                              for j in ids]).mean()
            if name=='n_rank_aux':
                additional=[rank_violation(net,aux[j]) for j in ids if aux[j] is not None]
                loss=main + AUX_WEIGHT*torch.stack(additional).mean() if additional else main
            else:loss=main
            opt=opts[name];opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
        if report and ((step+1)%max(1,updates//4)==0 or step+1==updates):
            print('TRAIN_N0I seed=%d update=%d/%d states=%d aux_weight=%.2f'%(
                seed,step+1,updates,len(bank.pairs),AUX_WEIGHT),flush=True)
    for m in nets.values():m.eval()
    if weight_digest(donor)!=before:raise AssertionError('frozen donor mutated')
    if any(net.count()!=2705 for net in nets.values()):raise AssertionError('parameter drift')
    diagnostics={name:audit_rank(net,aux) for name,net in nets.items()}
    return nets,dict(start_hash=before,final_hashes={name:weight_digest(net) for name,net in nets.items()},
                     aux=diagnostics)
