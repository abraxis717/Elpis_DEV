"""R20M0D: reconstruct *authentic* source-trained seed-11 policy in volatile RAM.

This is a mechanical qualification, never a prospective calibration.
The original parent archive is SHA-checked by pinned_parent BEFORE import.
Nothing in this module saves checkpoints or mutates inference-time weights.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Mapping
from typing import Any

from .native_parent_bridge import PublicView, q_extract, tensor_digest
from .rollout_audit import Scores, choose
from .trace_bridge import EvidenceTrace
from .voi_reference import PublicScene

EXPECTED_BELIEF_DIGESTS = {
    11: {
        'diagonal':'c5cb0e3de0ff8d1d1a748a341735b1b433eb7f860c111d1e56576e99f4ab2674',
        'orthogonal':'a350a467a8ff2dd8ae06e7c1a463d002cc260ea00a359ab685e5b3c0973631ef',
    },
    23: {
        'diagonal':'bf087d9636d17403100b9af969378d756b85e4a28b12efe6640e8ec9fe33264d',
        'orthogonal':'c942a49497fefcf83120b3df49a5f0605b43b14fe8635132bafcdc642a0e7d28',
    },
    37: {
        'diagonal':'541d08fb3046d5e0890714a15b3d2ca14391f8d767e915ac7e673f7f4a9d6b05',
        'orthogonal':'ea6d12ffa2719eff20a032900015e1c89e7ec812d6696b476f08ca6dce579d23',
    },
}


def modules_in(obj: Any, typ, *, level:int=0) -> list:
    """Find instances within bounded return containers, never inspect model internals."""
    if isinstance(obj,typ):
        return [obj]
    if level > 5:
        raise ValueError('trainer return nesting exceeds bound')
    if isinstance(obj,Mapping):
        if len(obj)>16:
            raise ValueError('trainer return mapping too large')
        values=obj.values()
    elif isinstance(obj,(tuple,list)):
        if len(obj)>16:
            raise ValueError('trainer return sequence too large')
        values=obj
    else:
        return []
    found=[]
    for item in values:
        found.extend(modules_in(item,typ,level=level+1))
    return found


def unpack_native_trained_arms(arms: Any, *, belief_type, scorer_type, digest_fn, seed: int) -> dict:
    """Unpack only pairing-preserving top-level containers from source trainer.

    Reject guessed top-level shape, duplicate model references, or cross-paired
    weights. R20C digest pins are ground truth; do not infer arm from ordering.
    """
    if not isinstance(arms,(list,tuple)) or len(arms)!=2:
        raise AssertionError('native R20J trainer returned unexpected arm layout')
    out={}; used=set()
    for arm in arms:
        bs=modules_in(arm,belief_type)
        qs=modules_in(arm,scorer_type)
        if len(bs)!=1 or len(qs)!=1:
            raise AssertionError('native trained arm must contain one belief and one scorer')
        belief,scorer=bs[0],qs[0]
        if id(belief) in used or id(scorer) in used:
            raise AssertionError('native trained weights shared between arms')
        used.update((id(belief),id(scorer)))
        if belief.count()!=865 or scorer.count()!=3569:
            raise AssertionError('trained native parameter count differs from frozen contract')
        found=digest_fn(belief)
        matches=[label for label,d in EXPECTED_BELIEF_DIGESTS[seed].items() if d==found]
        if len(matches)!=1:
            raise AssertionError('R20C trained belief hash did not match known seed authority: '+str(found))
        name=matches[0]
        if name in out:
            raise AssertionError('duplicate trained belief type')
        belief.eval();scorer.eval()
        out[name]={'belief':belief,'baseline':scorer,'r20c_digest':found}
    if set(out)!=set(EXPECTED_BELIEF_DIGESTS[seed]):
        raise AssertionError('missing trained recurrent belief arm')
    return out


def to_public_view(scene: PublicScene, trace: EvidenceTrace) -> PublicView:
    """Construct exactly the parent Scene public interface from chronological data."""
    trace.validate(scene)
    if scene.max_reads != 4:
        raise ValueError('native parent requires read ceiling 4')
    cost=scene.sources[0].cost
    if any(s.cost!=cost for s in scene.sources):
        raise ValueError('native parent supports a shared read cost only')
    if any(not 0.5<=s.reliability<=1 for s in scene.sources):
        raise ValueError('invalid public reliability')
    public=tuple((s.role,float(s.reliability)) for s in scene.sources)
    reads=tuple((i,scene.sources[i].role,float(scene.sources[i].reliability),sign)
                for i,sign in trace.events)
    return PublicView(public=public,reads=reads,cost=float(cost),
                      read_set=frozenset(i for i,_ in trace.events))


@dataclass(frozen=True)
class NativeScoredPolicy:
    """Thin, read-only adapter: native encode/read scorer, public inputs only."""
    belief: Any
    scorer: Any
    encode: Any
    policy_module: Any
    guard_module: Any
    joint_module: Any
    mode: str

    def __post_init__(self):
        if self.mode not in ('post_guard','joint_mask'):
            raise ValueError('invalid frozen selector contract')

    def score(self, scene:PublicScene, trace:EvidenceTrace) -> Scores:
        view=to_public_view(scene,trace)
        _,mask,q,term,choice=q_extract(view,self.belief,self.scorer,self.encode)
        if mask.numel()!=16:
            raise AssertionError('native mask width no longer matches 16-source contract')
        if bool(mask[len(scene.sources):].any()):
            raise AssertionError('native mask exposes padding to scorer')
        used={i for i,_ in trace.events}
        values=[]
        for i in range(len(scene.sources)):
            phys=bool(mask[i])
            if phys != (i not in used and len(used)<scene.max_reads):
                raise AssertionError('native physical mask does not match public observed trace')
            if phys:
                values.append((i,float(q[i])))
        exit_action = ('EXIT(UNKNOWN)' if choice==0 else
                       'EXIT(+1)' if choice==1 else
                       'EXIT(-1)' if choice==-1 else None)
        if exit_action is None:
            raise AssertionError('native terminal choice outside -1,0,+1')
        scores=Scores(tuple(values),float(term),exit_action)
        scores.validate(scene,trace.bayesian_state(scene))
        return scores

    def native_action(self,scene:PublicScene,trace:EvidenceTrace) -> str:
        view=to_public_view(scene,trace)
        import torch
        with torch.no_grad():
            if self.mode=='post_guard':
                idx,choice,_=self.guard_module.proposed_move(view,self.belief,self.scorer,guard=True)
            else:
                idx,choice,*_ = self.joint_module.joint_move(view,self.belief,self.scorer,
                                                               epsilon=0.0,mask_actions=True)
        if idx>=0:
            return f'READ({idx})'
        if choice==0: return 'EXIT(UNKNOWN)'
        if choice in (-1,1):return f'EXIT({choice:+d})'
        raise AssertionError('native parent returned invalid terminal output')

    def assert_parity(self,scene:PublicScene,trace:EvidenceTrace):
        proposed=choose(scene,trace.bayesian_state(scene),self.score(scene,trace),mode=self.mode)
        native=self.native_action(scene,trace)
        if proposed!=native:
            raise AssertionError('R20M0 reference chooser and frozen native policy disagree: '+
                                 proposed+' != '+native)
        return proposed


def reconstruct_seed(p:dict,seed:int=11,updates:int=600,belief_steps:int=1200,report:bool=True):
    """Invoke authentic frozen R20J and R20L trainers, not a reimplementation.

    The returned models live in RAM only. Matching R20C hashes prove belief
    reconstruction; R20J/R20L scorer SHA parity to historical runs is UNPROVEN.
    """
    if seed not in EXPECTED_BELIEF_DIGESTS or updates != 600 or belief_steps != 1200:
        raise ValueError('only documented 600-update/1200-step native protocol permitted')
    import torch
    torch.set_num_threads(1)
    source=p['r20j_experiment']
    train_result=source.train(seed=seed,updates=updates,belief_steps=belief_steps,
                              require_parent_hash=True,report=report)
    if not (isinstance(train_result,(tuple,list)) and len(train_result)==2):
        raise AssertionError('native trainer contract changed')
    arms,ph=train_result
    out=unpack_native_trained_arms(arms,
             belief_type=p['r20c_core'].RecurrentBelief,
             scorer_type=p['r20j_policy'].ReadScorer,
             digest_fn=p['r20c_experiment'].digest,
             seed=seed)
    print('R20C_TRAINED_BELIEF_HASH_PARITY=2/2 PASS',flush=True)
    scorer_train=p['r20l_consistent'].learn_one
    for name in ('diagonal','orthogonal'):
        b=out[name]['belief']
        b_digest=tensor_digest(b)
        for label,mask_actions,mask_targets in (
                ('target_only',False,True),('both_masked',True,True)):
            print(f'TRAIN_SCORER seed={seed} belief={name} arm={label} updates=600',flush=True)
            q=scorer_train(seed,b,mask_actions=mask_actions,mask_targets=mask_targets,
                           updates=updates,report=report)
            if not isinstance(q,p['r20j_policy'].ReadScorer) or q.count()!=3569:
                raise AssertionError('native R20L trainer returned unexpected scorer')
            q.eval();out[name][label]=q
            if tensor_digest(b)!=b_digest:
                raise AssertionError('training read scorer modified frozen R20C belief')
        print(f'TRAIN_SCORERS_COMPLETE belief={name} count=3',flush=True)
    return out
