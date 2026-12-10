"""Prospective-bank-free parent-API import, recurrent replay and policy seam audit.

Uses seeded RANDOM, UNTRAINED weights deliberately; this certifies mechanics
only. It MUST NOT be reported as frozen trained-policy calibration.
"""
from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path
import torch

from .native_parent_bridge import (pinned_parent, verify_seam, manual_replay,
    compare_scene_and_public_view, tensor_digest, check_observed_event, q_extract)
from .voi_reference import PublicScene, PublicSource, feasible_after
from .trace_bridge import EvidenceTrace


def make_reference_public(scene):
    info=scene.public_snapshot()[0]
    sources=[]
    for item in info:
        if not isinstance(item,(tuple,list)) or len(item)!=2:
            raise AssertionError('native public metadata must expose only (role,p) pairs')
        role,p=item
        sources.append(PublicSource(role,float(p),float(scene.cost)))
    return PublicScene(tuple(sources),max_reads=4)


def run_seam(path: str, workspace: str) -> list[dict]:
    report=verify_seam(path)
    if report['parent_sha256'] != '95dc7d7d75e3a33b513aa05435c1a933a041cdb0a97f3c603f2dc90c241d9eec':
        raise AssertionError('wrong R20L parent')
    samples=[]
    torch.set_num_threads(1)
    with pinned_parent(path,workspace=workspace) as p:
        B=p['r20c_core'].RecurrentBelief
        Read=p['r20j_policy'].ReadScorer
        Env=p['r20j_env'].Scene
        if B(False).count()!=865 or B(True).count()!=865 or Read().count()!=3569:
            raise AssertionError('native parent parameter-count contract changed')
        for arm,orthogonal in (('diagonal',False),('orthogonal',True)):
            torch.manual_seed(1729)
            belief=B(orthogonal=orthogonal).eval()
            scorer=Read().eval()
            pre_b,pre_s=tensor_digest(belief),tensor_digest(scorer)
            for n, family in ((4,'general'),(8,'general'),(16,'general')):
                for order in ((),(0,),(0,1),(1,0)):
                    scene=Env(seed=113+n,n=n,family=family)
                    observed=[]
                    for index in order:
                        event=check_observed_event(scene,index,scene.read(index))
                        observed.append(event)
                    with torch.no_grad():
                        manual_h,manual_m=manual_replay(belief,tuple(observed),p['r20j_policy'].belief_input)
                        native_h,native_m=p['r20j_policy'].public_belief_state(scene,belief)
                    if manual_h.shape!=native_h.shape or not torch.allclose(manual_h,native_h,atol=1e-7,rtol=1e-7):
                        raise AssertionError(f'ordered R20C hidden replay mismatch {arm} n={n} order={order}')
                    if not math.isclose(float(manual_m),float(native_m),abs_tol=1e-7):
                        raise AssertionError(f'ordered R20C margin mismatch {arm} n={n} order={order}')
                    # Full policy outputs must not require private latent fields.
                    matches=compare_scene_and_public_view(scene,belief,scorer,
                              p['r20j_policy'],p['r20k_dominance'],p['r20l_consistent'])
                    # Separate independent public feasibility implementation.
                    public=make_reference_public(scene)
                    tr=EvidenceTrace(tuple((i,sign) for i,_,_,sign in observed))
                    st=tr.bayesian_state(public)
                    with torch.no_grad():
                        _,phys,_,_,_=q_extract(scene,belief,scorer,p['r20j_policy'].encode)
                        eligible=p['r20l_consistent'].feasible_mask(scene,phys)
                    for i in range(n):
                        if bool(phys[i]):
                            expected=feasible_after(public,st,i)
                            if expected != bool(eligible[i]):
                                raise AssertionError(f'feasibility mismatch {arm} n={n} order={order} idx={i}')
                    # Original action output and R20L unmasked joint action
                    # should make identical choices on the same state.
                    with torch.no_grad():
                        old=p['r20j_policy'].action(scene,belief,scorer,epsilon=0.0)
                        new=p['r20l_consistent'].joint_move(scene,belief,scorer,mask_actions=False)
                    if (old[0],old[1]) != (new[0],new[1]):
                        raise AssertionError(f'original-vs-joint-unmasked mismatch {arm} n={n} order={order}')
                    samples.append({'belief':arm,'n':n,'read_depth':len(order),'order':list(order),
                        **matches,'recurrent_replay':'PASS','independent_feasibility':'PASS',
                        'unmasked_joint_parity':'PASS'})
            if tensor_digest(belief)!=pre_b or tensor_digest(scorer)!=pre_s:
                raise AssertionError('read-only native parity inspection mutated model weights')
    if len(samples)!=24:
        raise AssertionError('incorrect parity-sample count')
    return samples


def main():
    path=os.environ.get('ELPIS_R20L_ARCHIVE','/mnt/primesauce/Downloads/ELPIS_R20L_STRUCTURAL_BELLMAN_FEASIBILITY_MASK_R0.zip')
    work=os.environ.get('ELPIS_R20M0C_NATIVE_TMP','/dev/shm')
    cases=run_seam(path,work)
    print('NATIVE_SOURCE_IMPORTED=SHA_PINNED_EIGHT_MODULES')
    print('R20C_865_PARAMETERS=PASS')
    print('R20J_SCORER_3569_PARAMETERS=PASS')
    print('R20C_CHRONOLOGICAL_REPLAY_PARITY=PASS')
    print('R20J_PUBLIC_ONLY_Q_FEATURE_PARITY=PASS')
    print('R20K_PUBLIC_ONLY_GUARD_PARITY=PASS')
    print('R20L_PUBLIC_ONLY_JOINT_PARITY=PASS')
    print('R20L_INDEPENDENT_FEASIBILITY_PARITY=PASS')
    print('R20J_R20L_UNMASKED_ACTION_PARITY=PASS')
    print('NATIVE_SEAM_CASES='+str(len(cases)))
    print('NATIVE_BELIEF_WEIGHTS=DETERMINISTIC_UNTRAINED')
    print('NATIVE_SCORER_WEIGHTS=DETERMINISTIC_UNTRAINED')
    print('NATIVE_TRAINED_POLICY_CALIBRATION=NOT_RUN')

if __name__=='__main__': main()
