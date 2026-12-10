"""Optional authentic trained R20C/R20J/R20L mechanical qualification.

The normal R20M0E attribution preflight has NO external archive dependency.
If caller has an approved pre-existing /mnt/primesauce source authority tree,
this runner may also reconstruct real seed-11 weights. No writes to that tree.
"""
from __future__ import annotations

from contextlib import nullcontext
import os

from .native_parent_bridge import pinned_parent, tensor_digest
from .pinned_source_tree import pinned_source_tree
from .native_trained_adapter import (reconstruct_seed, NativeScoredPolicy,
                                     EXPECTED_BELIEF_DIGESTS, to_public_view)
from .native_parity_smoke import make_reference_public
from .native_parent_bridge import check_observed_event
from .trace_bridge import EvidenceTrace
from .voi_reference import PublicScene, PublicSource
from .decision_attribution import audit_public_decision


def trained_parity_and_diagnostic(p, *, seed=11):
    trained=reconstruct_seed(p,seed=seed,updates=600,belief_steps=1200,report=True)
    checked=0
    for bel in ('diagonal','orthogonal'):
        belief=trained[bel]['belief']
        assert p['r20c_experiment'].digest(belief)==EXPECTED_BELIEF_DIGESTS[seed][bel]
        for arm,mode in (('baseline','post_guard'),('target_only','post_guard'),
                         ('both_masked','joint_mask')):
            scorer=trained[bel][arm]
            bp=tensor_digest(belief); qp=tensor_digest(scorer)
            adapter=NativeScoredPolicy(belief,scorer,p['r20j_policy'].encode,
                p['r20j_policy'],p['r20k_dominance'],p['r20l_consistent'],mode)
            for n in (4,8,16):
                for order in ((),(0,),(0,1),(1,0)):
                    native=p['r20j_env'].Scene(seed=113+n,n=n,family='general')
                    trace=EvidenceTrace()
                    for idx in order:
                        _,role,rel,sgn=check_observed_event(native,idx,native.read(idx))
                        trace=trace.append(make_reference_public(native),idx,sgn)
                    scene=make_reference_public(native)
                    facade=to_public_view(scene,trace)
                    if facade.public_snapshot()!=native.public_snapshot():
                        raise AssertionError('chronological public-view parity failed')
                    adapter.assert_parity(scene,trace)
                    if adapter.score(scene,trace)!=adapter.score(scene,trace):
                        raise AssertionError('trained scorer not deterministic')
                    checked+=1
            if bp!=tensor_digest(belief) or qp!=tensor_digest(scorer):
                raise AssertionError('inference mutated a trained module')
            print(f'TRAINED_ACTION_PARITY belief={bel} arm={arm} cases=12',flush=True)
            # These are explicitly NOT prospective, and their public scene
            # patterns have been predeclared in this mechanical artifact.
            cases=(
                ('pilot_perfect_ab',PublicScene((PublicSource('A',1.,.045),PublicSource('B',1.,.045)))),
                ('pilot_weak_ab',PublicScene((PublicSource('A',.55,.16),PublicSource('B',.55,.16)))),
                ('pilot_aaab',PublicScene(tuple(PublicSource(r,.95,.015) for r in 'AAAB'))),
            )
            for j,(label,scene) in enumerate(cases):
                dec=audit_public_decision(scene,EvidenceTrace(),adapter,family=label,
                    episode_id=j,base_seed=20261106,worlds=16,max_candidates=4,
                    mode=mode,compute_exact=True)
                q_bias=sum(r.advantage_bias for r in dec.rows)/len(dec.rows) if dec.rows else 0.
                print(f'TRAINED_AUDIT_FIXTURE belief={bel} arm={arm} fixture={label} '
                      f'action={dec.action} conditional_margin_bias={q_bias:+.6f} '
                      f'rows={len(dec.rows)} candidate_coverage={dec.candidate_coverage}',flush=True)
            print('RAM_SCORER_SHA256_'+bel.upper()+'_'+arm.upper()+'='+tensor_digest(scorer),flush=True)
    if checked!=72:raise AssertionError('native decision parity case count drift')
    print('HISTORICAL_R20C_WEIGHT_HASH_PARITY=PASS_2_OF_2',flush=True)
    print('TRAINED_NATIVE_ACTION_PARITY=PASS_72_CASES',flush=True)
    print('PILOT_DECISION_ATTRIBUTION=EXECUTED_NONPROSPECTIVE',flush=True)
    print('SCORER_HISTORY_PARITY=NO_SEALED_HISTORICAL_HASH_ANCHOR',flush=True)


def main():
    source=os.environ.get('ELPIS_R20L_SOURCE_TREE','')
    archive=os.environ.get('ELPIS_R20L_ARCHIVE','')
    if source and archive:raise ValueError('choose exactly one authority route')
    workspace=os.environ.get('ELPIS_NATIVE_TMP','/dev/shm')
    if source:
        print('NATIVE_AUTHORITY=PINNED_PERSISTENT_PROJECT_SOURCE_TREE',flush=True)
        with pinned_source_tree(source,workspace=workspace) as modules:
            trained_parity_and_diagnostic(modules)
    elif archive:
        # Caller explicitly specifies an archive. Never assume any previously
        # shipped archive still exists under Downloads or elsewhere.
        print('NATIVE_AUTHORITY=EXPLICIT_R20L_ARCHIVE',flush=True)
        with pinned_parent(archive,workspace=workspace) as modules:
            trained_parity_and_diagnostic(modules)
    else:
        print('NATIVE_AUTHORITY=NOT_SUPPLIED_NO_STALE_DOWNLOADS_DEPENDENCY',flush=True)
        print('TRAINED_POLICY=HOLD_AUTHENTIC_SOURCE_BYTES_REQUIRED',flush=True)
        print('PROSPECTIVE_BANK=UNOPENED',flush=True)

if __name__=='__main__':main()
