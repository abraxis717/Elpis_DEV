"""Execute a bounded native trained-policy parity audit; no evaluation bank opened."""
from __future__ import annotations
import os
import math
import torch

from .native_parent_bridge import pinned_parent, verify_seam, check_observed_event, tensor_digest
from .native_trained_adapter import (NativeScoredPolicy, reconstruct_seed,
                                     to_public_view, EXPECTED_BELIEF_DIGESTS)
from .native_parity_smoke import make_reference_public
from .trace_bridge import EvidenceTrace

ARCHIVE_SHA='95dc7d7d75e3a33b513aa05435c1a933a041cdb0a97f3c603f2dc90c241d9eec'


def run(path:str,work:str):
    report=verify_seam(path)
    if report['parent_sha256']!=ARCHIVE_SHA:
        raise AssertionError('unexpected frozen authority')
    with pinned_parent(path,workspace=work) as p:
        trained=reconstruct_seed(p,seed=11,updates=600,belief_steps=1200,report=True)
        count=0
        for belief_name in ('diagonal','orthogonal'):
            models=trained[belief_name]
            belief=models['belief']
            if p['r20c_experiment'].digest(belief)!=EXPECTED_BELIEF_DIGESTS[11][belief_name]:
                raise AssertionError('trained belief digest changed after scorer training')
            for label,mode in (('baseline','post_guard'),('target_only','post_guard'),
                               ('both_masked','joint_mask')):
                scorer=models[label]
                bp=tensor_digest(belief);qp=tensor_digest(scorer)
                adapter=NativeScoredPolicy(belief,scorer,p['r20j_policy'].encode,
                      p['r20j_policy'],p['r20k_dominance'],p['r20l_consistent'],mode)
                for n in (4,8,16):
                    for order in ((),(0,),(0,1),(1,0)):
                        scene=p['r20j_env'].Scene(seed=113+n,n=n,family='general')
                        trace=EvidenceTrace()
                        for i in order:
                            _,role,pvalue,sign=check_observed_event(scene,i,scene.read(i))
                            trace=trace.append(make_reference_public(scene),i,sign)
                        public=make_reference_public(scene)
                        facade=to_public_view(public,trace)
                        if facade.public_snapshot()!=scene.public_snapshot():
                            raise AssertionError('ordered bridge public data differs from native scene')
                        # Assert actual trained native controller action matches the
                        # existing independent selector on the identical public state.
                        selected=adapter.assert_parity(public,trace)
                        if not (selected.startswith('READ(') or selected.startswith('EXIT(')):
                            raise AssertionError('invalid action')
                        # Require scalar Q values to be deterministic and public-only.
                        first=adapter.score(public,trace)
                        if first != adapter.score(public,trace):
                            raise AssertionError('trained inference not deterministic')
                        count+=1
                if bp!=tensor_digest(belief) or qp!=tensor_digest(scorer):
                    raise AssertionError('native inference mutated trained weights')
                print(f'TRAINED_NATIVE_ACTION_PARITY belief={belief_name} arm={label} cases=12',flush=True)
        if count!=72:
            raise AssertionError(f'expected 72 trained-native policy parity cases, got {count}')
        hashes={}
        for bel in ('diagonal','orthogonal'):
            for arm in ('baseline','target_only','both_masked'):
                hashes[f'{bel}.{arm}']=tensor_digest(trained[bel][arm])
        for bel in ('diagonal','orthogonal'):
            print('R20C_HASH_'+bel.upper()+'='+p['r20c_experiment'].digest(trained[bel]['belief']),flush=True)
        for name,h in sorted(hashes.items()):
            print('RAM_SCORER_SHA256_'+name.upper().replace('.','_')+'='+h,flush=True)
        print('R20C_WEIGHT_HASHES=2/2 MATCH_HISTORICAL_R20C_AUTHORITY',flush=True)
        print('TRAINED_PARENT_ACTION_PARITY=PASS_72_CASES',flush=True)
        print('SCORER_WEIGHT_HASHES=NEW_RECONSTRUCTION_NO_HISTORICAL_PARITY_ANCHOR',flush=True)
        return count


def main():
    torch.set_num_threads(1)
    path=os.environ.get('ELPIS_R20L_ARCHIVE','/mnt/primesauce/Downloads/ELPIS_R20L_STRUCTURAL_BELLMAN_FEASIBILITY_MASK_R0.zip')
    work=os.environ.get('ELPIS_R20M0D_NATIVE_TMP','/dev/shm')
    run(path,work)

if __name__=='__main__':
    main()
