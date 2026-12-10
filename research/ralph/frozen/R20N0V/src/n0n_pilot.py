"""Untrained, nonprospective source identity/rollout mechanics smoke."""
from __future__ import annotations
import json,torch
from .matched_action_gain import GainNet
from .n0n_iid_alias_replication import alias_proof,paired_eval,summary
if __name__=='__main__':
    print('ALIAS_PILOT '+json.dumps(alias_proof(31),sort_keys=True),flush=True)
    torch.manual_seed(92931)
    model=GainNet().eval()
    rows=paired_eval(model,19311,count=2,families=('iid_n6_rep_00','iid_n6_rep_07','n16_informative','weak_negative','redundant_negative'))
    print('PILOT '+json.dumps(summary(rows),sort_keys=True),flush=True)
    print('PILOT_STATUS=UNTRAINED_MECHANICS_ONLY_PROSPECTIVE_UNOPENED',flush=True)
