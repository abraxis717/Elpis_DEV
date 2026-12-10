"""Explicitly NONPROSPECTIVE untrained frozen-code smoke: never references fresh seeds."""
from __future__ import annotations
import json,random
import torch
from .matched_action_gain import GainNet
from .n0q_learned_option_admission import scene_q
from .rollout_audit import sample_world
from .n0u_policy_reduction_audit import audit_given_scene_u,branch_equivalence,IndependentGatedPublicPair
from .n0t_option_execution_factorial import execution_policies

def main():
 torch.manual_seed(70101);torch.set_num_threads(1)
 m=GainNet().eval()
 snapshots=[p.detach().clone() for p in m.parameters()]
 for j,fam in enumerate(('n8_informative','n16_informative','n10_expensive','n6_iid_alias','weak_negative')):
  sc=scene_q(8500003+j*71321,fam)
  worlds=[sample_world(sc,random.Random(910005+j*271+i)) for i in range(2)]
  r=audit_given_scene_u(m,sc,worlds,seed=11,family=fam,rep=0,index=j)
  print('PILOT_SCENE '+fam+' '+json.dumps({'supported':r['eligible'],'exact_joint_minus_gated':r['joint_pair_error_exact'],'branches':r['branches_checked'],'mismatches':r['branch_mismatch']},sort_keys=True),flush=True)
 if not all(torch.equal(a,b) for a,b in zip(snapshots,m.parameters())):raise AssertionError('untrained smoke mutated weights')
 print('PILOT_STATUS=PASS_UNTRAINED_NONPROSPECTIVE_ONLY',flush=True)

if __name__=='__main__':main()
