"""Tiny untrained preflight, disjoint from R20N0R prospective episode bank."""
from __future__ import annotations
import torch
from .matched_action_gain import GainNet
from .n0r_exact_teacher_factorial import matched_training_bank,train_factorial,policy_arms,bank_diagnostics
from .n0q_learned_option_admission import scene_q
from .trace_bridge import EvidenceTrace

def main():
    torch.set_num_threads(1)
    torch.manual_seed(97111)
    model=GainNet().eval()
    bank=matched_training_bank(model,11,scenes_per_family=2,worlds_per_scene=2)
    heads,meta=train_factorial(11,bank,updates=3,batch=4)
    p=policy_arms(model,heads)
    scene=scene_q(9919911,'n16_informative')
    assert len(heads)==4 and all(h.count()==257 for h in heads.values())
    assert len(bank.mc)==20 and bank.eligible.any() and (~bank.eligible).any()
    assert p['exact_support'].score(scene,EvidenceTrace()) is not None
    print('PILOT_STATUS=PASS_UNTRAINED_20_SCENE_40_WORLD_EXACT_TEACHER_FACTORIAL_NO_PROSPECTIVE',flush=True)
    print('PILOT_DIAGNOSTICS '+str(bank_diagnostics(bank)),flush=True)
if __name__=='__main__':main()
