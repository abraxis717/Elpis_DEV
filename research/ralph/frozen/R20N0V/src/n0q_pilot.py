"""Tiny UNTRAINED, nonprospective mechanics preflight; no prospective seeds."""
from __future__ import annotations
import torch
from .matched_action_gain import GainNet
from .n0q_learned_option_admission import (
 OptionValueNet,offline_training_bank,train_selector,scene_q,features,
 policies_q,TRAIN_FAMILIES,FAMILIES_Q)
from .trace_bridge import EvidenceTrace
from .rollout_audit import sample_world
from .n0o_selective_admission import eligible
import random

def main():
 torch.set_num_threads(1)
 net=GainNet().eval()
 x,y,groups=offline_training_bank(net,11,scenes_per_family=2,worlds_per_scene=2)
 head,meta=train_selector(11,x,y,updates=3,batch=4)
 scene=scene_q(919101,'n13_informative');v=features(scene,policies_q(net,head)['learned_guard'])
 assert len(v)==14 and len(groups)==20 and len(FAMILIES_Q)==14
 assert head.count()==257
 assert eligible(scene,'info')
 assert policies_q(net,head)['student_conservative'].score(scene,EvidenceTrace()) is not None
 print('PILOT_STATUS=PASS_UNTRAINED_TINY_20_SCENES_40_WORLDS_FRESH_BANK_UNOPENED',flush=True)
if __name__=='__main__':main()
