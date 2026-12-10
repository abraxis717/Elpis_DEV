"""Very small untrained public scenes, not the prospective bank."""
import torch
from .matched_action_gain import GainNet
from .n0q_learned_option_admission import OptionValueNet,scene_q
from .n0o_selective_admission import policies
from .n0s_exact_option_regret_ceiling import choice_row,HEADS

torch.set_num_threads(1)
torch.manual_seed(61)
model=GainNet().eval()
heads={name:OptionValueNet().eval() for name in HEADS}
p=policies(model)
for i,f in enumerate(('n6_iid_alias','n8_informative','n10_expensive','n16_informative','weak_negative')):
 s=scene_q(18888201+i*317,f)
 r=choice_row(s,p['learned_guard'],p['always_option'],heads)
 assert r['oracle_ceiling_vs_fixed']>=-1e-8
 print('PILOT_PUBLIC_SCENE family=%s eligible=%d exact_nodes=%d ceiling=%.6f'%(f,r['eligible'],r['exact_nodes'],r['oracle_ceiling_vs_fixed']),flush=True)
print('PILOT_STATUS=PASS_UNTRAINED_DISJOINT_PUBLIC_SCENES_PROSPECTIVE_UNOPENED',flush=True)
