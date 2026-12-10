"""Nonprospective, untrained, bounded smoke. Never counts as scientific utility."""
import torch,json
from .matched_action_gain import GainNet
from .n0o_selective_admission import FAMILIES_O,paired_eval,summary,eligible,scene_for
if __name__=='__main__':
    torch.manual_seed(99013)
    model=GainNet().eval()
    families=('n6_iid_alias','n7_informative','n8_informative','n10_informative',
              'n12_informative','n16_informative','n16_neutral_twelve',
              'weak_negative','redundant_negative')
    result=summary(paired_eval(model,113007,count=2,families=families))
    print('PILOT '+json.dumps(result,sort_keys=True),flush=True)
    print('PILOT_STATUS=UNTRAINED_MECHANICS_ONLY_PROSPECTIVE_UNOPENED',flush=True)
