"""Small NONPROSPECTIVE mechanic check with untrained weights, no old banks."""
import torch
from .matched_action_gain import GainNet
from .n0p_iid_option_replication import evaluate_panel,aggregate
if __name__=='__main__':
    torch.manual_seed(991173)
    m=GainNet().eval()
    rows=evaluate_panel(m,11,0,'n8_informative',count=2)
    rows+=evaluate_panel(m,11,None,'weak_negative',count=2)
    ag=aggregate(rows)
    print('PILOT_FAMILIES='+repr(tuple(ag)),flush=True)
    print('PILOT_STATUS=UNTRAINED_MECHANICS_ONLY_PROSPECTIVE_UNOPENED',flush=True)
