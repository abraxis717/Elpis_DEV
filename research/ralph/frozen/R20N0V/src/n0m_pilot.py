"""Tiny nonprospective mechanics-only smoke, deliberately untrained."""
import json,torch
from .matched_action_gain import GainNet
from .n0m_two_read_option import paired_eval,aggregate
if __name__=='__main__':
 torch.manual_seed(9197)
 model=GainNet().eval()
 rows=paired_eval(model,97111,count=2,families=('n16_informative','n8_neutral_four'))
 for k,v in aggregate(rows).items():
  print('PILOT family=%s '%k+json.dumps({f:round(g,5) if isinstance(g,float) else g for f,g in v.items()},sort_keys=True),flush=True)
 print('PILOT_STATUS=MECHANICS_ONLY_PROSPECTIVE_UNOPENED',flush=True)
