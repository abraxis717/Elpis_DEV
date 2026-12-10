"""Untrained, non-prospective, mechanical execution pilot only."""
from __future__ import annotations
import math,json,torch
from .matched_action_gain import GainNet
from .n0q_learned_option_admission import scene_q
from .n0t_option_execution_factorial import execution_policies,exact_panel_scene

def main():
 torch.manual_seed(2222);torch.set_num_threads(1)
 model=GainNet().eval();ps=execution_policies(model)
 for fam in ('n6_iid_alias','n8_informative','n16_informative','n16_neutral_twelve','weak_negative'):
  scene=scene_q(73737,fam)
  row=exact_panel_scene(scene,ps)
  if not all(math.isfinite(row[k]) for k in ('base','legacy','public_first','pair_terminal','public_first_terminal')):
   raise AssertionError('untrained pilot nonfinite')
  if len(scene.sources)>16:raise AssertionError('unbounded pilot')
  print('PILOT_PUBLIC_SCENE '+fam+' '+json.dumps({'eligible':row['eligible'],'expected_legacy':round(row['legacy'],6),'expected_public_first':round(row['public_first'],6),'expected_terminal':round(row['pair_terminal'],6),'exact_nodes':row['nodes']},sort_keys=True),flush=True)
 print('PILOT_STATUS=UNTRAINED_MECHANICAL_ONLY_PROSPECTIVE_UNOPENED',flush=True)
if __name__=='__main__':main()
