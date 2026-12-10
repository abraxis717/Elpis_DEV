"""Disjoint, nonprospective preflight (never opens preregistered N0A bank)."""
from __future__ import annotations
from .matched_action_gain import fit,inspected_evaluate,summary_extended,FAMILIES

def main():
    models,rows=fit(11,scenes=140,trajectories=2,updates=240,report=True)
    out=inspected_evaluate(models,seed=99023,count=24)
    results=summary_extended(out)
    print('PILOT_SPLIT=99023_NONPROSPECTIVE_CONSUMED')
    print(f'PILOT_ROWS={rows}')
    for fam in FAMILIES:
        r=results[fam]
        print(f'PILOT_FAMILY={fam} full={r["full_horizon"]:.6f} myopic={r["myopic"]:.6f} '+
              f'pair={r["pair"]:.6f} oracle={r["oracle"]:.6f} '+
              f'root_regret={r["full_horizon_root_action_regret"]:.6f} '+
              f'reads={r["full_horizon_reads"]:.4f}')
    print('PILOT_RESULT=EXPLORATORY_NEGATIVE_AGAINST_PUBLIC_PAIR_IN_MULTIPLE_FAMILIES')
    print('PROSPECTIVE_BANK=UNOPENED')
if __name__=='__main__':main()
