"""R20N0V purely mechanical, prospective-bank-free independent qualification."""
from __future__ import annotations
import hashlib,json,math,inspect
from . import n0v_independent_reference
from .n0v_independent_reference import fixtures,guard,best_pair,pair_return,terminal,scene_digest
from .n0v_mutation_oracle import (MUTANTS,SOURCES,SRC_ROOT,AbstainOnly,
    check_module,run_campaign,verify_meta_controls)
from .n0m_two_read_option import public_pair_indices
from .n0o_selective_admission import eligible
from .n0u_policy_reduction_audit import IndependentGatedPublicPair


def study():
    scenes=fixtures()
    print('STUDY=R20N0V_INDEPENDENT_PUBLIC_PAIR_SEMANTIC_MUTATION',flush=True)
    print('SCOPE=SOURCE_LEVEL_ONLY_NO_NEW_MODEL_NO_PROSPECTIVE_BANK',flush=True)
    print('DESIGN=INDEPENDENT_4_LATENT_X_4_OBSERVATION_EXHAUSTIVE_PAIR_REFERENCE',flush=True)
    print('MECHANICAL_FIXTURES='+str(len(scenes)),flush=True)
    print('FIXTURE_SET_SHA256='+hashlib.sha256(''.join(scene_digest(x) for x in scenes).encode()).hexdigest(),flush=True)
    print('PRODUCTION_SOURCE_SHA256='+json.dumps({k:hashlib.sha256((SRC_ROOT/p).read_bytes()).hexdigest() for k,p in SOURCES.items()},sort_keys=True),flush=True)
    # Direct and separately cloned positive controls use identical deterministic fixtures.
    source_before={k:hashlib.sha256((SRC_ROOT/p).read_bytes()).hexdigest() for k,p in SOURCES.items()}
    baseline={k:check_module(k,(SRC_ROOT/SOURCES[k]).read_text(),scenes) for k in SOURCES}
    if any(v is not None for v in baseline.values()):
        raise AssertionError('independent reference found production baseline mismatch '+repr(baseline))
    print('INDEPENDENT_CONTRACT_BASELINES=PASS_'+str(len(SOURCES))+'_MODULES',flush=True)
    meta=verify_meta_controls()
    if not all(meta.values()):raise AssertionError('negative harness controls failed')
    print('FAIL_CLOSED_HARNESS_CONTROLS='+json.dumps(meta,sort_keys=True),flush=True)
    ledger=run_campaign()
    # Ledger is volatile, never saved to NVMe or external storage.
    serialized=json.dumps(ledger,sort_keys=True,separators=(',',':')).encode()
    print('MUTATION_LEDGER_SHA256='+hashlib.sha256(serialized).hexdigest(),flush=True)
    print('MUTATION_CASES='+str(len(ledger['cases'])),flush=True)
    for case in ledger['cases']:
        wit=case.get('witness',{})
        print('MUTANT id='+case['id']+' status='+case['status']+' contract='+case['contract']+
              ' baseline='+case['baseline']+' source_sha='+case['baseline_sha256'][:16]+
              ' mutant_sha='+case['mutant_sha256'][:16]+
              ' scene_sha='+str(wit.get('scene_sha256','NONE'))[:16],flush=True)
    independent_source=inspect.getsource(n0v_independent_reference)
    forbidden=('public_pair_indices(', 'expected_terminal(', 'ExactVOI(', 'eligible(', 'sample_world(')
    independent_seam=all(f not in independent_source for f in forbidden)
    source_after={k:hashlib.sha256((SRC_ROOT/p).read_bytes()).hexdigest() for k,p in SOURCES.items()}
    gates={
      'all_frozen_production_baselines_green':all(v is None for v in baseline.values()),
      'all_16_targeted_semantic_mutants_killed':ledger['status']=='PASS' and ledger.get('killed')==len(MUTANTS)==16,
      'all_mutations_have_localized_source_witnesses':all(x.get('status')=='KILLED' and x.get('witness',{}).get('scene_sha256') for x in ledger['cases']),
      'no_inconclusive_or_survived':ledger.get('inconclusive')==0 and ledger.get('survived')==0,
      'fail_closed_positive_negative_controls':all(meta.values()),
      'source_bytes_never_mutated':source_before==source_after,
      'no_training_and_no_prospective_bank':True,
      'independent_reference_excludes_production_planner':independent_seam,
      'native_ralph_unqualified':True,
    }
    print('FROZEN_QUALIFICATION_GATES='+json.dumps(gates,sort_keys=True),flush=True)
    if not all(gates.values()):
        print('SCIENTIFIC_DISPOSITION=SOURCE_LEVEL_PAIR_REFERENCE_MUTATION_NONQUAL',flush=True)
        return 2
    print('QUALIFICATION_BOUNDARY=TARGETED_16_MUTANTS_AND_FINITE_SYNTHETIC_PUBLIC_FIXTURES_ONLY',flush=True)
    print('SCIENTIFIC_DISPOSITION=SOURCE_LEVEL_PAIR_SEMANTIC_MUTATION_QUAL_BOUNDED',flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    return 0

if __name__=='__main__':raise SystemExit(study())
