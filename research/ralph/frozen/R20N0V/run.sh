#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
SCRATCH=$(mktemp -d /dev/shm/ralph_r20m0h_runtime.XXXXXXXX)
export TMPDIR="$SCRATCH" XDG_CACHE_HOME="$SCRATCH/cache" TORCHINDUCTOR_CACHE_DIR="$SCRATCH/inductor"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENTS=NOT_VERIFIED DUAL=NOT_RUN
AUTH=NOT_SEARCHED TRAINED=NOT_RUN
finish(){
  local rc=$?
  echo '=== SEND BACK ==='
  echo 'PHASE=R20M0H_DUAL_OCCUPANCY_REGRET_AND_PINNED_AUTHORITY_DISCOVERY_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "INHERITED_PARENT_PARITY=$PARENTS"
  echo "DUAL_REGRET_REFERENCE=$DUAL"
  echo "SOURCE_AUTHORITY=$AUTH"
  echo "TRAINED_POLICY=$TRAINED"
  echo 'R20M0G_PARENT=MECHANICAL_PASS_190_190_AS_REPORTED'
  echo 'PROSPECTIVE_BANK=UNOPENED'
  echo 'POLICY_CALIBRATION=NONPROSPECTIVE_ONLY_IF_AUTHENTIC_SOURCE_FOUND'
  echo 'INFERENCE_PERSISTENCE=NONE'
  echo 'SCIENTIFIC_DISPOSITION=DUAL_EXACT_REFERENCE_ONLY_NATIVE_UTILITY_HOLD'
  echo "EXIT_STATUS=$rc"
  [[ -z "${SCRATCH:-}" ]] || rm -rf -- "$SCRATCH"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: run only in /dev/shm'; exit 1; }
[[ -x "$PY" ]] || { echo 'ERROR: Python environment not executable'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout not available'; exit 1; }
echo '[1/7] Seal verification and all frozen parent parity checks'
"$PY" -B verify_manifest.py
"$PY" -B verify_parent_parity.py
"$PY" -B verify_r20m0a_parity.py
"$PY" -B verify_r20m0b_parity.py
"$PY" -B verify_r20m0c_parity.py
"$PY" -B verify_r20m0d_parity.py
"$PY" -B verify_r20m0e_r1_parity.py
"$PY" -B verify_r20m0f_parity.py
"$PY" -B verify_r20m0g_parity.py
PARENTS=PASS
echo '[2/7] Inherited and new adversarial unit tests'
timeout --foreground --kill-after=5s 90s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$SCRATCH/tests.log"
COUNT=$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$SCRATCH/tests.log" | tail -1)
[[ "$COUNT" == '223' ]] || { echo "ERROR: expected 223 tests; observed $COUNT"; exit 1; }
TESTS="$COUNT/$COUNT"
echo '[3/7] Frozen R20M0G exact oracle-occupancy controls'
timeout --foreground --kill-after=5s 45s "$PY" -B -u -m src.regret_flow_demo
echo '[4/7] R20M0H executed-policy-occupancy controls and independent identity'
timeout --foreground --kill-after=5s 45s "$PY" -B -u -m src.on_policy_regret_demo
DUAL=PASS_BOTH_EXACT_IDENTITIES_WITH_DEPTH_DIVERGENCE
echo '[5/7] Read-only, filename-directed search for preserved R20L authority'
export ELPIS_AUTHORITY_REPORT="$SCRATCH/authority.json"
timeout --foreground --kill-after=5s 35s "$PY" -B -u -m src.authority_discovery
AUTH=BOUNDED_PROJECT_SCAN_COMPLETE
mapfile -t PAIR < <("$PY" -B -c 'import json,sys; x=json.load(open(sys.argv[1])); q=x["candidates"]; print(q[0][0]); print(q[0][1])' "$SCRATCH/authority.json" 2>/dev/null || true)
[[ -f "$SCRATCH/authority.json" ]] || { echo 'ERROR: authority report absent'; exit 1; }
NUM=$("$PY" -B -c 'import json,sys; x=json.load(open(sys.argv[1]));print(len(x["candidates"]))' "$SCRATCH/authority.json")
TRUNCATED=$("$PY" -B -c 'import json,sys; x=json.load(open(sys.argv[1]));print(int(x["truncated"]))' "$SCRATCH/authority.json")
echo '[6/7] Optional authentic seed-11 reconstruction, only on a unique SHA-pinned source'
if [[ -n "${ELPIS_R20L_SOURCE_TREE:-}" || -n "${ELPIS_R20L_ARCHIVE:-}" ]]; then
  echo 'EXPLICIT_NATIVE_AUTHORITY=SUPPLIED_BY_CALLER'
  AUTH=EXPLICIT_CALLER_AUTHORITY_SHA_CHECK_PENDING
elif [[ "$NUM" == '1' && "$TRUNCATED" == '0' && "${#PAIR[@]}" == '2' ]]; then
  case "${PAIR[0]}" in
    tree) export ELPIS_R20L_SOURCE_TREE="${PAIR[1]}"; AUTH=UNIQUE_VERIFIED_PROJECT_SOURCE_TREE ;;
    archive) export ELPIS_R20L_ARCHIVE="${PAIR[1]}"; AUTH=UNIQUE_VERIFIED_PROJECT_ARCHIVE ;;
    *) echo 'ERROR: unknown discovered source type'; exit 1 ;;
  esac
else
  AUTH=NO_UNIQUE_AUTHENTIC_SOURCE_WITHIN_BOUNDED_PROJECT_SEARCH
fi
if [[ -n "${ELPIS_R20L_SOURCE_TREE:-}" || -n "${ELPIS_R20L_ARCHIVE:-}" ]]; then
  # Explicit native archive must also be retained project authority, never the mailbox.
  if [[ -n "${ELPIS_R20L_ARCHIVE:-}" ]]; then
    "$PY" -B -c 'from pathlib import Path;import sys; p=Path(sys.argv[1]).resolve(strict=False); root=Path("/mnt/primesauce"); dl=root/"Downloads"; assert root in p.parents and dl not in p.parents,"archive must be in persistent project authority, not Downloads"' "$ELPIS_R20L_ARCHIVE"
  fi
  TRAINED=IN_PROGRESS_SEED11
  ELPIS_NATIVE_TMP="$SCRATCH" timeout --foreground --kill-after=10s 900s \
    "$PY" -B -u -m src.native_qualify | awk '{bytes+=length($0)+1;if(bytes>262144){print "ERROR: oversized native output">"/dev/stderr";exit 98}print;fflush()}'
  TRAINED=PASS_SEED11_HISTORICAL_BELIEF_HASHES_AND_72_NATIVE_ACTION_PARITY
  AUTH=AUTHENTIC_SOURCE_PINS_AND_NATIVE_TRAINING_PASS
else
  TRAINED=HOLD_NO_AUTHENTIC_SOURCE_BYTES
  echo 'TRAINED_POLICY=HOLD_NO_AUTHENTIC_SOURCE_BYTES'
fi
echo '[7/7] Post-execution source seals'
"$PY" -B verify_manifest.py
"$PY" -B verify_r20m0g_parity.py
PINS=PASS STATUS=PASS
