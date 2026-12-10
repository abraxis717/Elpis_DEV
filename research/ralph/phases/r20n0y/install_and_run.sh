#!/usr/bin/env bash
# R20N0Y small, persistent source DELTA. All training/evaluation in volatile memory.
set -euo pipefail
MODE=${1:-run}
[[ "$MODE" == preflight || "$MODE" == pilot || "$MODE" == run ]] || { echo 'ERROR=BAD_MODE' >&2; exit 2; }
ROOT=/mnt/primesauce/RALPH/research/R20N0
PV="$ROOT/frozen/R20N0V"
PW="$ROOT/phases/R20N0W"
PX="$ROOT/phases/R20N0X"
DEST="$ROOT/phases/R20N0Y"
if [[ ${ELPIS_LOCAL_TEST_OVERRIDE:-0} == 1 ]]; then
  PV=${ELPIS_TEST_PARENT_V:?}
  PW=${ELPIS_TEST_PARENT_W:?}
  PX=${ELPIS_TEST_PARENT_X:?}
  DEST=${ELPIS_TEST_DEST:?}
fi
PV_SHA=73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc
PW_SHA=4b9af13c85d3f8becd7f4c409edf21556615370ff386b56b305199ba05565559
PX_SHA=ee5f478b174d1db5ba7b5a8156cb5d285d42f5554967c85cbc283936613945c7
BUNDLE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PY=${ELPIS_PHASE_PYTHON:-/mnt/primesauce/models/Elpis.MemT_DSV4Flash/PyTorch/DEV/venvs/torch-2.9.1-cu128/bin/python}
[[ -x "$PY" ]] || { echo 'ERROR=MISSING_PINNED_PYTHON' >&2; exit 2; }
[[ -f "$PV/SOURCE_SHA256.txt" && -f "$PW/MANIFEST.sha256" && -f "$PX/MANIFEST.sha256" ]] || {
  echo 'ERROR=PERSISTENT_PARENT_MISSING' >&2; exit 2;
}
[[ $(sha256sum "$PV/SOURCE_SHA256.txt" | cut -d' ' -f1) == "$PV_SHA" ]] || { echo 'ERROR=V_MANIFEST_HASH' >&2;exit 2; }
[[ $(sha256sum "$PW/MANIFEST.sha256" | cut -d' ' -f1) == "$PW_SHA" ]] || { echo 'ERROR=W_MANIFEST_HASH' >&2;exit 2; }
[[ $(sha256sum "$PX/MANIFEST.sha256" | cut -d' ' -f1) == "$PX_SHA" ]] || { echo 'ERROR=X_MANIFEST_HASH' >&2;exit 2; }
(cd "$PV" && sha256sum -c SOURCE_SHA256.txt --status) || { echo 'ERROR=V_SOURCE_DRIFT' >&2;exit 2; }
(cd "$PW" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=W_SOURCE_DRIFT' >&2;exit 2; }
(cd "$PX" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=X_SOURCE_DRIFT' >&2;exit 2; }
(cd "$BUNDLE" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=NEW_SOURCE_DRIFT' >&2;exit 2; }
echo 'SOURCE_PINS=PASS_V_W_X_PLUS_DELTA'
if [[ "$MODE" == preflight ]]; then
  echo 'PREFLIGHT_NO_PERSISTENT_MUTATION=PASS'
  exit 0
fi
STAGE=''; WORK=''
cleanup() {
  local rc=$?
  trap - EXIT
  set +e
  if [[ -n "$WORK" && -d "$WORK" ]];then
    chmod -R u+w -- "$WORK" >/dev/null 2>&1
    rm -rf -- "$WORK" || { echo 'ERROR=TMPFS_CLEANUP' >&2; rc=1; }
  fi
  if [[ -n "$STAGE" && -d "$STAGE" ]];then
    chmod -R u+w -- "$STAGE" >/dev/null 2>&1
    rm -rf -- "$STAGE" || { echo 'ERROR=STAGE_CLEANUP' >&2; rc=1; }
  fi
  exit "$rc"
}
trap cleanup EXIT
mkdir -p -- "$(dirname "$DEST")"
if [[ -e "$DEST" || -L "$DEST" ]];then
  [[ -d "$DEST" && ! -L "$DEST" ]] || { echo 'ERROR=DEST_NOT_DIR' >&2;exit 2; }
  cmp -- "$BUNDLE/MANIFEST.sha256" "$DEST/MANIFEST.sha256" >/dev/null || { echo 'ERROR=EXISTING_SOURCE_MANIFEST_DRIFT' >&2;exit 2; }
  (cd "$DEST" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=EXISTING_SOURCE_DRIFT' >&2;exit 2; }
  echo 'PERSISTENT_INSTALLATION=VERIFIED_EXISTING'
else
  STAGE=$(mktemp -d "$(dirname "$DEST")/.R20N0Y.stage.XXXXXXXX")
  cp -a -- "$BUNDLE/." "$STAGE/"
  (cd "$STAGE" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=STAGED_SOURCE_DRIFT' >&2;exit 2; }
  mv -T -- "$STAGE" "$DEST"
  STAGE=''
  chmod -R a-w -- "$DEST"
  echo 'PERSISTENT_INSTALLATION=PASS'
fi
WORK=$(mktemp -d /dev/shm/elpis_r20n0y.XXXXXXXX)
cp -a -- "$DEST/." "$WORK/"
chmod -R u+w -- "$WORK"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' XDG_CACHE_HOME="$WORK/.cache" TMPDIR="$WORK"
export PYTHONPATH="$PV:$PW/src:$PX/src:$WORK/src"
# IMPORTANT: a foreign CWD may contain another src package (e.g. Cathedral).
(cd "$WORK" && "$PY" -B -m unittest discover -s "$WORK/tests" -p 'test_n0y.py' -v)
(cd "$WORK" && "$PY" -B "$WORK/src/n0y_ood_myopic_audit.py" pilot)
if [[ "$MODE" == run ]]; then
  (cd "$WORK" && "$PY" -B "$WORK/src/n0y_ood_myopic_audit.py" evaluate)
fi
(cd "$PV" && sha256sum -c SOURCE_SHA256.txt --status) || { echo 'ERROR=POSTRUN_V_DRIFT' >&2;exit 2; }
(cd "$PW" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=POSTRUN_W_DRIFT' >&2;exit 2; }
(cd "$PX" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=POSTRUN_X_DRIFT' >&2;exit 2; }
(cd "$DEST" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=POSTRUN_Y_DRIFT' >&2;exit 2; }
chmod -R u+w -- "$WORK"
rm -rf -- "$WORK"
WORK=''
echo 'RUNTIME_CLEANUP=PASS'
echo "PERSISTENT_SOURCE=$DEST"
echo "PERSISTENT_SOURCE_SHA256=$(sha256sum "$DEST/MANIFEST.sha256" | cut -d' ' -f1)"
echo "FROZEN_PARENT_SHA256=$PV_SHA"
echo "R20N0W_PARENT_SHA256=$PW_SHA"
echo "R20N0X_PARENT_SHA256=$PX_SHA"
echo 'FILES_ADDED=5'
echo 'FILES_MODIFIED=0'
echo "HANDOFF_BYTES=${ELPIS_HANDOFF_BYTES:-not_provided}"
echo 'RUNTIME_STORAGE=TMPFS'
echo 'RUNTIME_PERSISTENCE=NONE'
echo 'INFERENCE_NVME_WRITES=NONE_BY_DESIGN'
echo 'PERSISTENT_INSTALLATION=VERIFIED'
echo 'EXIT_STATUS=0'
