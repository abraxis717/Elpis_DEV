#!/usr/bin/env bash
# Minimal delta: install on NVMe once, verify frozen source, run only from tmpfs.
set -euo pipefail
MODE=${1:-run}
[[ "$MODE" == preflight || "$MODE" == pilot || "$MODE" == run ]] || { echo 'ERROR=MODE_MUST_BE_preflight_OR_pilot_OR_run' >&2; exit 2; }
PARENT=/mnt/primesauce/RALPH/research/R20N0/frozen/R20N0V
DEST=/mnt/primesauce/RALPH/research/R20N0/phases/R20N0W
if [[ ${ELPIS_LOCAL_TEST_OVERRIDE:-0} == 1 ]]; then
  PARENT=${ELPIS_TEST_PARENT:?must provide test parent}
  DEST=${ELPIS_TEST_DEST:?must provide test destination}
fi
PARENT_SHA=73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc
BUNDLE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PY=${ELPIS_PHASE_PYTHON:-python3}
[[ -d "$PARENT/src" && -f "$PARENT/SOURCE_SHA256.txt" ]] || { echo 'ERROR=MISSING_PERSISTENT_R20N0V_PARENT' >&2; exit 2; }
[[ -x "$PY" ]] || command -v "$PY" >/dev/null || { echo 'ERROR=MISSING_PYTHON' >&2; exit 2; }
[[ $(sha256sum "$PARENT/SOURCE_SHA256.txt" | cut -d' ' -f1) == "$PARENT_SHA" ]] || { echo 'ERROR=PARENT_MANIFEST_HASH_MISMATCH' >&2; exit 2; }
( cd "$PARENT" && sha256sum -c SOURCE_SHA256.txt --status ) || { echo 'ERROR=PARENT_FILE_PARITY_FAILED' >&2; exit 2; }
( cd "$BUNDLE" && sha256sum -c MANIFEST.sha256 --status ) || { echo 'ERROR=DELTA_SOURCE_MANIFEST_FAILED' >&2; exit 2; }
for item in src/voi_reference.py src/n0v_independent_reference.py; do
  grep -F "  $item" "$PARENT/SOURCE_SHA256.txt" >/dev/null || { echo "ERROR=PARENT_DEPENDENCY_UNPINNED:$item" >&2; exit 2; }
done
[[ $(sha256sum "$PARENT/src/voi_reference.py" | cut -d' ' -f1) == 5dad66d2da101eefdc9f7dc67c474ef9ca15f3e2821da0cf62457f78da67e1e9 ]] || exit 2
[[ $(sha256sum "$PARENT/src/n0v_independent_reference.py" | cut -d' ' -f1) == e07c3d34ae478373648e043f883bb36b2fd26e1378e1cdcb0201c29ca1e46edf ]] || exit 2
if [[ "$MODE" == preflight ]]; then
  echo 'PARENT_SOURCE_PARITY=PASS'
  echo 'DELTA_SOURCE_PARITY=PASS'
  echo 'PREFLIGHT_NO_DISK_MUTATION=PASS'
  exit 0
fi
mkdir -p -- "$(dirname "$DEST")"
if [[ -e "$DEST" || -L "$DEST" ]]; then
  [[ -d "$DEST" && ! -L "$DEST" ]] || { echo 'ERROR=EXISTING_DEST_NOT_DIRECTORY' >&2; exit 2; }
  cmp -- "$BUNDLE/MANIFEST.sha256" "$DEST/MANIFEST.sha256" || { echo 'ERROR=EXISTING_PHASE_MANIFEST_DRIFT' >&2; exit 2; }
  ( cd "$DEST" && sha256sum -c MANIFEST.sha256 --status ) || { echo 'ERROR=EXISTING_PHASE_SOURCE_DRIFT' >&2; exit 2; }
  echo 'PERSISTENT_INSTALLATION=VERIFIED_EXISTING'
else
  STAGE=$(mktemp -d "$(dirname "$DEST")/.R20N0W.stage.XXXXXXXX")
  trap 'rm -rf -- "$STAGE"' EXIT
  cp -a -- "$BUNDLE/." "$STAGE/"
  ( cd "$STAGE" && sha256sum -c MANIFEST.sha256 --status ) || exit 2
  mv -T -- "$STAGE" "$DEST"
  STAGE=''
  trap - EXIT
  chmod -R a-w -- "$DEST"
  echo 'PERSISTENT_INSTALLATION=PASS'
fi
WORK=$(mktemp -d /dev/shm/elpis_r20n0w.XXXXXXXX)
trap 'rm -rf -- "$WORK"' EXIT
cp -a -- "$DEST/." "$WORK/"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PARENT:$WORK/src"
"$PY" -m unittest discover -s "$WORK/tests" -p 'test_*.py' -v
"$PY" -B "$WORK/src/n0w_residual_ceiling.py" pilot
if [[ "$MODE" == pilot ]]; then
  echo "LOCAL_PILOT_PASS_SOURCE=$DEST"
  exit 0
fi
"$PY" -B "$WORK/src/n0w_residual_ceiling.py" evaluate
( cd "$DEST" && sha256sum -c MANIFEST.sha256 --status ) || { echo 'ERROR=PERSISTENT_POSTRUN_MANIFEST_DRIFT' >&2; exit 2; }
( cd "$PARENT" && sha256sum -c SOURCE_SHA256.txt --status ) || { echo 'ERROR=PARENT_POSTRUN_DRIFT' >&2; exit 2; }
echo "PERSISTENT_SOURCE=$DEST"
echo "PERSISTENT_SOURCE_SHA256=$(sha256sum "$DEST/MANIFEST.sha256" | cut -d' ' -f1)"
echo "FROZEN_PARENT_SHA256=$PARENT_SHA"
echo 'FILES_ADDED=5'
echo 'FILES_MODIFIED=0'
echo 'RUNTIME_STORAGE=TMPFS'
echo 'RUNTIME_PERSISTENCE=NONE'
echo 'PERSISTENT_INSTALLATION=VERIFIED'
echo 'EXIT_STATUS=0'
