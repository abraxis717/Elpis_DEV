#!/usr/bin/env bash
# R20N0AA: verified six-file persistent delta; all execution strictly in /dev/shm.
set -euo pipefail
MODE=${1:-run}
[[ $MODE == preflight || $MODE == pilot || $MODE == run ]] || { echo 'ERROR=BAD_MODE' >&2;exit 2; }
ROOT=/mnt/primesauce/RALPH/research/R20N0
PV="$ROOT/frozen/R20N0V"; PW="$ROOT/phases/R20N0W"; PX="$ROOT/phases/R20N0X"
PY_PARENT="$ROOT/phases/R20N0Y"; PZ="$ROOT/phases/R20N0Z"; DEST="$ROOT/phases/R20N0AA"
if [[ ${ELPIS_LOCAL_TEST_OVERRIDE:-0} == 1 ]]; then
  PV=${ELPIS_TEST_PARENT_V:?}; PW=${ELPIS_TEST_PARENT_W:?}; PX=${ELPIS_TEST_PARENT_X:?}
  PY_PARENT=${ELPIS_TEST_PARENT_Y:?}; PZ=${ELPIS_TEST_PARENT_Z:?}; DEST=${ELPIS_TEST_DEST:?}
fi
PV_SHA=73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc
PW_SHA=4b9af13c85d3f8becd7f4c409edf21556615370ff386b56b305199ba05565559
PX_SHA=ee5f478b174d1db5ba7b5a8156cb5d285d42f5554967c85cbc283936613945c7
PY_SHA=31978fc96284b994ade0586231b728bcf9470e1b9924e166d685be8e686a1278
PZ_SHA=6a2edfdfd93c55d473a48e60a6974e59432df42cc7062887d677731134c6cf20
BUNDLE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PYBIN=${ELPIS_PHASE_PYTHON:-/mnt/primesauce/models/Elpis.MemT_DSV4Flash/PyTorch/DEV/venvs/torch-2.9.1-cu128/bin/python}
[[ -x "$PYBIN" ]] || { echo 'ERROR=MISSING_PINNED_PYTHON' >&2;exit 2; }
for p in "$PV/SOURCE_SHA256.txt:$PV_SHA" "$PW/MANIFEST.sha256:$PW_SHA" \
         "$PX/MANIFEST.sha256:$PX_SHA" "$PY_PARENT/MANIFEST.sha256:$PY_SHA" \
         "$PZ/MANIFEST.sha256:$PZ_SHA"; do
  f=${p%%:*};expected=${p##*:}
  [[ -f $f && $(sha256sum "$f" | cut -d' ' -f1) == "$expected" ]] || { echo "ERROR=PARENT_MANIFEST:$f" >&2; exit 2; }
done
for entry in "$PV:SOURCE_SHA256.txt" "$PW:MANIFEST.sha256" "$PX:MANIFEST.sha256" \
             "$PY_PARENT:MANIFEST.sha256" "$PZ:MANIFEST.sha256" "$BUNDLE:MANIFEST.sha256";do
  dir=${entry%:*};name=${entry##*:}
  (cd "$dir" && sha256sum -c "$name" --status) || { echo "ERROR=SOURCE_PIN:$dir" >&2;exit 2; }
done
echo 'SOURCE_PINS=PASS_V_W_X_Y_Z_PLUS_AA'
if [[ $MODE == preflight ]];then echo 'PREFLIGHT_NO_PERSISTENT_MUTATION=PASS';exit 0;fi
STAGE='';WORK=''
cleanup(){
  local rc=$?
  trap - EXIT;set +e
  for d in "$WORK" "$STAGE";do
    if [[ -n $d && -d $d ]];then
      chmod -R u+w -- "$d" >/dev/null 2>&1
      rm -rf -- "$d" || { echo "ERROR=VOLATILE_OR_STAGE_CLEANUP:$d" >&2;rc=1; }
    fi
  done
  exit "$rc"
}
trap cleanup EXIT
mkdir -p -- "$(dirname "$DEST")"
if [[ -e $DEST || -L $DEST ]];then
  [[ -d $DEST && ! -L $DEST ]] || { echo 'ERROR=INVALID_EXISTING_DEST' >&2;exit 2; }
  cmp "$BUNDLE/MANIFEST.sha256" "$DEST/MANIFEST.sha256" >/dev/null || { echo 'ERROR=EXISTING_MANIFEST_DRIFT' >&2;exit 2; }
  (cd "$DEST" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=EXISTING_SOURCE_DRIFT' >&2;exit 2; }
  echo 'PERSISTENT_INSTALLATION=VERIFIED_EXISTING'
else
  STAGE=$(mktemp -d "$(dirname "$DEST")/.R20N0AA.stage.XXXXXXXX")
  cp -a -- "$BUNDLE/." "$STAGE/"
  (cd "$STAGE" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=STAGED_SOURCE_DRIFT' >&2;exit 2; }
  mv -T -- "$STAGE" "$DEST";STAGE=''
  chmod -R a-w -- "$DEST"
  echo 'PERSISTENT_INSTALLATION=PASS'
fi
WORK=$(mktemp -d /dev/shm/elpis_r20n0aa.XXXXXXXX)
cp -a -- "$DEST/." "$WORK/"
chmod -R u+w -- "$WORK"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' XDG_CACHE_HOME="$WORK/.cache" TMPDIR="$WORK"
export PYTHONPATH="$PV:$PW/src:$PX/src:$PY_PARENT/src:$PZ/src:$WORK/src"
(cd "$WORK" && "$PYBIN" -B -m unittest discover -s "$WORK/tests" -p 'test_n0aa.py' -v)
(cd "$WORK" && "$PYBIN" -B "$WORK/src/n0aa_last_read_study.py" pilot)
if [[ $MODE == run ]];then
  (cd "$WORK" && timeout 1800s "$PYBIN" -B "$WORK/src/n0aa_last_read_study.py" evaluate)
fi
for entry in "$PV:SOURCE_SHA256.txt" "$PW:MANIFEST.sha256" "$PX:MANIFEST.sha256" \
             "$PY_PARENT:MANIFEST.sha256" "$PZ:MANIFEST.sha256" "$DEST:MANIFEST.sha256";do
  dir=${entry%:*};name=${entry##*:}
  (cd "$dir" && sha256sum -c "$name" --status) || { echo "ERROR=POSTRUN_SOURCE_DRIFT:$dir" >&2;exit 2; }
done
chmod -R u+w -- "$WORK";rm -rf -- "$WORK";WORK=''
echo 'RUNTIME_CLEANUP=PASS'
echo 'PERSISTENT_SOURCE='"$DEST"
echo 'PERSISTENT_SOURCE_SHA256='"$(sha256sum "$DEST/MANIFEST.sha256" | cut -d' ' -f1)"
echo 'FROZEN_PARENT_SHA256='"$PV_SHA"
echo 'R20N0W_PARENT_SHA256='"$PW_SHA"
echo 'R20N0X_PARENT_SHA256='"$PX_SHA"
echo 'R20N0Y_PARENT_SHA256='"$PY_SHA"
echo 'R20N0Z_PARENT_SHA256='"$PZ_SHA"
echo 'FILES_ADDED=6'
echo 'FILES_MODIFIED=0'
echo 'HANDOFF_BYTES='"${ELPIS_HANDOFF_BYTES:-not_provided}"
echo 'RUNTIME_STORAGE=TMPFS'
echo 'INFERENCE_NVME_WRITES=NONE_BY_DESIGN'
echo 'PERSISTENT_INSTALLATION=VERIFIED'
echo 'EXIT_STATUS=0'
