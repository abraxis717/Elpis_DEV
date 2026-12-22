#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
STAGE=entry
trap 'rc=$?; if (( rc )); then python3 -I -S -B package.py --hold "$STAGE" "$rc" || { printf "\n===== SEND BACK =====\nSTATUS=HOLD\nSTAGE=%s\nRC=%s\nWORKSPACE=%s\n" "$STAGE" "$rc" "$PWD"; for f in verify.log compile.log fixture.log ubsan.log tsan.err actual.err adjudication.log; do if [[ -f "$f" ]]; then echo "=== $f TAIL ==="; tail -c 1500 "$f"; echo; fi; done; }; fi' EXIT
mountpoint -q /mnt/primesauce
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1
STAGE=package_integrity
sha256sum -c SHA256SUMS > package_input.log
STAGE=predecessor_integrity
python3 -I -S -B verify.py > verify.log 2>&1
STAGE=source_derivation
python3 -I -S -B derive.py > derive.log 2>&1
python3 -I -S -B - <<'PY' >> derive.log
import hashlib,json
from pathlib import Path
for n,h in json.loads(Path('spec.json').read_text())['source_build_sha'].items():
 assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==h,n
 print(n,h)
PY
STAGE=model_authority
ROOT=/mnt/primesauce/models/Chronos3
NATIVE="$ROOT/research/TEMP_R2A_20261212T144126Z.3XyDvz"
PY="$ROOT/runtime/cpu-reference/bin/python"
export ROOT NATIVE PYTHONPATH="$NATIVE" CUDA_VISIBLE_DEVICES='' CHRONOS3_FUSED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
printf '%s  %s\n' \
 c4e1ee69265044580455e5dd2dbafb7b5d57f64935b2cef6d9441b3f9a45b20c "$NATIVE/PAYLOAD_SHA256SUMS" \
 cb2bcc4c3fdd82bf1a76c19f1265c2eea42eb0639f010239e5f35bd9417ed582 "$ROOT/chronos-3-tiny/model.safetensors" \
 987951c221b210544209b1a5bf35dd7406f5eb5923d92a796c1667fcd9e383d5 "$ROOT/chronos-3-tiny/config.json" | sha256sum -c - > model_pins.log
(cd "$NATIVE"; sha256sum -c PAYLOAD_SHA256SUMS) >> model_pins.log
test "$(cat "$ROOT/acquisition/model_revision.txt")" = 2e83f1493447bff4ff28c9e810298afca3d52273
test -x "$PY"
MEM=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); (( MEM >= 4*1024*1024 ))
cc --version > compiler.log
lscpu > cpu.log
STAGE=compile
flags=(-std=c11 -Wall -Wextra -Werror -pedantic -ffp-contract=off -fno-fast-math -pthread -DCOORD_MODE=3 -mavx2)
src=(typed.c dyadic.c relation.c chx.c fused.c cortex.c tbcc.c quant.c e0.c)
{ cc -O3 -march=native "${flags[@]}" -shared -fPIC binding.c -L. -lspine -Wl,-rpath,'$ORIGIN' -Wl,--version-script=binding.exports -Wl,-z,defs -lm -o libbinding.so
  cc -O3 -march=native "${flags[@]}" binding_fixture.c "${src[@]}" -L. -lbinding -lspine -Wl,-rpath,'$ORIGIN' -lm -o binding_fixture
  cc -O3 -march=native "${flags[@]}" -shared -fPIC binding_fixture.c "${src[@]}" -L. -lbinding -lspine -Wl,-rpath,'$ORIGIN' -lm -o binding_fixture.so
  cc -O1 "${flags[@]}" -fsanitize=undefined -fno-sanitize-recover=all binding_fixture.c binding.c spine.c "${src[@]}" -lm -o binding_ubsan
  cc -O1 -g "${flags[@]}" -fsanitize=thread binding_fixture.c binding.c spine.c "${src[@]}" -lm -o binding_tsan; } > compile.log 2>&1
nm -D --undefined-only libbinding.so > binding_imports.log
nm -D --defined-only libbinding.so > binding_exports.log
STAGE=ordinary_mechanics
timeout 90 ./binding_fixture > fixture.log 2>fixture.err
STAGE=ubsan
timeout 90 ./binding_ubsan > ubsan.log 2>ubsan.err
STAGE=tsan
TSAN_OPTIONS=halt_on_error=1 timeout 90 ./binding_tsan > tsan.log 2>tsan.err
STAGE=actual_chronos
timeout 300 "$PY" -B evaluate.py > actual.json 2>actual.err
STAGE=adjudication
python3 -I -S -B adjudicate.py > adjudication.log 2>&1
STAGE=packaging
python3 -I -S -B package.py
