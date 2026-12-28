#!/usr/bin/env bash
# Train any size: ./train_elpis.sh --target-params 750M --dataset DIR --output-dir DIR
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$here/src:$here/Tower/src:$here/OODA/src:$here/OODA/Hermes/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" -m elpis_unified.scale.train "$@"
