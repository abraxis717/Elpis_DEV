#!/usr/bin/env bash
# Create the pinned CPU/CUDA development environment (Python 3.11, torch 2.8.0).
#
#   environment/setup_env.sh [venv-dir]          # default: .venv (git-ignored)
#   PYTHON=/path/to/python3.11 environment/setup_env.sh
#
# The torch wheel on PyPI for Linux x86_64 is the CUDA 12.8 build (2.8.0+cu128),
# the same build the predecessor qualification pinned. It runs on CPU without a
# GPU. See environment/README.md for the CPU-only alternative.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=${1:-.venv}
PYTHON=${PYTHON:-python3.11}
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version' \
  || { echo "Python 3.11 is required (set PYTHON=...)" >&2; exit 2; }
if command -v uv >/dev/null 2>&1; then
  uv venv --python "$PYTHON" "$VENV"
  uv pip install --python "$VENV/bin/python" -r environment/requirements-lock.txt
  uv pip install --python "$VENV/bin/python" --no-deps -e .
else
  "$PYTHON" -m venv "$VENV"
  "$VENV/bin/python" -m pip install -r environment/requirements-lock.txt
  "$VENV/bin/python" -m pip install --no-deps -e .
fi
"$VENV/bin/python" -c 'import torch, numpy; print("torch", torch.__version__, "numpy", numpy.__version__)'
echo "activate with: source $VENV/bin/activate"
