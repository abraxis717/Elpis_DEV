# Development environment

| Item | Value |
|---|---|
| Python | 3.11 (qualified here: 3.11.18; predecessor receipts: 3.11.9) |
| torch | 2.8.0 (PyPI Linux x86_64 wheel, `2.8.0+cu128`) |
| numpy | 2.4.6 |
| Pins | `requirements-lock.txt` (full `uv pip freeze`, including the CUDA runtime wheels) |
| Setup | `environment/setup_env.sh [venv-dir]` |

## CPU path

The pinned wheel runs on CPU when no GPU is present (`torch.cuda.is_available()`
is `False`). That is the path every qualification in `qualification/` uses.

A smaller CPU-only install is possible with the PyTorch CPU index
(`pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`).
It was **not executed** during this programme (that host was not reachable),
so it is not a qualified configuration.

## CUDA path

The lock file carries the CUDA 12.8 runtime wheels, so the same environment is
usable on the intended NVIDIA RTX PRO 4000 Blackwell (SM120, CUDA 12.8).
**No GPU execution or hardware qualification has been performed**; CPU results
say nothing about that device.

## Optional: Chronos interpreter

`UCB/tests/CHRONOS_QUAL.py` needs a second interpreter (Python 3.12, torch
2.9.1+cpu, einops) and the Chronos3 checkpoint and native model source. Neither
is part of this repository; the suite reports BLOCKED without them.
