# R17 environment

- Python 3.11.18, torch 2.8.0+cu128 (CPU execution), numpy 2.4.6, onnx 1.24.0, onnxruntime 1.32.0.
- `OMP_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`; benchmarks with 1 and 4 torch threads.
- Host: 4-core Intel Xeon, 15 GB, no CUDA device. The cloud container restarted during the programme: the baseline
  qualification ran on kernel 6.18.44-fc-v5705 (2.60 GHz), later runs on 6.18.44-fc-v5796 (2.10 GHz). Training
  resumes exactly from its saved state after a restart. All runtime cells are from one host.
- Qualification needs an environment installed (editable) from the tree under test.

Tested code commit: `51faed6` (`src/` and `qualification/` are unchanged after it; later commits change `tools/`,
documents and evidence).
