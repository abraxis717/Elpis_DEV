# Elpis Tower - R6 source-only snapshot

Independent Python/PyTorch architecture library. R5 module sources are unchanged.

Requires Python >=3.10, torch >=2.6 and NumPy (existing environment; no model downloads). From an extracted archive, use `PYTHONPATH=src python -B qualification/integration/smoke_r5.py` The ZIP is not a wheel or formal PyPI release.

- Dense and MoE: `elpis_tower.architectures.dense` and `.moe`.
- Evidence-capable hybrid: `elpis_tower.architectures.hybrid.Tower`.
- Geometry and exact budgets: `elpis_tower.config` and `.architectures.hybrid.budget`.
- PLE/N-gram: research primitives; not integrated into the canonical constructor.
- HQR is recovered; R1's historical status and final smoke message are superseded by R2/R3.
- No learned weights, native binaries, datasets or previous model installation needed for the bounded tests.
- The 10M context configuration, learned competence, large-model performance and external PLE store are not newly qualified here.
- Historical provenance is under docs/SOURCE_PROVENANCE*.json and docs/provenance. License/notice files, where present, were copied from the original repository; this private snapshot is not a determination of redistribution rights.
