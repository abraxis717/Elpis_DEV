# Elpis PyTorch — current research source

**RESEARCH_ONLY / NO_RUNTIME_AUTHORITY / NO GENERAL LANGUAGE CLAIM.**

The R6A modular hybrid `Tower` remains the baseline. The R72 relational `UnifiedTower` is a distinct, opt-in research assembly using the shared neural components. Its import-port preserves the original 623,100-parameter G128 registry and matched 196 tensor hashes (including 39 gradient tensors) in bounded CPU differential tests. R72I remains scientifically unqualified. No pretrained weights, corpus, GPU performance claim, or general competence claim is supplied. No RALPH, RSIS, CGC, HCA88, Geodome or historical runtime dependency is admitted to the baseline.

- [Shared component source](src/elpis_tower/components/)
- [Hybrid Tower](src/elpis_tower/architectures/hybrid/)
- [R72 experimental assembly](src/elpis_tower/architectures/experimental/r72/)
- [R72 import-port source identities](docs/R72_SOURCE_PROVENANCE.json)
- [Historical R6A README](README.md) and [R5 reconciliation notes](README_R5.md)

Reproduce from this directory in an existing Python >=3.10, PyTorch >=2.6 and NumPy environment:

```sh
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src python -B qualification/integration/smoke_r3.py
PYTHONPATH=src python -B qualification/integration/smoke_r4.py
PYTHONPATH=src python -B qualification/integration/smoke_r5.py
PYTHONPATH=src python -B qualification/integration/smoke_r72_port.py
```

The last command yields the derived probe; exact original-versus-derived reproduction also requires the pinned original R4 source capture and the local R6 differential harness. R1's historical HQR omission is superseded by R3. Historical assays are preserved as reference text, not portable launchers. PyArrow and a hash-pinned local corpus are optional requirements for historical corpus-based assays, not the smoke tests.

The inherited Apache-2.0 LICENSE and NOTICE are preserved. In the intended Elpis_DEV repository, upstream license texts and inference provenance also reside at [repository LICENSES](../../LICENSES/) and [repository NOTICE](../../NOTICE). The inherited inference attribution does not, by itself, establish complete provenance or redistribution rights for this research source. See the [research-specific provenance review](PROVENANCE.md) for the identified mechanism references and source-lineage limits. The bounded R6 workstation qualification reproduced the R5 differential results.
