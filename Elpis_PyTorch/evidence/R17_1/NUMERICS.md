# CPU kernels and q17's reader-mixture check

Check `q17_relational_control` "vectorized mixture equals the row-by-row loop": `torch.allclose(value, looped,
atol=1e-6, rtol=0)`. It failed in the hosted fast job of runs 52115789450 and 52116436848 while the regression
job of 52116436848 passed it on the same commit. Run 52117433919 (on a temporary branch, not part of this change) recomputed
the two sides with the suite's inputs on eight `ubuntu-24.04` runners:

Runners: AMD EPYC 7763 (no AVX-512) x1, AMD EPYC 9V45 (AVX-512) x2, AMD EPYC 9V74 (AVX-512) x2, AMD EPYC 9V74 (no AVX-512) x1, Intel Xeon 6973P-C (AVX-512) x1, Intel Xeon 6975P-C (AVX-512) x1.

| setting | worst difference | runners over 1e-6 | distinct results across runners |
|---|---|---|---|
| (native) | 1.19e-06 | 6 of 8 | 3 |
| ATEN_CPU_CAPABILITY=default | 9.54e-07 | 0 of 8 | 2 |
| ATEN_CPU_CAPABILITY=avx2 | 1.19e-06 | 6 of 8 | 2 |
| MKL_CBWR=COMPATIBLE | 1.49e-06 | 8 of 8 | 1 |
| MKL_CBWR=AVX2 | 9.54e-07 | 0 of 8 | 2 |
| MKL_CBWR=AVX2,STRICT | 9.54e-07 | 0 of 8 | 2 |
| MKL_ENABLE_INSTRUCTIONS=AVX2 | 1.19e-06 | 6 of 8 | 3 |
| MKL_ENABLE_INSTRUCTIONS=SSE4_2 | 1.19e-06 | 6 of 8 | 3 |
| ONEDNN_MAX_CPU_ISA=AVX2 | 1.19e-06 | 6 of 8 | 3 |
| ATEN default + MKL COMPATIBLE | 7.15e-07 | 0 of 8 | 1 |
| ATEN avx2 + MKL AVX2 | 9.54e-07 | 0 of 8 | 2 |

With native kernels every AMD runner gives 1.19e-6 and every Intel runner 9.5e-7.

- `ATEN_CPU_CAPABILITY=default` + `MKL_CBWR=COMPATIBLE` is bit-identical everywhere, but applied to every suite
  (local run, Intel) it fails bit-for-bit batching checks in q12 and q14, and q10_swarm and q11_conservation do not
  finish, so it cannot be used.
- `MKL_CBWR=AVX2` passes this check everywhere, but applied to every suite it fails q8's "batched page encoding
  reproduces the per-row outputs" (local run, Intel).
- Chosen: `MKL_CBWR=AVX2` for the q17 suite alone (`suite_env` in `qualification/ci_manifest.json`). The
  check and its 1e-6 bound are unchanged.
