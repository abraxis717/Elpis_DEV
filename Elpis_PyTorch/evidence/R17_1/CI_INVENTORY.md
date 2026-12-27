# CI ownership inventory (R17.1A)

Taken from `main` at 7a47e32 and the workflow files. "Required" reflects GitHub's settings as observed on 2026-12-27:
`main` had no branch protection and no ruleset, so no check was required by GitHub. `docs/CI_POLICY.md` listed 14 jobs
as required by policy (the `CI` jobs other than Donor parity and the research job).

## Before this programme

One workflow, `.github/workflows/ci.yml` (`CI`), triggered on every `push` and `pull_request` with no path or branch
filter. Root pytest collects only `tests/`, so nothing in `Elpis_PyTorch/qualification/` ran in CI. There were no
reusable workflows.

| Job | Component tested | Files consumed | Runtime dependencies | Relevant to Elpis_PyTorch | Required by policy |
|---|---|---|---|---|---|
| Boundary | architecture, authority and repository rules | whole repository (`tests/boundary`) | package with `[inference]`, pytest | only the tree-wide hygiene and authority rules | yes |
| Donor parity | `elpis` against the pinned beta donor | `src/`, donor checkout | package `[test]` | no | no |
| Python 3.11, Python 3.12 | fast lane | `src/`, `native/`, `tests/` | native build, package `[test]` | no | yes |
| Python stress and historical | stress and historical lanes | `tests/`, `research/` | native build, package `[test]` | no | yes |
| Python without network | all lanes, network removed | `tests/`, `src/`, `native/` | native build, package `[test]` | no | yes |
| Installed system acceptance | installed product | `src/`, `native/`, `tests/` | native build, installed package | no | yes |
| Scientific authority | evidence replay and verification | `research/`, `tests/`, `native/` | native build, `numpy==1.26.4` | no | yes |
| Continuity and RuntimeCore (Rust) | Rust runtime and research crates | `native/`, `research/hecs_*` | Rust toolchain | no | yes |
| Native (gcc, clang) x (Debug, Release) | native kernels | `native/`, `research/` crates | cmake, compilers | no | yes |
| Native ASan+UBSan, TSan | native kernels under sanitizers | `native/` | cmake, gcc | no | yes |
| Elpis Torch research (PyTorch CPU) | `research/elpis_torch`, a separate prototype | `research/elpis_torch`, `tests/research/elpis_torch` | its own requirements, CPU torch | no | no |

## What Elpis_PyTorch actually depends on outside its tree

- `tests/boundary/test_repository_hygiene.py` and `test_system_authority.py` scan the whole repository, this tree
  included (no weights or forbidden suffixes, 2 MiB file limit, directory naming, no publication markers). Elpis
  PyTorch CI runs exactly these two files, with `pytest` alone.
- `qualification/suites/q0_conservation.py` (its `repository` group) compares the whole repository with the R0
  baseline commit 742710fe.
- `q11_conservation.py` adds a git worktree of the R10 commit, so it needs full history.
- Nothing imports the surrounding repository's packages, and nothing needs its native build (`q1` builds its own small
  oracle from `Elpis_PyTorch/reference/`).

## After this programme

| Workflow | Trigger | Jobs | Runs when |
|---|---|---|---|
| `CI` (`ci.yml`) | push, pull_request, merge_group, workflow_dispatch | CI routing, the 11 jobs above (16 with matrices), CI gate | jobs run when anything outside `Elpis_PyTorch/` changes |
| `Elpis PyTorch CI` (`elpis-pytorch.yml`) | push, pull_request, merge_group, workflow_dispatch | PyTorch routing, repository contracts, fast / regression (manual: extended, experimental, full), Elpis PyTorch CI gate | jobs run when `Elpis_PyTorch/` or CI infrastructure changes |
