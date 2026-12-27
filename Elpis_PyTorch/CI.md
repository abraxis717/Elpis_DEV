# Elpis PyTorch CI

`Elpis_PyTorch/` is qualified on its own. A change confined to it runs only **Elpis PyTorch CI**
(`.github/workflows/elpis-pytorch.yml`); changes elsewhere run the repository **CI** (`ci.yml`); mixed changes run both.

## Working on this tree

| When | Command (from `Elpis_PyTorch/`) | Typical time |
|---|---|---|
| while implementing | `python -B qualification/run_ci.py --profile fast` | 30 s |
| before delivery | `python -B qualification/run_ci.py --profile regression` | 4 min |
| the capability under study | `python -B qualification/run_ci.py --profile experimental` | 16 min |
| when historical contracts change | `python -B qualification/run_ci.py --profile extended` | 3.5 min |
| full historical qualification | `python -B qualification/run_all.py` | 32 min, one suite at a time |

Times are with four parallel suites on a 4-core machine; on GitHub's runners the regression profile took 4 to 8
minutes, plus about a minute of setup. `--list` shows every group, `--validate` checks the
inventory. Use an environment installed from this checkout (`environment/setup_ci.sh VENV` or `setup_env.sh`): the
runner fails when a package resolves outside it. Evidence goes outside the repository (`--evidence DIR`, default a
temporary directory). PyTorch-only work does not need the surrounding repository's tests.

`full` and `experimental` currently end red: the two R6 expert contribution cells below fail in both.

## Profiles and classification

`qualification/ci_manifest.json` lists every check group of every suite with its category, the profiles that run it,
and the number of checks it must execute. A profile fails on a failed check, a missing or extra check, a suite that
crashes or times out, a gate newly blocked, an unclassified or missing suite, a package imported from outside the
checkout, or a checkout left dirty.

| Profile | Contents |
|---|---|
| fast | dependency closure, ownership, execution and commitment, gradients, R6 mechanisms, swarm, topology, events, memory contracts, native adapters, R17 options, reference counts (`ci_smoke.py`) |
| regression | every deterministic correctness contract, R0 to R17 |
| extended | regression plus the R0 repository-isolation check and the recorded R6 negative results |
| experimental | the R6 expert contribution assay, the R7 training campaign, the R8 measurements |

Categories: `ENGINEERING_CORRECTNESS`, `DETERMINISTIC_REGRESSION`, `EXPERIMENTAL_CAPABILITY`,
`PERFORMANCE_MEASUREMENT`, `HARDWARE_QUALIFICATION`, `EXTERNAL_ASSET_DEPENDENT`, `HISTORICAL_COMPATIBILITY`.

Mixed suites select groups through `ELPIS_CHECK_GROUPS`; unset runs every default group, so `run_all.py` is
unchanged. No assertion or threshold was changed:

- **R6 experts.** Ownership, routing, neutrality, bounds and gradients are engineering. The >= 5% contribution
  criterion is experimental. It still fails in 2 of 4 cells and stays recorded as failed.
- **R7 training.** Determinism, resume, gradient accumulation and evaluation purity (on 10-step towers, CI only) are
  engineering; the training campaign is experimental.
- **R8 performance.** Numerical equivalences are regression; timing and memory measurements are experimental.
- **R0 conservation.** The imported baseline manifest is checked in every profile. "Nothing outside `Elpis_PyTorch/`
  differs from the R0 baseline" runs only in extended and `run_all.py`: after R17 merged into `main`, any unrelated
  change there would fail it for PyTorch work. Changes outside this tree are routed to the repository CI instead.

Blocked gates (CUDA, unpublished assets) stay BLOCKED and are reported; a CPU runner never schedules CUDA work.

**Adding a suite or a check.** Put it in `ci_manifest.json` with its category, profiles and check count. Keep
experimental and measurement groups out of fast and regression.

`python -B qualification/ci_selftest.py` plants a broken import, a failed assertion, an unclassified suite, a missing
suite, a missing check and a dirtied checkout in a throwaway worktree, and requires the runner to fail on each.

## Numerics

PyTorch and MKL choose CPU kernels per host, so float32 results differ by a few units in the last place between hosted
runners. One R17 check is that close to its bound: the vectorized reader mixture against the row-by-row loop
(`q17_relational_control`, `atol=1e-6`). It differs by 9.5e-7 on Intel runners and 1.19e-6 on AMD runners. The bound
is unchanged; `suite_env` in the manifest makes that one suite ask MKL for its AVX2 path (`MKL_CBWR=AVX2`), which
keeps every measured runner type at 9.5e-7 or less. `run_all.py` does not apply it, so there that check fails on AMD
hosts. Every other suite runs the host's native kernels; applying the setting globally breaks bit-level batching checks.
Each report records the CPU model and any kernel setting.

## Routing

`.github/scripts/ci_route.py` classifies complete Git diffs (renames count on both sides):

- `Elpis_PyTorch/` and `elpis-pytorch.yml`: PyTorch CI.
- The rest of `.github/`, `.gitattributes`, `.gitmodules`: both.
- Everything else: repository CI.

Pull requests and merge groups compare the merge base with the head. Pushes to `main` compare before with after; other
pushes compare the branch's merge base with `main`, so a later PyTorch-only push cannot drop an earlier native change.
A missing base, an empty diff, an unknown event or a router error runs both, and the job summary says why. Manual
dispatch runs everything.

In each workflow the route job's output gates every job; the gate job (`if: always()`) fails on any applicable job
that failed, was cancelled or was skipped, and on any excluded job that ran.

Pushes to branches run the fast profile; pull requests, merge groups and `main` run fast and regression. The other
profiles are manual (`workflow_dispatch`, available once the workflow is on `main`).

PyTorch CI also runs the two repository tests that govern this tree (`tests/boundary/test_repository_hygiene.py`,
`test_system_authority.py`: no weights, file sizes, directory naming, no publication), with `pytest` alone.

## Workflow inventory

| Workflow | Job | Tests | Consumes | Relevant here |
|---|---|---|---|---|
| CI | Boundary | architecture and authority, native build | whole repository | only its two tree-wide rules |
| CI | Donor parity | `elpis` against the beta donor | `src/`, donor checkout | no |
| CI | Python 3.11 / 3.12, stress and historical, without network | `tests/` lanes | `src/`, `native/`, `research/` | no |
| CI | Installed system acceptance | installed product | `src/`, `native/` | no |
| CI | Scientific authority | evidence and replay | `research/`, `tests/` | no |
| CI | Continuity and RuntimeCore (Rust), Native (4), sanitizers (2) | native code | `native/`, `research/hecs_*` | no |
| CI | Elpis Torch research | `research/elpis_torch` (a separate prototype) | `research/elpis_torch` | no |
| Elpis PyTorch CI | contracts, fast, regression (manual: extended, experimental, full) | this tree | `Elpis_PyTorch/` | yes |

## Branch protection

`main` had no branch protection or ruleset when this was written. An administrator should require exactly the two gate
checks, `CI gate` and `Elpis PyTorch CI gate`. Both report on every run. Do not require individual jobs: a routed-out
matrix job reports under its unexpanded name, which would leave such a rule pending.
