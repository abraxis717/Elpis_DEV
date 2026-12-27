# Hosted GitHub Actions runs (R17.1), 2026-12-27

Run ids are under `https://github.com/abraxis717/Elpis_DEV/actions/runs/`. Local runs are in `local/` (Intel, 4 cores,
`torch 2.8.0+cu128`); hosted jobs use `ubuntu-24.04` and `torch 2.8.0+cpu`.

| Run | What | Result |
|---|---|---|
| 52108768741 | `CI` on `main` (7a47e32) before this programme | failed: Scientific authority, Python without network (a `git diff` hash test; Git abbreviation width) |
| 52115537044 | "before": push of 4efe244 (changes only `Elpis_PyTorch/`) under `main`'s `ci.yml` | all 16 jobs ran, 900 s wall, 81 job-minutes; the same two failures |
| 52115789304 | routed `CI` on a mixed change (5d7b4a3) | success, 18 of 18 jobs, including the two that fail on `main` |
| 52115789450 | first `Elpis PyTorch CI` run | fast failed on q17 (AMD runner); gate failed |
| 52116436935 | `CI` on a PyTorch-only pull request (abraxis717/Elpis_DEV#87) | success: all 11 job definitions skipped, only routing and gate ran |
| 52116436848 | `Elpis PyTorch CI` on the same pull request | regression 985/985 passed; fast failed on q17; gate failed |
| 52117433919 | q17 difference on eight runners under eleven CPU settings | `NUMERICS.md` |
| 52119313931 | regression profile with the q17 setting on six runners | 6 of 6: 985/985, 249 to 481 s (AMD EPYC 9V45, 7763; Intel Xeon 8573C, 6973P-C) |

Runs 52116431584 and 52116431503 (push-event duplicates of the pull-request probe) were cancelled by hand. The
probes used two temporary branches, `pytorch/ci-probe-cpu` and `pytorch/ci-routing-probe`; neither is meant to be merged
or kept.
