# Elpis PyTorch development protocol

Programme `ELPIS_PYTORCH_TOWER_DEV`. Branch `pytorch/claude-dev`, forked from
`pytorch-dev` at `742710fe02a3a03040fc244ae40f0ae6f576e4a4`. `main` and
`pytorch-dev` are never modified.

## Rules

1. Work means implementation plus executable verification plus a commit. A plan
   or a document alone is not progress.
2. Each increment runs its own gates and the predecessor regression, and commits
   only the result actually observed.
3. Never weaken an existing test or threshold. A new test may not replace a
   predecessor test.
4. Predecessor implementations (`Tower/`, `OODA/`, `UCB/`, `src/elpis_torch/`,
   `reference/`) stay in place. A successor earns its place by parity against
   them, not by deleting them.
5. Keep every change inside `Elpis_PyTorch/`.
6. Never publish weights, datasets, private configuration or credentials.
7. No autonomous parameter mutation. Parameters change only through an explicit
   offline optimizer step on a model the caller owns.

## Status vocabulary

`PASS` every gate executed and passed. `PARTIAL` executed gates passed but some
are BLOCKED or not executed. `HOLD` a result exists and does not meet its gate.
`FAIL` a gate failed. `BLOCKED` a named dependency is missing. `NOT_EXECUTED` /
`NOT_MEASURED` mean exactly that. A BLOCKED gate is never counted as a pass.
Structural, numerical, optimization and hardware qualification are separate
claims; CPU results are not hardware qualification, and synthetic results are
not generalization evidence.

## Cycle per phase

inspect authority -> implement -> run gates -> fix -> run predecessor regression
-> record evidence -> commit -> update `DEV_STATE.json` -> push.

## Qualification

    environment/setup_env.sh && source .venv/bin/activate
    python tools/build_native_oracle.py                        # TEMP differential oracle
    python -B qualification/run_ci.py --profile fast           # while implementing
    python -B qualification/run_ci.py --profile regression     # before delivery
    python -B qualification/run_ci.py --profile experimental   # the capability under investigation
    python -B qualification/run_ci.py --profile extended       # when historical contracts are affected
    python qualification/run_all.py                            # full historical qualification -> evidence/

Profiles, classification, routing and required checks are in `CI.md`. A change confined to this tree runs Elpis
PyTorch CI alone; the surrounding repository's tests are for changes outside it. Suites are standalone scripts (no
pytest needed). Receipts live in `evidence/<phase>/`; `evidence/summary.json` is the roll-up.

## Evidence

Compact JSON receipts and short per-phase `SEND_BACK.md` files only. No logs
dumps, no weights. Record environment, commit, seeds, check counts, measured
numbers, blocked gates and negative results.
