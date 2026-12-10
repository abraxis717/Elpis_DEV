# Elpis / RALPH C1 — R20N0A matched multistep action-gain learning

**Status:** independent source-free synthetic *learning branch*. R20M0H's reference studies passed on Ouroboros, but authentic trained R20L source still cannot be recovered. This phase moves into actual small-model training without inventing native authority or repeatedly running reference-only mechanics.

## Causal intervention

Two 2,705-parameter MLP shared READ scorers receive the **same training scenes, public state features, initial weights, sample indices, optimizer, and training budget**. Only the learning target differs:

- MYOPIC: expected value after one read and immediate EXIT, less read cost.
- FULL HORIZON: offline exact optimal Q*(READ), integrating up to the four-read ceiling, less current EXIT value.

Both use the **same** synthetic analytical terminal utility at runtime, derived from public observed source signs, not private truth. The true A/B labels and unread signs never reach either learned controller. The exact Q* oracle is OFFLINE-only: it supplies training labels and separately evaluates decisions, not model inference. This is NOT equivalent to the frozen R20C recurrent belief model, R20J scorer, or R20L semantics.

Both arms use `joint_mask` selection, preserving structural feasible-action guarantees. Evaluations measure **realized terminal reward minus read costs**, paired on identical synthetic hidden worlds. Compare against no-read abstention, an independently defined two-read public pair policy, and a separately flagged offline exact oracle.

The purpose is **not to presume** that full-horizon teacher MSE implies better executed policy utility. Our disjoint pilot already shows the full-horizon model can overread, particularly at later depths and under unseen six-source cardinality. The preregistered prospective experiment can therefore fail scientifically even when mechanics pass.

## Authority and filesystem

This ZIP contains all R20M0H reference implementation source needed for the synthetic branch. The 66 original R20M0H authority members have exact byte parity; the old `SOURCE_SHA256.txt` is retained separately under `docs/`, while the new manifest covers all current files. No R20L archive is expected or read from Downloads. All computation and generated Torch weights stay in volatile RAM, with `PYTHONDONTWRITEBYTECODE=1` and temporary cache paths under `/dev/shm`. The runner does not install packages, change host state, export checkpoints, or use swap. No native Elpis inference claim is made.

## Execution

Only the new ZIP belongs in `/mnt/primesauce/Downloads/`. Extract it into a unique `/dev/shm` directory, set `ELPIS_PHASE_PYTHON` to the established Torch 2.9.1+cu128 environment, and invoke `bash run_n0a.sh run` once. `preflight` mode runs the already-seen pilot only and does not open the frozen prospective bank.

The protocol is at `docs/FROZEN_PROTOCOL_R20N0A.json`. The `run` mode evaluates three matched seeds and a new 96-scene-per-family-per-seed bank. Once run, the entire prospective bank is consumed for this candidate, including on scientific failure. All family and seed results, negative deltas, source seals, parameter hashes, read costs and read-depth attribution must be reported. The runner prints an exact `=== SEND BACK ===` section and a nonzero failure status on error.

**Next step after this branch:** use any explanatory findings to design a policy-consistent R20M1 learner. Authentic R20L integration remains a separate HOLD until original frozen source bytes are available; no R20N0A result can automatically promote native controller utility.
