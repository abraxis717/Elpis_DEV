# R20N0C — Matched learned address/gate objective R0

Scientific starting point: R20N0B prospective diagnostic PASS, not a learned-controller qualification. R20N0A prior learning NONQUAL. N0B oracle address-only mean gain +0.013147, gate-only +0.021582, combined +0.039104. Held-out n=6 combined +0.122153 with nonadditive +0.051650. Such oracle assistance is NOT deployable.

**Design:** Train four identically initialized 2,705-param GainNets, sharing public features and exact same state batches. Isolate raw full-horizon action-value regression, additional source-order supervision, additional read/exit-supervision, and both. The offline exact VOI reference produces labels; the policy itself uses only the learned network, public evidence metadata, and observed signs. The original N0A full-horizon controller is reconstructed as a separately labelled historical comparator, with explicit hash parity check. Do not equate its distinct flat-row minibatching with the four tightly matched group-batched arms.

The matching property is **objective isolation**, not equivalent compute for all losses. Rank and gate objectives require extra training-time gradient work and their inference cost is identical across arms. Inference time contains no oracle, policy optimizer, or persistent memory.

**Run:** place only this ZIP into `/mnt/primesauce/Downloads`, verify outer SHA-256, extract into `/dev/shm`, set `ELPIS_PHASE_PYTHON` to preexisting CUDA-compatible venv, and run `run_n0c.sh run` in the foreground. `run_n0c.sh preflight` uses seed 977 and disjoint evaluation seed 97137, never prospective seeds.

The runner verifies all 84 frozen R20N0B file digests as well as the inherited source hierarchy, runs 309 unit/regression tests, trains and reports progress, audits frozen weights, and prints `=== SEND BACK ===` on any success or failure. The pre-registered prospective bank is 3 seeds × 8 families × 96 scenes. It is consumed on run. Never retune after opening the bank.

There is no dependency on past Downloads files, no host service modifications and no permission to release, merge, install, persist runtime weights or alter source authority. Synthetic qualification is separate from native Elpis qualification.
