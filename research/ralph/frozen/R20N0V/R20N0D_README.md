# R20N0D — Paired frozen-donor occupancy experiment

**Status:** engineering preflight only. The fresh prospective evaluation bank has NOT been opened.

R20N0C (309/309 mechanical PASS) failed scientific promotion: joint objective gain +0.008713 against regression, 5/8 families, held_n6 reads ~3.889 and wrong-address ~0.771. R20N0C's prospective bank is consumed. Do not retune R20N0C using those observations.

R20N0D isolates a distinct question: did **random feasible training trajectories**, rather than the learned controller's actual decisions, leave a damaging state-occupancy mismatch? It reconstructs the exact previously trained R20N0C regression arm as a **frozen donor**, requiring the provided historical digest per seed. A new disjoint training-scene stream is shared between two student arms. For each scene/world, the donor produces a bounded ordered trajectory; the control traces a random feasible trajectory **to the same depth**. Both arms receive the same number of state groups at every family/depth, the same exact finite-horizon Q* teacher, the same trainable architecture and starting donor weights, the same optimizer and state-group minibatch selection, and 120 additional training updates. Candidate-row counts may differ and are explicitly reported, so this is not an equal-FLOP study.

The exact teacher is **training only**. The executed READ/EXIT controller receives only public source metadata and its own observed chronological signs. Evaluation includes the frozen donor, depth-matched random-data student, donor-occupancy-data student, and public pair heuristic on 3 fresh seeds × 8 families × 96 paired worlds. Promotion gates are frozen in `docs/FROZEN_PROTOCOL_R20N0D.json`.

This is **one offline aggregation round using a frozen behavior donor**, not iterative DAgger, on-policy Q^pi learning, native R20L, or a language-model quality demonstration. A negative result would not prove on-policy training universally unhelpful; it would reject this particular bounded intervention.

Only this package must be present in Downloads for handoff. Extract into unique `/dev/shm` worktree, verify the outer checksum, then run `run_n0d.sh run`. Preflight is `run_n0d.sh preflight` and uses disjoint seeds. Source and weight authority remain immutable. No checkpoint, optimizer state, training dataset, or runtime-cache export is performed.

Stop if historical hashes do not match. Never change the prospective bank or gates after observing results. Final runner output includes `=== SEND BACK ===`.
