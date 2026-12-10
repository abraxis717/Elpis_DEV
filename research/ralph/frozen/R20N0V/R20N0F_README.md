# R20N0F — One Bounded Student-Policy Qπ Refresh

**Parent R20N0E:** 365/365 PASS, scientific NONQUAL. Frozen donor Qπ vs optimal Q* mean gain +0.006580; three-seed descriptive t interval [-0.011921,+0.025080]; 5/8 family wins; held_n6 return 0.3060 versus pair 0.3965 with 3.77 reads and 76.7% wrong-address rate. R20N0E prospective bank is consumed.

**Question:** Does one *fixed-state* target refresh toward the student policy's own continuation improve realized READ/EXIT utility over training entirely against frozen-donor Qπ? This tests a limited policy-evaluation refresh, not full policy iteration or on-policy data aggregation.

Both arms start from exact historical R20N0C regression weights, have 2,705 parameters, train on identical R20N0E state-group tensors, and share all 120 minibatch draws. Until update 60 their weights and AdamW state trajectories are identical. The control retains frozen donor Qπ labels for the final 60 updates. The intervention snapshots its weights after update 60, evaluates exact Qπ under that snapshot on the **identical chronologically ordered public states**, and uses those updated labels for its final 60 updates. Both arms use SmoothL1, AdamW 0.0025, 24 state groups/update, gradient clipping at 1, no runtime oracle and no additional model weights.

No private world truth or unread signs enter policy features or target-model evaluation. Target-generation offline cost is **not** matched; gradient budget, model size, initial weights, and state distribution **are** matched. A single midcourse refresh does not guarantee self-consistency once the student updates further; this limitation must remain visible.

The fixed control must reproduce the historical R20N0E frozen-Qπ trained digests for seeds 11, 23, and 37. The new teacher must verify source-feature tensor parity, exact Q* upper bound, nonfinite rejection, intermediate-weight immutability, and unchanged donor weights. This experiment does not use native trained R20L or qualify end-to-end Elpis utility.

`run_n0f.sh preflight` performs 380 inherited/new tests and a disjoint short pilot. `run_n0f.sh run` performs the frozen three-seed comparison on new evaluation seeds 1147911/1247923/1347937, eight families, 96 episodes/family/seed. All outcomes and failed gates must be reported; the prospective bank is consumed upon evaluation start. Existing R20L and R20N0A–E banks remain consumed and untouched.

The ZIP contains all frozen predecessor sources byte-identically; it does not require any earlier archive in Downloads. Ouroboros must verify the outer checksum and extract this single ZIP to a unique `/dev/shm` tree. The runner uses RAM-only weight storage, a bounded CPU thread count, no installs, no persistent caches, no system modification and `=== SEND BACK ===` on success or failure.

## Nonprospective treatment-adequacy check

A separate full-size, training-only smoke using 960 public state groups and 2,400 candidate rows (local CPU Torch environment, not the frozen Ouroboros target environment) verified that one refresh at update 60 creates a *nonzero* intervention: 820 changed Qπ labels, five read/exit profitability flips, 119 preferred-source changes, mean absolute label shift 0.005978, maximum 0.102099. No R20N0F prospective scenes were opened. The six-update default runner pilot intentionally tests mechanics only and may produce zero label changes; that is not the utility benchmark. Historical weight digests must match under Ouroboros's pinned PyTorch 2.9.1+cu128; mismatches are reported as failures, never waived due to local Torch-version differences.

**Admission rule:** mismatch against any historical fixed-Qπ trained digest or zero refreshed labels aborts before the new prospective evaluation begins. Neither condition may be relabeled scientific NONQUAL.
