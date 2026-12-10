# R20N0E — Frozen-donor policy-consistent target ablation

R20N0D completed 334/334 tests but scientifically **NONQUAL**: frozen-donor state occupancy performed worse than depth-random by −0.013995 averaged over eight families, with zero family wins and held-out n=6 reward 0.199757. Its prospective bank is consumed. This experiment is a distinct, preregistered comparison of **training targets**, not another occupancy modification.

The source authority is all 103 R20N0D members, retained byte-for-byte and checked by `verify_n0e_parent.py`. All previous R20N0A/B/C/D and native R20L prospective banks remain consumed and untouched. No old ZIP dependency exists.

## Intervention

Reconstruct seed-specific historical R20N0C regression donor weights and check their historical digests. Freeze that donor. Collect bounded random-feasible ordered public states from **new** training scenes; both learner arms see identical features, episode worlds, depths, candidate actions, state-group minibatches, architecture (2,705 parameters), initial trained donor weights, optimizer, and 120 updates.

- **Optimal-target arm:** regress exact `Q*(READ(i)) − V(EXIT)` on each state.
- **Donor-policy-target arm:** regress exact `Q^π_donor(READ(i)) − V(EXIT)` after forcing one read and then following the *same frozen donor* through the end of the four-read budget.

Every training example references a source index whose role, reliability, and cost are public. Private unread source signs and latent A/B truth are never exposed to the teacher's policy interface, model features, or learner inference. The source/world simulator and exact finite-horizon oracle are **offline only**. At runtime, both trained students use only the 22 public features and a read-only learned scorer, plus the shared analytical EXIT logic. No persistent weights, checkpoints or caches.

**Critical limitation:** Qπ is consistent with the frozen donor's continuation, NOT the evolving student. Its relative benefit may disappear or reverse after the student policy changes. This test cannot qualify student-on-policy TD/DAgger, native R20L, or Elpis model quality.

## Engineering and qualification

- Default `run_n0e.sh preflight`: 365 inherited/new tests, independent source lineage, disjoint small pilot, no prospective evaluation.
- `run_n0e.sh run`: reconstruct 3 historical donors (seeds 11/23/37), train two matched students, evaluate 8 families × 96 new paired worlds × 3 seeds; per-family metrics and locked promotion gates.
- Run the package only after verifying its SHA-256. Extract into a unique `/dev/shm` path. The runner is foreground, bounded, and prints a complete `=== SEND BACK ===` summary on exit or failure.
- The new study is scientifically NONQUAL if any frozen gate fails. Negative results are retained without retuning on the consumed bank.
- Previous study source archives are unnecessary. `/mnt/primesauce/Downloads/` is a mailbox, not authority. No host configuration changes, pip installation, service mutation, swap, or asynchronous processes.

## Diagnostic interpretation

If Qπ improves read economy and held-out policy return, the frozen-donor continuation mismatch was at least a useful training signal on this synthetic model. If Qπ degrades, frozen-donor estimates are likely too conservative or otherwise inconsistent with student improvement; the result does **not** prove optimal-Q is generally the best choice. Either outcome informs the next controlled intervention, not native promotion.
