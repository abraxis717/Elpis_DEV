# R20N0B — Action-address versus read/exit gate diagnostic

R20N0A finished correctly (249/249) but scientific NONQUAL: +0.121858 over myopic, -0.043210 to pair, 6/8 family wins, held_n6 wrong-address 0.746528 and overread 0.295139. Do not rerun the consumed bank.

R20N0B uses the **same frozen R20N0A training recipes** and reports exact parity (or mismatch) against all six historical digests, without conflating cross-Torch numerical drift with within-model intervention validity. Four paired *offline* rollouts with identical sampled scenes and hidden worlds compare (1) baseline, (2) exact-reference address only, (3) exact-reference READ/EXIT gate only, and (4) the exact optimal reference. Every intervention re-evaluates from its own observed public state. The oracle's exact Bayes planner is an **offline instrument only**, never a production policy, unseen source-sign access path, or proof of learnability.

The test is diagnostic: expected gains are NONADDITIVE because future visited states differ. No intervention causes native Elpis promotion. This phase is a disciplined basis for choosing which separate trainable head to develop next.

Train seeds 11,23,37; prospective eval seeds 173911,273923,373937; 96 scenes per family/seed; eight families, up to six sources, max four reads, 2705 learned parameters/arm; all model weights and runtime transient state stay in RAM only. Replay, caches and logs are created only under `/dev/shm`. No old ZIPs in Downloads required. The complete earlier R20N0A source is included and verified byte-for-byte by its original 75-entry SHA256 manifest, archived under docs.

Use `run_n0b.sh preflight` to run test+already-opened nonprospective pilot or `run_n0b.sh run` for **one-time** prospective diagnostic. Do not reuse its evaluation bank after execution, even if results are negative. All outputs end with `=== SEND BACK ===`. Native R20L remains HOLD until true parent source bytes become accessible.
