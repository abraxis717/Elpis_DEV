# R17 amendment 5: runtime decision rules (2026-12-27, before any runtime timing run)

The plan fixed the runtime cells (`tools/r17_runtime.py matrix`) but no decision rule. These are fixed now. Parity and
the CUDA probe have run; no latency number has been looked at.

- Arms: parent (packed and reference), `factored_nocounter` (best full-schedule arm) and `reader_composer` (the arm
  with a mixer), seed 40001, on an otherwise idle host.
- Direct-path regression: packed parent and packed candidate in one process, alternating which goes first, on the
  same unengaged bytes (`d0`), one thread, sizes 1 and 256, five processes each. Statistic: median over paired ticks
  of candidate time over parent time, with a 95% bootstrap over processes and then pairs. Tolerance 5%: PASS if the
  upper bound is at most 1.05, FAIL if the lower bound exceeds 1.05, otherwise INCONCLUSIVE.
- Mixer on direct rows: the number of rows reaching native actions minus the number of engaged rows must be 0 in
  every `components` cell, and the reader must see no row on `d0`.
- Latency verdict per class (arm, mode, size, threads, workload): target p50 complete byte below 1,000 µs; p99,
  10 ms-class and 1 s steps reported per class. Quality and runtime verdicts stay separate.
