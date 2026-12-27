# Amendment 2 (2026-12-27 04:35 UTC, after wave 1, before any combination arm ran)

Informed by wave 1 (seed 1, half schedule): the stopping mechanism is viable (`factored_nocounter`, `nocounter`), but the
declared combination rule crosses only the input set, replay and the reader, so it would leave the one viable mechanism
out of the best combination.

Changes:

- The combination adds the best viable stopping arm (largest mean gain on `tchain_d12` and `tchain_d16`, guards not
  falling) as a further factor, off or on.
- The best combination is the one with the highest mean over the union of the crossed mechanisms' primary-target
  entries, among combinations with no protected drop beyond 0.03 and a macro drop of at most 0.02 against the parent;
  ties go to fewer parameters. Leave-one-out then follows as declared.
- Finalists' parents for seeds 40001, 7 and 123 are the current-code `c_all2` re-runs: the R17 `parent` arm is the same
  training (identical to the re-run after its first stage on all 76 native tensors).

Screen schedule, seed, gates, floors and the limit of four finalists are unchanged.

Resolved from wave 1 by these rules (2026-12-27 04:37 UTC, before the arms ran): input set `zproj` (mean over its
target entries .717 against the parent's .705), stopping factor `nocounter` (largest depth-target gain). Combination
arms without a reader: `combo_z_replay`, `combo_z_stop`, `combo_z_replay_stop`. Reader variants are added only if a
reader arm is viable once wave 2 and the first attention arm have run.
