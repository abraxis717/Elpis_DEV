# Amendment 3 (2026-12-27 06:29 UTC, after the wave 2 screens and attn_block, before any full-schedule finalist ran)

Finalists under the predeclared rule (at most four, plus leave-one-out of the best combination): `combo_z_stop` (the
best combination), `factored_nocounter` and `nocounter` (viable for stopping), and `zproj` (leave-one-out with the
stopping factor removed; `nocounter` is the other leave-one-out). No reader arm is viable, so no reader combination is
added. Finalists run the full schedule on seeds 40001, 7, 123. The z-access claim's same-input controls `rproj` and
`zshuf` run the same schedule and seeds (`parent` already has).

Exploratory, outside selection, claims and promotion: `reader_composer` also runs the full schedule on the same seeds.
It failed viability on one protected cell (`join` 0.047 below the parent) while gaining 0.17 on the composer targets
over the strongest cheap control (`zproj`); one screen seed cannot settle that. No rule or threshold changes.

Added evaluations, for every finalist and seed: `composer_z_swapped` (the composer's added z input receives another
row's hypothesis at the same read count) for `composer_z` arms, and `tchain_d12` in the adapter-removal entries.
