# Amendment 1 (2026-12-27): identity mode, from the predeclared identity study

`IDENTITY_STUDY.json` (parent-1, composer-only training on 29,977 collected queries). Held-out both-segment accuracy,
familiar / fresh identity bytes: parent 0.960 / 0.513; learned 1.000 / 0.544; R17 full segment 1.000 / 0.523; exact
1.000 / 0.544; position 1.000 / 0.544; ordered 1.000 / 0.545; role-conditioned 1.000 / 0.777; pointer (content
embedding removed) 1.000 / 0.891; parameter-matched dense 1.000 / 0.543. By the protocol's rule the end-to-end
identity arms (`identity`, `si_id_suff`) use `pointer`. Note `pointer` is not a no-op at initialization: it replaces
the candidate keys, and the continuation relearns them.

Equality added to the learned keys did not move fresh identities: the unseen content embedding dominates the score.
