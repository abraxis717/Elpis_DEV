# Amendment 1 (2026-12-27 00:47 UTC, before any R17 arm trained)

Informed by the B.3 audit of the R16 checkpoints (`depth_audit`): the autonomous 16-read failure is a premature
`unresolved` around reads 8-13 at roughly even odds against `query`; chains that reach read 16 still finish, and
illegal raw choices are near zero. The decision router sees the read counter as a one-hot, which is a resource
limit, not evidence.

Added arms (wave 1, same screen schedule):

- `nocounter`: the router does not see the read counter; a learned match between the count of reads made and the
  window bytes keeps visible requested counts learnable; at the read cap the executor returns `unresolved` only
  if the router's unmasked choice is `query`.
- `factored_nocounter`: the factored sufficiency head with the same counter view.

`factored` stays as declared. Stopping guards: `counted_c6` and `walk_c4` must not fall.
