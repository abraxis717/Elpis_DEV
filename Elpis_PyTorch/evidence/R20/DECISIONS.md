# R20 decisions (§22)

Screening: seed 40001, 2400 steps, development split; score = mean of screen-suite joint, operand selection and R20
assay joint (`SCREENING.json`). R19 scores 0.591 (it has no mechanism for the R20 assay families). Test results:
`CONFIRMATION.json`, `FINDINGS.md`.

| # | hypothesis / observed failure | change | expected effect | control | measured | decision |
|---|---|---|---|---|---|---|
| 0 | R19's "supplied operations/arguments: no change" contradicted its localization | diagnostic levels with a coverage ledger (R20A) | find where information is lost | R19's own interventions | R19 replaced no decision in any failed episode (NO_EFFECTIVE_COVERAGE); on failing screen episodes gold operations recover 290 of 1295, gold keys 757, both 1101; results 3; publications had no effective coverage; all 4,938 gold keys composable | target key construction and operation choice |
| 1 | keys chosen by byte content, not identity | exact full-segment and byte relations as candidate features (all arms) | identity-independent addressing | removal at inference | arm B (exact identity only) 0.788 vs R19 0.591; removal matters for legacy relation keys and register chains | keep |
| 2 | second segment independent of the chosen identity | construction conditioned on the first segment (arm C) | correct relation segment | arm B | 0.758, below B; combined with conditioned reads 0.782; the selected arm carries it through the default | kept, not shown to help on its own |
| 3 | later reads ignore earlier ones | successive reads conditioned (arm D) | second operand follows the first observation | arm B | 0.812 vs 0.788; register chain 0.86 vs 0.32 | keep |
| 4 | segments picked independently | joint pair scoring (arm E) | consistent keys | arm B | 0.799; best operand selection 0.93 inside arm F (0.801) | not selected (more mechanisms within 0.01) |
| 5 | computed answers belong to Decide/APRA (§14) | `combine` through APRA; Act's compute head removed (default arm) | APRA performs the transformation with smaller Act | same arm with R19's Act head (`act_compute`) | 0.782 vs 0.842; `recx` 0.14 vs 0.63; on seed 40001 the best Decide arm learns ordering, equality and accumulation, not modular arithmetic | select `act_compute` (predeclared rule); Decide transformation not promoted |
| 6 | no objective survives a commit | persistent objective (mechanical lifecycle, learned keep) | multi-byte answers, resumption | R19; removal at inference | see `FINDINGS.md` | keep |
| 7 | a miss ends the transaction or repeats forever | missed identities as features, at most three missed reads | retry under another relation | removal at inference | see `CAUSAL_INTERVENTIONS.json` | keep |
| 8 | stopping depends on trained depth | learned count interpretation; regime C training | counted stopping beyond depth 4 | regime B | see `FINDINGS.md` (regime B fails at 8 and 16, regime C passes) | keep interpretation; depth needs training |

Recipe amendments (`PROTOCOL.md`):

| amendment | observed | change | measured |
|---|---|---|---|
| 1 | fresh identities answered directly: marker decoys taught "unfamiliar byte after a marker = filler" | decoys off; `absent` family; `compare_prev` transformation plan | 400-step A/B: `tchain_fresh` 0.52 -> 0.88, `equal_fresh` 0.45 -> 0.80, `select_fresh` 0.50 -> 0.56 |
| 2 | `redirect` and `snapshot` lost, `fallback` unlearnable: reused marker 0xB6; `recx` wrote at byte 0 | marker 0xA7; `recx` writes at byte 1; q20 checks both | `redirect`/`snapshot` 0.99-1.00, `fallback` 1.00 on all seeds |
| 3 | predecessor families lost on single seeds (forgetting) | consolidation stage rehearsing predecessor families | dev split: protected failures 4/11/4 -> 0/0/1, mean joint 0.818/0.774/0.741 -> 0.849/0.836/0.753; adopted |
