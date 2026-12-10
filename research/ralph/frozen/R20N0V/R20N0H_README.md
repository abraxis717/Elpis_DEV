# R20N0H — Exact zero-information public action admission

## State and motivation
R20N0G was scientifically qualified on a fresh bank: excluding public `N` sources increased held-out n6 reward by +0.094080, reduced 1.71875 neutral reads to zero and narrowed the pair gap to +0.003958. The result is specific to the independent A/B/N toy model, not native Elpis/RALPH.

R20N0H tests a strictly broader information condition: `N` is information-free at every reliability in the toy environment; and `A`/`B` observations with reliability **exactly** `0.5` have the same observation likelihood for either latent sign. Both have zero posterior information gain. Under strictly positive read cost, those reads are dominated in the exact optimal finite-horizon problem. This claim is made only for the declared A/B/N independent observation model, and only under its terminal reward/support contract.

The public-only guard excludes `role == 'N'` **or** `role in {'A','B'} and reliability == 0.5`. It deliberately does **not** exclude `reliability == 0.500001`. No hidden truth, posterior oracle, private unread sign, Q* teacher or cached table is used in the runtime guard.

## Matched treatment
The same historical R20N0F refreshed-Qpi scorer (2,705 parameters) is evaluated as:
1. `base`: raw learned READ/EXIT values;
2. `neutral_guard`: inherited R20N0G N-only admission;
3. `zero_guard`: N and exact-half A/B admission.

All arms share identical original pretrained weights, public scenes, hidden worlds, exit decisions, read budget, and scoring. No new training. Historical seed 11/23/37 fixed and refreshed Qpi SHA-256 are mandatory before prospective evaluation starts.

## Three fresh probe conditions
* `held_n6_zero_AB`: four informative A/B sources plus one A and one B at reliability exactly .5, cost .045.
* `held_n6_zero_AB_highcost`: same sources, zero-information sources cost .16.
* `held_n6_near_AB`: same roles with reliability .500001; **negative control** requiring exact parity between the base and zero guard.

Eight inherited evaluation families remain in the fresh evaluation. In particular, `held_n6` must produce identical decisions under the N guard and the general guard. All non-neutral families without exact-half sources must remain unchanged.

## Pre-registered utility decision
Three training reconstructions, fresh evaluation seeds `2056111,2156123,2256137`, 96 paired episodes per family per seed. The two exact-zero A/B probe families must show positive gains, a combined mean >= +0.02, positive paired gain each seed, >= .25 fewer reads, and no more than 0.03 gap below pair heuristic. Guarded zero reads must be zero. All eleven families must have nonnegative paired changes vs the inherited N guard, with near-half and old N parity, weak/redundant lower bounds.

Outcomes are `LEARNED_SYNTHETIC_ZERO_INFORMATION_DOMINANCE_GENERALIZATION_QUAL` or `_NONQUAL`. Recovered gains under the toy are not native learned RALPH qualification. If historical weight parity fails, execution must stop before evaluation. This bank is never reused.

## Operating hygiene
Execute only from a fresh `/dev/shm` extraction with `ELPIS_PHASE_PYTHON` pointing to the pinned Torch runtime, single CPU thread, bounded observations, RAM-only weights, no checkpoint, no write to /mnt/primesauce outside Downloads handoff, and no persistent inference updates. `/mnt/primesauce/Downloads/` is a mailbox only; the current ZIP is self-contained.
