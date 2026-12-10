# R20N0N — Frozen Option IID Distribution-Alias Replication

## Why this phase exists

R20N0M passed 599/599 mechanical tests and all 3 trained N0I model hashes but failed its prospective scientific promotion: two-read option completion improved the `n16_informative` family by +0.218368 and approached the public pair baseline (gap −0.081285), while its nominal `n6_no_neutral_control` regressed by −0.065885, failing the nonregression tolerance. It also gained +0.044878 on the nominal `n6_informative` family.

**The two six-source family constructors are distributionally equivalent, not different experimental conditions.** In the frozen code:

- `src.n0j_cardinality_transfer.scene_for(seed,'n6_no_neutral_control')`
- `src.n0k_informative_address.scene_for(seed,'n6_informative')`

produce identical scenes given identical seeds: three independent A sources, three independent B sources, reliability sampled uniformly over [0.55,0.99], constant per-read cost 0.045, randomized source order, four-read ceiling. They have identical latent-world sampling contracts. R20N0M used different family-offset RNG streams, hence the conflicting empirical gains were observed on *different random samples of the same public distribution*. There is no legitimate public family label that can distinguish these cases for the deployed policy.

The immediate scientific risk is to overfit an intervention to inconsistent sampling streams. R20N0N therefore **does not train, change the model architecture, or invent a new gate**. It re-tests the identical frozen two-read options under replication and quantifies uncertainty.

## Exact experiment contract

- Historical R20N0I train seeds: 11, 23, 37; require all six trained weight digests match the frozen R20N0I historical authority before any prospective evaluation.
- Brand-new prospective evaluation seeds: 8159241, 8259253, 8359267.
- **Eight independently sampled six-source IID replicate streams** per historical trained model, 96 episodes per stream: 2,304 matched six-source worlds total.
- Additional new n12_informative and n16_informative streams and two weak/redundant negative controls: 96 episodes per family and train seed (1,152 additional worlds).
- All candidate policies see identical scene/world pairs within each trial; policy actions/returns differ only by their own decisions, not hidden-world resampling.
- Inference arms: `learned_guard`, `pair_start_completion`, `pair_start_completion_exit`, and separate public `pair`. The first three reuse exactly the frozen R20N0M implementations and qualified public N guard.
- No policy oracle, inference-time gradient, additional training, persistent checkpoint, host mutator, or extra source-state memory. Runtime scene/trajectory state remains volatile and bounded.

## Evaluator safeguards

`same_distribution_scene(seed)` compares BOTH inherited scene constructors and fails on any discrepancy. A deterministic 257-seed identity probe runs before historical reconstruction; unit tests independently test the equality, hidden-world sampling parity and fixed read/cost/cardinality contract. The runner has a fresh three-seed evaluation bank, pre-registered before seeing results. Family names only index independent RNG samples; the policies do not consume family names.

`EVAL_BEGIN` is printed only after the parent source pins, 631 unit tests, and six historical N0I model hashes all pass. The prospective bank is consumed at that point; a repeated failed study must use a new bank, not the same seeds.

## Readout, uncertainty and limitations

Report mean paired option-minus-baseline reward per IID replicate; per trained seed; the combined IID return and public-pair gap; pair completion and read economy; 12/16 informative family outcomes; and negative controls. Two **distinct** intervals are printed for the IID n6 option gain:

1. Descriptive three-trained-seed t(2) 95% interval (very imprecise with only three trained weights).
2. Fixed-model **conditional** normal-approximation interval using episode-level paired differences with sampling variation within each frozen trained model. It is NOT an interval over hypothetical retrained models, and it does not validate native Elpis/R20L utility.

The preregistered synthetic option utility promotion requires: source alias identity; all 3 weight hashes; zero neutral reads; weak and redundant abstention; all eight IID replicates covered; IID n6 average option gain >= +0.015, positive gain in all three historical seeds, conditional interval lower bound positive, worst replicate not below −0.025; n12 option gain nonnegative; n16 option gain >= +0.10 and gap versus pair >= −0.10. Failure of **any** threshold is SCIENTIFIC NONQUAL for this candidate. The methodological identity result remains valid independently.

No R20N0M, R20N0L or older prospective bank is reopened or reused. This study is a finite synthetic statistical replication, NOT a proof that public pair completion dominates learned continuation. No adaptive gating or promotion occurs within the evaluator.

## Execution hygiene

One self-contained ZIP in `/mnt/primesauce/Downloads/`, temporary extraction and all runtime state in `/dev/shm`, all 188 frozen R20N0M files checked byte-for-byte before and after, full inherited lineage checks, bounded CPU-only foreground tests/training reconstruction, explicit source manifest/tamper rejection and final `=== SEND BACK ===`. User's established Torch 2.9.1+cu128 venv is used for deterministic historical model reconstruction, but no packages are installed and no OS services change.
