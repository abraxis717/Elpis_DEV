# data/

These files are the outputs of one clean run of `tools/build_all.sh` on the R21c export. Each is a byte copy of a file in the build's work directory, listed under "Copied from".

`BUILD_RECEIPT.json` records two sets of SHA-256 values: those of every JSON file the run wrote to `<workdir>/data` (`data_outputs_sha256`), and those of every package input under `lean/`, `tools/`, `fixtures/` and `schemas/` (`package_inputs_sha256`). A copied JSON file can therefore be checked against the receipt.

No file here contains verse text. Witnesses are given as `(node_id, reference, source_text_sha256)` triples into the pinned `source/verses.jsonl`.

| File | Written by (build step) | Copied from | Contents |
|---|---|---|---|
| `BUILD_RECEIPT.json` | `receipt.py` (end) | `data/BUILD_RECEIPT.json` | status and exit code. Per-section results: integrity, lineage, kernel, determinism, corpus bridges, mutation controls, axiom audit, axiom policy, fixture checks. Input and output hashes |
| `PIN_CHECK.json` | `verify_pins.py` (0) | `data/PIN_CHECK.json` | the 436 export members re-hashed, the 7 pins, the Lean binary against `LEANHASH` |
| `LINEAGE_STATUS.txt` | `build_lineage.sh` (1) | `lineage/log/STATUS` | per historical module: return code and seconds; then the 10 negative controls (`NEG …`, each must be non-zero) |
| `KERNEL_STATUS.txt` | `build_all.sh` (2) | `logs/KERNEL_STATUS` | per kernel module: return code and seconds |
| `BRIDGE_INDEX.json` | `gen_bridges.py` (4) | `gen/CBAKernel/Bridges/Part_INDEX.json` | claims selected, claims bridged, the 74 claims without a historical declaration, and the parts and modules |
| `BRIDGE_STATUS.txt` | `compile_bridges.sh` (4) | `logs/bridges/STATUS` | per bridge part: return code, seconds, number of validated theorems checked |
| `MUTATIONS.txt` | `build_all.sh` (5) | `logs/MUTATIONS` | per mutation control: return code (must be non-zero) and the first Lean error |
| `KERNEL_AXIOM_AUDIT.txt` | `lean/Audit/AxiomAudit.lean` (6) | `logs/AXIOM_AUDIT.log` | one `AXIOMS <declaration> [axioms]` line per kernel declaration |
| `REGISTRY_STATS.json` | `registry_stats.py` (7) | `data/REGISTRY_STATS.json` | registry counts: claims, predicates, constants, operator mix, depth, kinds, arities, sorts |
| `CORPUS_METRICS.json` | `corpus_metrics.py` (7) | `data/CORPUS_METRICS.json` | relational class, entity linkage, constant book span, surface-name groups, guard witness, rule chaining (definitions in `REPORT.md` §2.3) |
| `SAMPLE_AUDIT_SUMMARY.json` | `sample_audit.py` (7) | `data/SAMPLE_AUDIT_SUMMARY.json` | the bounded sample (373 claims): aggregate measures plus one compact row per claim. The full `SAMPLE_AUDIT.json`, which adds verse texts, is not shipped |
| `CONSOLIDATION_CANDIDATES.json` | `consolidation.py` (7) | `data/CONSOLIDATION_CANDIDATES.json` | groups of predicates in different namespaces that share a local name and signature. These are review candidates, not aliases |
| `EVENT_KEY_REUSE.json` | `event_reuse.py` (7) | `data/EVENT_KEY_REUSE.json` | event-sorted constants used under different witness sets |
| `FIXTURE_CHECK.json` | `check_fixtures.py` (8) | `data/FIXTURE_CHECK.json` | the 12 sidecar records checked against the registry, the pinned source and the compiled Lean names |
| `FIXTURE_MUTATIONS.json` | `fixture_mutations.py` (8) | `data/FIXTURE_MUTATIONS.json` | 7 corrupted copies of the fixture file. Each must be rejected, and the first error is recorded |

All measures are mechanical properties of the registry AST. None is a quality score or a target.
