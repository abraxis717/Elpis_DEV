# R1 SEND BACK

- PHASE: R1 dependency and package closure
- STATUS: PASS (all R1 gates); 6 predecessor suites remain BLOCKED on excluded assets
- SOURCE_CONSERVATION: PASS; one recorded change: `pyproject.toml` (unified distribution)
- CHANGED_FILES: pyproject.toml; new src/elpis_unified/{__init__,assets}.py, tools/{build_native_oracle,dependency_graph}.py, qualification/suites/q1_dependency_closure.py
- QUALIFICATION_GATES: 31/31 q1 (`q1_dependency_closure.json`); predecessor 9 PASS / 6 BLOCKED / 0 FAIL
- PASS_COUNT: 44 recorded checks; FAIL_COUNT: 0
- DEPENDENCY GRAPH: `dependency_graph.json`: torch+numpy only; no package or import-time module cycle; elpis_ooda->elpis_tower; ooda_dev->{elpis_ooda,elpis_tower}
- FRESH INIT: deterministic and seed-dependent for OODA core, HARP Observe, hybrid Tower, LanguageTower, elpis_torch LM (not checkpoint parity)
- NATIVE ORACLE: TEMP policy translation unit rebuilt from pinned `temporal_policy_simd.c` (`native_oracle_build.json`, byte-reproducible); TEMP_DIFF_QUAL and TEMP_EXT_DIFF_QUAL (1599 checks) now PASS. The historical full binding_fixture.so (23391628...) is not reproducible from the public tree.

## Asset categories (`asset_inventory.json`)

| Category | Blocked by |
|---|---|
| package import, fresh init, structural execution, training | nothing |
| numerical parity | Chronos3 model/config/payload, Sophontic semantic_train.py |
| checkpoint reproduction | prefix8.pt, r4a_unified.pt, r4c_one_only.pt |
| full qualification | the above plus SciFact and historical binding_fixture.so |

## Predecessor suites still BLOCKED

DEPENDENCY_CLOSURE, W5C4D4_R2, BACKBONE, ARMS (prefix8.pt); W5C4D4_R1 (hardcodes /mnt/primesauce); CHRONOS (Chronos3 tree).

- LIMITATIONS: byte indices (lexical base, trigram index, resident carrier, admission tensors) are CPU long by contract; CUDA path of the resident carrier is unexercised (no GPU); `inference_plan` traces on CPU.
- BLOCKERS: none for continued development.
- PARAMETER_COUNT / TRAINABLE: N/A in this phase
- LATENCY_METRICS: NOT_MEASURED
- COMMIT_SHA: see DEV_STATE.json
- NEXT_PHASE: R2 unified tower ownership
