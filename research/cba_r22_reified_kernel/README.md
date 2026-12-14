# CBA R22: reified typed kernel (research design)

`RESEARCH_DESIGN_ONLY` · `FORMAL_SPECIFICATION` · `UNRATIFIED_CANDIDATE` · `APPEND_ONLY` · `NO_RUNTIME_AUTHORITY`

This package holds two things:
* an independent assessment of the CBA (Christocentric Binary Alignment) Lean formalization at snapshot R21c;
* a Lean 4.36.0 prototype of the proposed next step.

The prototype represents human-authored candidate interpretations of the text as typed formulas. It does not ratify, apply or enforce any interpretation. It defines no score and does not make Scripture executable. Nothing here touches Elpis model weights, policy or runtime.

**Read first:** [`REPORT.md`](REPORT.md). §1 gives the decision and §6 the R22 handover.

## Decision in brief

Implement three append-only work packages, in this order:

1. **WP1: reified syntax with a verified bridge.** This is an intrinsically typed syntax plus a Lean-side checker for the serialized AST. It comes with a general soundness theorem, and each claim is checked separately against its unmodified historical declaration. The prototype is complete.
2. **WP2: content and force as syntax.** Force and quoted content become syntax. Inference across acts happens only through explicit certificates.
3. **WP3: identity, scope and vocabulary as premises.** These enter as sidecar premises, never as key renames or global axioms.

## Results

These results come from the build receipt `data/BUILD_RECEIPT.json`.

| Check | Result |
|---|---|
| Export integrity | 436/436 archive members match their recorded hashes; 7/7 pins and the Lean binary hash match |
| Historical lineage | 35/35 qualified modules compile unmodified; all 10 historical negative controls fail, as required |
| Kernel | 11/11 modules, 0 warnings. 0 `sorry`, `admit` or `axiom` in the sources. All 666 declarations audited: axioms ⊆ {`propext`, `Quot.sound`} |
| Translation validation | 2,803/2,803 historical claim declarations validated. The 74 CG1 pilot claims have no declaration in the export, so they are `NOT_COMPILED` |
| Controls | 12/12 Lean mutation controls fail as required; 7/7 corrupted fixture files rejected |

## Reproduce

Requirements:
* Lean 4.36.0, whose binary hash must equal `LEANHASH` in the archive's `workspaces/base/framework.py`;
* `python3`, `bash` and `bc`;
* the extracted R21c export `CBA_DEV_R21_CLAUDE`, used read-only.

```bash
research/cba_r22_reified_kernel/tools/build_all.sh /path/to/CBA_DEV_R21_CLAUDE /path/to/new/workdir
```

* **Lean location.** Set `LEAN=/path/to/lean` if the toolchain is not under `~/.elan/toolchains/`.
* **Run time.** About 5 minutes, with 4 parallel Lean jobs.
* **Exit code.** 0 means every gate passed. Any other code names the gate that held; the codes are listed in the header of `tools/build_all.sh` and in `REPORT.md` §4.2.
* **Receipt.** Every run writes `<workdir>/data/BUILD_RECEIPT.json`, whether it passes or holds.

The archive is not part of this repository. The build only reads it and runs none of its scripts.

## Layout

| Path | Contents |
|---|---|
| `REPORT.md` | assessment, kernel definitions, prototype status, handover, risks |
| `lean/CBAKernel/` | the kernel modules and the generated fixture bridges (`Bridges/Sample0001.lean`). Modules: `Syntax`, `Raw`, `Erase`, `Bridge`, `Models`, `Content`, `Identity`, `Evidence`, `Structure`, `Fixtures` |
| `lean/Audit/AxiomAudit.lean` | axiom audit of every kernel declaration |
| `lean/Mutations/` | 12 mutation controls; each must fail to compile |
| `tools/` | integrity gate, lineage rebuild, bridge generator and compiler, axiom policy check, metrics, fixture checks, receipt |
| `schemas/r22_sidecar.schema.json` | sidecar record schema `cba.r22.sidecar.v0` |
| `fixtures/R22_SIDECAR_FIXTURES.json` | 12 sidecar records, each tied to verses of the pinned source, all `UNRATIFIED_CANDIDATE` |
| `data/` | the build receipt and outputs; see [`data/README.md`](data/README.md) |

## Boundaries

* **The R21c lineage is read-only.** Its identifiers, schema version (`CBA-1.0`) and hashes are unchanged. New Lean code is under `CBA.Kernel.*`, new record IDs under `R22.*`, and new vocabulary under `cba.r22.*`.
* **Sidecar records are hypotheses for theorems, not facts.** None is ratified (`provenance.ratified_by` is `null`), and no agent may ratify its own record.
* **Scope facts name text-internal addressees only**, never real persons.
