# Current PyTorch research provenance

This ledger supplements, not replaces, the inherited Apache-2.0 license and
NOTICE. The historical research provenance is available at the pinned public
[Elpis Torch provenance](https://github.com/abraxis717/Elpis_DEV/blob/2d0c2a6103faa1e21f08463202cfa7ddb5aac08b/research/elpis_torch/PROVENANCE.md).
The following statements record source descriptions and historical attribution,
not an independent copyright determination or an exhaustive similarity audit.

| Current mechanism | Recorded reference and relationship |
|---|---|
| ERSA kernel | The source describes an Elpis-native gated-delta implementation, not a copy of the historical ERSA archive or FLA. Historical R2 provenance records design study of [qwenputer](https://github.com/divagr18/qwenputer/tree/0cab57038a8b218dabe481f994174c3437405e3d), [qwenGPU](https://github.com/vixhal-baraiya/qwenGPU/tree/e2695f6a0a818ebc68e2e14b6b990eddf04c51b3) and [qwentpu](https://github.com/Bobliuuu/qwentpu/tree/856720f3e5d27c0fc1c19f370a39487853e722ae), each described as MIT research references, not copied code. The archived FLA donor remains in the separate historical ERSA tree with its own license. |
| PLE / n-gram | The module cites [DeepSeek Engram](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e) (Apache-2.0, arXiv:2601.07372), and describes an implementation from the published mechanism. Historical R7 provenance states no Engram code, weights or data were copied. |
| HARP, APRA, HQR, Tower and other migrated operators | Internal GROUND4 R19R1 and modular R6A authorities; see docs/SOURCE_PROVENANCE.json, docs/SOURCE_PROVENANCE_R2.json and docs/provenance/ for recorded file identities and transformations. |
| R72 research | docs/R72_SOURCE_PROVENANCE.json records original and migrated source hashes. The 23 experimental modules are explicitly separate from the canonical hybrid assembly; the port has bounded differential qualification, not a new competence claim. |

The inherited repository LICENSES and NOTICE remain unchanged. PyTorch, NumPy
and optional PyArrow are external dependencies, not vendored in this tree.
The current release excludes CGC, Geodome, HCA88 and historical native runtime
from the active model dependency graph. No weights or external corpora ship.
Historical path strings and historical status documents are kept for source
identity; they are not portable execution instructions.
