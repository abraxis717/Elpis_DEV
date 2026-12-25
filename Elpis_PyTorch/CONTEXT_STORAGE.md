# Persistent segmented context storage

The resident context of a swarm drone (`RuntimeConfig(context='segmented')`, the
default) as implemented in `src/elpis_unified/swarm/segmented.py` and
`segmented_evidence.py`. The contiguous storage
(`context='contiguous'`: the corrected predecessor carrier and evidence) is kept
and is the reference: every read, retrieval, score, ranking and output of the
segmented storage is bit for bit equal to it
(`qualification/suites/q11_context.py`, `tools/segmented_differential.py`).

## Objects

| Object | Holds | Keyed by | Mutable |
|---|---|---|---|
| `Block` (admitted) | 512 pages (bytes) and their page keys | weights and bytes | never |
| `Block` (appended) | appended pages, keys, cues (page order) | weights, encoding batches | only by its single owner, past every existing view |
| `Directory` | sorted `(cue, page)` of 8 admitted blocks | weights and block keys | never |
| admission entry | weak references to an admission's blocks, duplicate-cue order | weights and all bytes | never |
| `Segment` (admitted) | address-bank rows of one 512-page chunk (a view into its admission's group tensor) | weights, first page, two preceding bytes, bytes | never |
| `PostingGroup` | sorted `trigram << shift | page` of 4096 admitted pages | weights, first page, preceding bytes, bytes | never |
| `Segment` (appended) | bank rows and postings of appended batches | weights, first page, preceding bytes, batches | only by its single owner |
| `SegmentedCarrier` | the chain of blocks, origin, length, pending count, overlays | — | per drone |
| `SegmentedEvidence` | segments, groups, origin, provider | — | per drone |

A drone owns its carrier and evidence objects, the blocks and segments it
appended alone, and nothing that grows with the shared prefix. Sharing is by
content through weak-valued stores (`SegmentPool`), so an object lives exactly as
long as some context holds it; `owners` counts holders only to decide whether an
appended object may grow in place.

## Exactness rules

The reference computes derived rows in particular batches, and on CPU a row can
differ in its last bits with the batch and thread count it is computed in. So:

1. **Page keys** of a new admission are encoded in the reference's own batch
   (chunks of 4096 pages). A block already held by another context is reused only
   when its rows are bit for bit the admission's own.
2. **Appended batches** keep their composition: an appended block or segment is
   found by content only if it was built from the same batches.
3. **Address-bank rows** are encoded in the reference's chunks (512 pages; an
   append in one batch).
4. **`bank @ q`** over pieces is computed so every row takes the path of complete
   groups of four rows, then the rows the contiguous threaded product computes on
   its remainder path (the last `size % 4` rows of each thread's balanced range,
   when more than 64 rows per thread) are recomputed that way from a gathered
   window. The rule is checked against the real product for each thread count and
   device before use; where it fails, a temporary contiguous copy is used and
   counted (`materializations`, 0 on this host).
5. **Candidate order** of a cue is the reference's: the admission's sort (stored
   only for cues occurring more than once), then appended pages in page order;
   after an eviction the reference's re-sort, stored only where it differs.
6. **Lexical ranking** runs the contiguous index's arithmetic over the posting
   arrays; after an eviction the first retained page's own trigrams replace its
   postings (the contiguous index is rebuilt there and loses the trigrams that
   reach back across the boundary).

## Operations

| Operation | Cost | Sharing |
|---|---|---|
| admission | one encode of the new bytes (the reference's), hashing | identical admissions reuse everything; others share equal blocks and chunks |
| append (`observe`) | encode the appended pages; grow the owned tip (1/8 spare) or start a block | equal batches appended to equal tips are found and shared |
| merge | appended blocks and segments stay geometric (merge the last two while the newer is at least half the older) | copies only appended history, in proportion to what was appended since |
| seal | O(1): appended pages already follow the admitted ones in candidate order | — |
| eviction | advance the origin; release fully evicted objects; recompute duplicate-cue order where it changes | nothing copied |
| fork (`runtime.fork`) | copy the chain, the order overlays and the recurrent state | every block and segment becomes shared, so each side appends to its own |
| retire | drop references (no cycles: reference counting reclaims at once) | shared objects live while any holder does |
| snapshot / restore | the contiguous snapshot format | restored contexts are admitted blocks with the recorded keys |

## Geometry

The bank rows are computed in the reference's 512-page chunks and page keys in
its 4096-page batches, so a block is 512 pages. Admitted blocks are grouped by 8
for cue directories, bank tensors and postings. Measured at 32768 pages
(`evidence/R11/segment_geometry.json`, all geometries exact): smaller groups
share more when admissions differ but score slower; groups of 32 score slightly
faster but leave about three times as much unshared when one page differs.

## Compact postings (R12)

`RuntimeConfig(postings='compact')` stores each posting array as
`trigram24 << 8 | page offset` in a uint32 (4 bytes) when its pages span fewer
than 256, else as uint32 trigrams with uint16 or uint32 offsets (6 or 8 bytes),
against 8 bytes in the reference. The pairs and their order are identical, so
candidates, visit counts, evidence paths and logits are equal to the wide layout
(`q12_compact`). The address bank (32 bytes per resident byte, four 64-wide
float32 anchors per page) has no exact smaller form without re-encoding it,
which would recur on every hop and change last bits; a 2x total reduction is
therefore not reachable in the exact runtime (`evidence/R12/compact_evidence.json`).

## Bounded exact read (R13)

The conserved carrier read admits at most 64 pages under one cue and fails
closed above it: an intentional admission bound of the predecessor, not a
limit of the keys. `read_bounded` (contiguous and segmented carriers) performs
the same checks and ranks every same-cue candidate exactly, first maximum in
candidate order, up to a configured limit, and fails closed above that. Nothing
is truncated and nothing is re-admitted (`q13_extension`). One read takes about 0.23 ms at 16 same-cue
candidates and 0.34 ms at 1,024 at one thread (`evidence/R13/compact_evidence.json`). The contiguous
carrier it reads holds 4.5 derived bytes per raw byte; the persistent context with address banks and lexical
postings keeps R12's 41.25 (compact) per appended byte.

## Explicit memory state (R14)

Explicit associations live inside the drone's ERSA associative state (16,384 bytes per drone, already part of the
recurrent state); R14 adds no context object, bank or index. Per drone: memory revision and sequence counters and
the pending read estimate (512 bytes; the override policy adds a four-value protect gate). `memory_snapshot` /
`memory_restore` carry the recurrent and memory state under the same weights; `reset_active()` erases explicit
content with the recurrent state.

## Bounds

A drone's private tensor bytes are its recurrent state and its appended pages
with their derived rows (keys, cues, bank rows, postings; with up to 1/8 spare).
Its Python metadata (about 3.5 KB at 128 pages, 9.7 KB at 325,632 pages) holds
lists of block and segment references that grow by a few entries per 512 shared
pages: small, but linear in the context. Measured:
`evidence/R11/segmented_context.json`, `evidence/R11/divergent_swarm_scaling.json`.
Admissions that differ anywhere in a 4096-page group do not share that group's
postings and directory (bounded by the group, not the context length).
