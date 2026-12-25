"""The frozen faculty operations that relationships drive, and their training relaxations.

Every operation is the predecessor's own:

* orientation   ``UnifiedTower`` ERSA encoding, chunked (equal to the per-byte recurrence);
* retrieval     the resident carrier's read: exact 8-byte cue match, candidates ranked by
                ``page_key . project_query(u)``, the byte-table code of the selected page's
                cursor byte. Training relaxes the ranking to a softmax over the same
                candidates; serving calls ``carrier.read`` itself;
* refinement    ``ooda_dev.apra.refine_state`` (anchored, capped displacement);
* readout       tied Decode.

Faculty parameters are never modified here. Gradients pass through these frozen
differentiable operations into the relational interfaces that built their inputs.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ooda_dev.apra import neutral_state, refine_state

from ..config import DIM

KEY_BYTES = 24
PAGE = 32


def page_keys(tower, pages: torch.Tensor) -> torch.Tensor:
    """Normalized HARP page keys ``[..., P, 32]`` (first 24 bytes, as the resident carrier encodes them)."""
    flat = pages.reshape(-1, PAGE)
    mask = (torch.arange(PAGE, device=flat.device)[None, :] < KEY_BYTES).expand_as(flat)
    keys = F.normalize(tower.harp.encode_page(flat.long(), mask), dim=-1)
    return keys.reshape(*pages.shape[:-1], keys.shape[-1])


def byte_codes(tower) -> torch.Tensor:
    """The carrier's byte table ``tanh(code_proj(embed(b)))``, ``[256, 128]``."""
    harp = tower.harp
    return harp.code_proj(harp.embed(torch.arange(256, device=harp.embed.weight.device))).tanh()


def cue_mask(pages: torch.Tensor, namespace: bytes) -> torch.Tensor:
    """Pages whose first 8 bytes equal the cue ``[..., P]`` (the carrier's candidate set)."""
    cue = torch.tensor(list(namespace), dtype=pages.dtype, device=pages.device)
    return (pages[..., :8] == cue).all(-1)


def scores(tower, u: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``keys . project_query(u)`` over candidates: ``u [B,T,128]``, ``keys [B,P,32]`` -> ``[B,T,P]``."""
    q = tower.harp.project_query(u)
    s = torch.einsum('btd,bpd->btp', q, keys)
    return s.masked_fill(~mask[:, None, :], float('-inf'))


def read(s: torch.Tensor, values: torch.Tensor, codes: torch.Tensor, *, hard: bool, temperature: float):
    """The read of the ranked candidates: ``(code [B,T,128], selected page [B,T], -1 without candidates)``."""
    has = torch.isfinite(s).any(-1)
    safe = s.masked_fill(~has[..., None], 0.0)
    index = safe.argmax(-1)
    table = codes[values]                                                      # [B, P, 128]
    if hard:
        code = torch.gather(table, 1, index[..., None].expand(-1, -1, table.shape[-1]))
    else:
        weights = torch.softmax(safe * temperature, dim=-1)
        code = torch.einsum('btp,bpd->btd', weights, table)
    code = code * has[..., None]
    return code, index.masked_fill(~has, -1)


def capped(d: torch.Tensor, reference: torch.Tensor, ratio: float) -> torch.Tensor:
    """``d`` limited to ``ratio`` times the RMS of ``reference`` per row (the form of APRA's cap); zero
    stays zero. The frozen readout and APRA normalize their inputs, so an unbounded payload would only
    drown the reference and then learn ever more slowly."""
    size = (d.pow(2).mean(-1, keepdim=True) + 1e-24).sqrt()           # finite gradient at zero
    limit = ratio * reference.pow(2).mean(-1, keepdim=True).sqrt()
    return d * (limit / size).clamp(max=1.0)


def neutral(tower, h: torch.Tensor) -> torch.Tensor:
    """The evidence-free APRA latent ``h + 0.5 apra(h, 0, 0)``: the direct decision's latent."""
    return neutral_state(tower.core, h)


def refine(tower, base: torch.Tensor, evidence: torch.Tensor):
    """One anchored APRA refinement of ``base`` by ``evidence``: ``(z, correction)``."""
    z = refine_state(tower.core, base, evidence)
    return z, z - neutral_state(tower.core, base)


def decode(tower, z: torch.Tensor) -> torch.Tensor:
    return tower.act(z)


def orient(tower, x: torch.Tensor, signal: torch.Tensor | None):
    """ERSA over ``x [B,T]`` from a fresh state, conditioned once by ``signal``:
    ``(h [B,T,128], addressed column of the conditioned state [B,128])``."""
    state = tower.new_state(len(x))
    if signal is not None:
        tower.condition(state, signal)
    geometry = tower.geometry.addressed(state.cells[0]).flatten(1)
    return tower.orient(x, state), geometry


def orient_step(tower, x: torch.Tensor, state, stimulus: torch.Tensor | None, gate: torch.Tensor | None = None):
    """One recurrent step ``x [B,1]``, its input optionally stimulated; ``h [B,128]``.
    The recurrence is the canonical block; with no stimulus this is ``encode_bytes``. ``gate [B,1,1]`` multiplies
    the capped stimulus (R14C bounded straight-through), so a gate's gradient never exceeds what the cap admits."""
    model = tower.core.backbone
    z = model.embed(x)
    if tower.lexical is not None and tower.lexical.enabled:
        z, state.history = tower.lexical(z, x, state.history)
    if stimulus is not None:
        added = capped(stimulus[:, None, :], z, tower.relational.config.stimulus_cap)
        z = z + (added if gate is None else gate * added)
    z, cells, tails = model.blocks[0](z, state.cells[0], state.tails[0])
    state.cells, state.tails = [cells], [tails]
    state.position += 1
    return z[:, -1]


assert DIM == 128
