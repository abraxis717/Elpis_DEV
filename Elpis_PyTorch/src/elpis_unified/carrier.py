"""Corrected resident carrier: the successor of the predecessor's bounded HARP carrier.

The predecessor (``ooda_dev.carrier.ResidentCarrier``, conserved and kept as the
reproduction fixture) breaks its own directory in ``seal()``: it concatenates the
sorted base cues with the unsorted pending cues, stores that concatenation as
``cues`` (no longer sorted, so ``searchsorted`` misses pages) and uses positions
in it as page ids (so entries from the sorted base point at the wrong pages).

``seal`` here merges the existing directory with the pending entries with one
stable sort of the cue values, keeping page ids attached to their cues. Stability
keeps the candidate order of a read the same before and after sealing: base
entries in their existing order, then pending pages in page order. Admission,
reads, appends and eviction are the predecessor's, unchanged.

``snapshot``/``restore`` carry the whole resident state, including the derived
page keys, so restoring is bit-exact (re-encoding appended chunks in one batch
would not be).
"""
from __future__ import annotations

import hashlib

import torch

from ooda_dev.carrier import CarrierError, ResidentCarrier


def harp_digest(harp) -> str:
    """SHA-256 over the HARP parameter values (the carrier's aliases to them excluded)."""
    h = hashlib.sha256()
    for name, p in harp.named_parameters():
        if not name.startswith('resident.'):
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class CorrectedCarrier(ResidentCarrier):
    @torch.no_grad()
    def seal(self, harp=None):
        """Explicit directory rebuild; reads after it select what they selected before it."""
        if self.pages is None:
            raise CarrierError('no resident context')
        if not self._pending_pages:
            return 0
        cues = torch.cat((self.cues, torch.tensor(self._pending_cues, dtype=torch.int64, device=self.cues.device)))
        ids = torch.cat((self.order, torch.tensor(self._pending_pages, dtype=torch.long, device=self.order.device)))
        self.cues, permutation = cues.sort(stable=True)
        self.order = ids[permutation]
        self._pending_cues, self._pending_pages = [], []
        self.seals += 1
        self.context_revision += 1
        return len(self.order)

    # ------------------------------------------------------------- persistence
    COUNTERS = ('publications', 'reads', 'context_revision', 'address_epoch', 'appends', 'seals', 'evictions')

    def snapshot(self, harp) -> dict:
        """The resident state as plain tensors, bytes and integers (a copy)."""
        if self.pages is None:
            raise CarrierError('no resident context')
        return {'version': 1, 'harp': harp_digest(harp), 'pages': self.pages.detach().cpu().clone(),
                'keys': self.keys.detach().cpu().clone(), 'cues': self.cues.cpu().clone(),
                'order': self.order.cpu().clone(), 'tail': bytes(self._tail),
                'pending_cues': list(self._pending_cues), 'pending_pages': list(self._pending_pages),
                **{name: getattr(self, name) for name in self.COUNTERS}}

    @torch.no_grad()
    def restore(self, harp, state: dict, *, authority=None) -> int:
        """Publish a snapshot taken under the same weights (verified by their digest)."""
        if self.pages is not None:
            raise CarrierError('explicit retirement required')
        if harp.training:
            raise CarrierError('eval only')
        if state.get('version') != 1:
            raise CarrierError('unknown snapshot version')
        if state['harp'] != harp_digest(harp):
            raise CarrierError('snapshot belongs to different weights')
        device, dtype = harp.embed.weight.device, harp.embed.weight.dtype
        stamp = self.stamp(harp)
        self.pages, self.keys = state['pages'].clone(), state['keys'].to(device=device, dtype=dtype).clone()
        self.cues, self.order = state['cues'].clone(), state['order'].clone()
        self.codes = harp.code_proj(harp.embed(torch.arange(256, device=device))).tanh()
        self._tail = bytearray(state['tail'])
        self._pending_cues, self._pending_pages = list(state['pending_cues']), list(state['pending_pages'])
        self._stamp = stamp
        self._authority_generation = authority.generation if authority is not None else 0
        self._pin_spot(harp)
        for name in self.COUNTERS:
            setattr(self, name, state[name])
        self.generation += 1
        return self.generation
