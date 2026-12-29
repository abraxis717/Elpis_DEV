"""Byte corpora for training (R21 §25): local files, streaming, byte-native.

Formats: any text file (``.txt``, ``.md``, source code...) is one document; ``.jsonl``/``.jsonl.gz`` holds one document
per line in ``text_field``. Encoding: the file's bytes (UTF-8 is passed through unchanged); NUL, which the model
reserves for "absent", becomes 0x1A. A document is a session: orientation, context, memory and objective reset at its
boundaries. Validation documents are chosen by a hash of their identity (deterministic, disjoint from training).

A training chunk is ``x [B, T]`` with targets ``y[b, t] = x[b, t+1]`` in the same document; padding positions are
masked. ``window`` holds each position's four visible bytes, continued across chunks. The resident context of a chunk
is the preceding chunk of the same document, admitted as HARP records keyed by byte pairs."""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
from pathlib import Path

import torch

from ..native import tasks

NUL_SUBSTITUTE = 0x1A
TEXT_SUFFIXES = ('.txt', '.md', '.rst', '.py', '.c', '.h', '.cpp', '.rs', '.go', '.js', '.ts', '.json', '.yaml', '.yml',
                 '.toml', '.cfg', '.ini', '.sh', '.tex', '.html', '.xml', '.csv', '')


def clean(data: bytes) -> bytes:
    return data.replace(b'\x00', bytes([NUL_SUBSTITUTE]))


@dataclasses.dataclass(frozen=True)
class Document:
    path: str            # relative to the corpus root
    line: int            # jsonl line, or -1 for a whole file
    size: int
    validation: bool


class Corpus:
    def __init__(self, root: str | Path, *, validation_fraction: float = 0.05, text_field: str = 'text'):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f'corpus path {self.root} does not exist')
        files = [self.root] if self.root.is_file() else sorted(
            p for p in self.root.rglob('*') if p.is_file() and not any(part.startswith('.') for part in p.parts)
            and (p.suffix.lower() in TEXT_SUFFIXES or p.name.endswith(('.jsonl', '.jsonl.gz'))))
        self.base = self.root if self.root.is_dir() else self.root.parent
        self.text_field, self.fraction = text_field, validation_fraction
        self.documents: list = []
        self.files: list = []
        for path in files:
            rel = str(path.relative_to(self.base))
            digest, size = hashlib.sha256(), 0
            with open(path, 'rb') as handle:
                while block := handle.read(1 << 20):
                    digest.update(block)
                    size += len(block)
            self.files.append({'path': rel, 'bytes': size, 'sha256': digest.hexdigest()})
            if path.name.endswith(('.jsonl', '.jsonl.gz')):
                for i, text in enumerate(self._lines(path)):
                    if text:
                        self.documents.append(Document(rel, i, len(text), self._held(f'{rel}:{i}')))
            elif size:
                self.documents.append(Document(rel, -1, size, self._held(rel)))
        if not self.documents:
            raise ValueError(f'no documents under {self.root}')
        if validation_fraction > 0 and len(self.documents) > 1 and not any(d.validation for d in self.documents):
            self.documents[-1] = dataclasses.replace(self.documents[-1], validation=True)

    def _held(self, identity: str) -> bool:
        return int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % 10_000 < self.fraction * 10_000

    def _lines(self, path: Path):
        opener = gzip.open if path.name.endswith('.gz') else open
        with opener(path, 'rt', encoding='utf-8', errors='replace') as handle:
            for line in handle:
                line = line.strip()
                yield str(json.loads(line).get(self.text_field, '')).encode('utf-8') if line else b''

    def read(self, doc: Document) -> bytes:
        path = self.base / doc.path
        if doc.line < 0:
            return clean(path.read_bytes())
        for i, text in enumerate(self._lines(path)):
            if i == doc.line:
                return clean(text)
        raise ValueError(f'{path}:{doc.line} disappeared')

    def split(self, validation: bool) -> list:
        chosen = [d for d in self.documents if d.validation == validation]
        return chosen or list(self.documents)

    def manifest(self) -> dict:
        return {'root': str(self.root), 'files': self.files, 'documents': len(self.documents),
                'validation_documents': sum(d.validation for d in self.documents),
                'validation_fraction': self.fraction, 'bytes': sum(f['bytes'] for f in self.files),
                'encoding': 'raw bytes; NUL -> 0x1A'}


def context_pages(history: bytes, pages: int = tasks.PAGES) -> torch.Tensor:
    """Resident HARP records from preceding bytes: key (byte ``i-1`` x8, byte ``i`` x8) -> what followed it, most
    recent occurrence first; unused pages are in a foreign namespace and never match."""
    records: dict = {}
    for i in range(len(history) - 2, 0, -1):
        key = (history[i - 1], history[i])
        if key not in records:
            records[key] = list(history[i + 1:i + 8])
            if len(records) == pages:
                break
    cue, other = list(tasks.fx.NAMESPACE), list(tasks.fx.OTHER_NAMESPACE)
    out = [cue + list(tasks._key((a,), b)) + list(tasks._value(tasks.T_END, *follow[:7]))
           for (a, b), follow in records.items()]
    blank = other + [0] * 24
    out += [blank] * (pages - len(out))
    return torch.tensor(out[:pages], dtype=torch.uint8)


@dataclasses.dataclass
class Chunk:
    x: torch.Tensor            # [B, T] input bytes (0: padding)
    y: torch.Tensor            # [B, T] next byte
    mask: torch.Tensor         # [B, T] positions with a target
    window: torch.Tensor       # [B, T, 4] visible bytes (oldest first; 0 before the document starts)
    pages: torch.Tensor        # [B, PAGES, 32] resident context records
    reset: torch.Tensor        # [B] the stream starts a new document in this chunk


class Stream:
    """``batch`` parallel document streams of ``length``-byte chunks. Documents are drawn in a seeded order, endlessly.
    ``state`` / ``load_state`` resume exactly."""

    def __init__(self, corpus: Corpus, batch: int, length: int, seed: int, *, validation: bool = False,
                 context_bytes: int = 256):
        self.corpus, self.batch, self.length, self.context_bytes = corpus, batch, length, context_bytes
        self.documents = corpus.split(validation)
        self.seed, self.epoch, self.cursor = seed, 0, 0
        self.order = self._order(0)
        self.slots = [None] * batch                        # [document index, offset]
        self._cache: dict = {}

    def _order(self, epoch: int) -> list:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
        return torch.randperm(len(self.documents), generator=g, device='cpu').tolist()

    def _next_document(self) -> int:
        if self.cursor == len(self.order):
            self.epoch, self.cursor = self.epoch + 1, 0
            self.order = self._order(self.epoch)
        out = self.order[self.cursor]
        self.cursor += 1
        return out

    def _bytes(self, index: int) -> bytes:
        if index not in self._cache:
            if len(self._cache) >= 2 * self.batch:
                self._cache.pop(next(iter(self._cache)))
            self._cache[index] = self.corpus.read(self.documents[index])
        return self._cache[index]

    def next(self) -> Chunk:
        B, T = self.batch, self.length
        x, y = torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T, dtype=torch.long)
        mask = torch.zeros(B, T, dtype=torch.bool)
        window = torch.zeros(B, T, 4, dtype=torch.long)
        pages, reset = [], torch.zeros(B, dtype=torch.bool)
        for b in range(B):
            if self.slots[b] is None:
                for _ in range(len(self.documents)):
                    self.slots[b] = [self._next_document(), 0]
                    if len(self._bytes(self.slots[b][0])) > 1:
                        break
                reset[b] = True
            index, offset = self.slots[b]
            data = self._bytes(index)
            chunk = data[offset:offset + T + 1]
            n = max(0, len(chunk) - 1)
            if n:
                seq = torch.frombuffer(bytearray(chunk), dtype=torch.uint8).long()
                x[b, :n], y[b, :n], mask[b, :n] = seq[:n], seq[1:n + 1], True
                prior = data[max(0, offset - 3):offset]
                padded = [0] * (3 - len(prior)) + list(prior) + list(chunk[:n])
                window[b, :n] = torch.tensor(padded, dtype=torch.long).unfold(0, 4, 1)[:n]
            pages.append(context_pages(data[max(0, offset - self.context_bytes):offset]))
            offset += T
            self.slots[b] = [index, offset] if offset + 1 < len(data) else None
        return Chunk(x, y, mask, window, torch.stack(pages), reset)

    def state(self) -> dict:
        return {'seed': self.seed, 'epoch': self.epoch, 'cursor': self.cursor, 'order': self.order,
                'slots': self.slots}

    def load_state(self, state: dict) -> None:
        self.seed, self.epoch, self.cursor = state['seed'], state['epoch'], state['cursor']
        self.order, self.slots = list(state['order']), [None if s is None else list(s) for s in state['slots']]
        self._cache = {}
