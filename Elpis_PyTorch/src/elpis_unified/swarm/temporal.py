"""One worker for the temporal channels of every drone (no thread per drone).

Same semantics as ``TemporalLane``: ``submit`` never blocks; a full queue drops
the sample and revises that channel's source (it now has a gap). Samples of one
channel are processed in submission order.
"""
from __future__ import annotations

import collections
import math
import queue
import threading

from ..temporal import TemporalChannel, TemporalError


class TemporalExecutor:
    def __init__(self, capacity: int = 4096):
        self.dropped = self.processed = self.errors = 0
        self.recent_errors: collections.deque = collections.deque(maxlen=16)
        self._queue: queue.Queue = queue.Queue(maxsize=capacity)
        self._thread = threading.Thread(target=self._run, daemon=True, name='elpis-temporal-shared')
        self._thread.start()

    def _run(self):
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                channel, value, sample = item
                channel.process(value, sample)
                self.processed += 1
            except Exception as exc:        # the worker survives; the sample is lost and counted
                self.errors += 1
                self.recent_errors.append(f'{type(exc).__name__}: {exc}')
            finally:
                self._queue.task_done()

    def submit(self, channel: TemporalChannel, value: float) -> bool:
        value = float(value)
        if not math.isfinite(value):
            raise TemporalError('observation must be finite')
        sample = channel.admit()
        try:
            self._queue.put_nowait((channel, value, sample))
            return True
        except queue.Full:
            self.dropped += 1
            channel.revise()
            return False

    def drain(self) -> None:
        self._queue.join()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=30)

    def note(self) -> dict:
        return {'processed': self.processed, 'dropped': self.dropped, 'errors': self.errors,
                'queued': self._queue.qsize()}
