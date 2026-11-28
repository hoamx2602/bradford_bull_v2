"""Shot-boundary detection (doc 01 C4) with TransNetV2, streamed.

TransNetV2 scores every frame (48x27 RGB, native fps) for "a transition happens
here". Upstream `predict_frames` needs the whole video in memory (a 93-minute
30 fps match is 167k thumbnails, ~650 MB); `TransitionScorer` reproduces its
exact windowing (100-frame windows, stride 50, keep frames 25..75, pad the ends
with the first / last frame) on a stream instead.

Cut convention (ours, not upstream's): one cut per above-threshold run, placed
at the frame *after* the run's peak, so a sample at t >= cut belongs to the new
shot. Upstream `predictions_to_scenes` instead ends a scene on the first
above-threshold frame and starts the next after the run; for a hard cut (a
one-frame run) both agree, for a dissolve or a sponsor wipe ours sits mid-way.

Measured on 5 held-out clips (doc 01 E2): threshold 0.3 finds 12/13 hard cuts
and 7/7 gradual transitions with 1 false cut; 0.5 finds 11/13 and 6/7 (threshold
chosen on those same clips, one annotator: optimistic).
"""
from __future__ import annotations

import numpy as np

_WINDOW, _STRIDE, _PAD = 100, 50, 25


class TransitionScorer:
    """Push (27, 48, 3) uint8 RGB thumbnails in order; `probs()` gives the
    per-frame transition probability for every frame scored so far."""

    def __init__(self, model, batch_windows: int = 8):
        self.model = model
        self.batch_windows = max(1, batch_windows)
        self._buf: list[np.ndarray] = []
        self._pending: list[np.ndarray] = []
        self._chunks: list[np.ndarray] = []
        self._n = 0
        self._finished = False
        self._last: np.ndarray | None = None

    def push(self, thumb: np.ndarray) -> bool:
        """Add one frame; True when new probabilities became available."""
        if not self._buf:
            self._buf = [thumb] * _PAD
        self._buf.append(thumb)
        self._last = thumb
        self._n += 1
        return self._take_windows()

    def _take_windows(self) -> bool:
        flushed = False
        while len(self._buf) >= _WINDOW:
            self._pending.append(np.stack(self._buf[:_WINDOW]))
            self._buf = self._buf[_STRIDE:]
            if len(self._pending) >= self.batch_windows:
                flushed = self._flush() or flushed
        return flushed

    def _flush(self) -> bool:
        if not self._pending:
            return False
        import torch

        batch = torch.from_numpy(np.stack(self._pending)).to(self.model.device)
        with torch.no_grad():
            single, _ = self.model.predict_raw(batch)
        self._chunks.append(single[:, _PAD:_PAD + _STRIDE, 0].cpu().numpy().reshape(-1))
        self._pending = []
        return True

    def finish(self) -> np.ndarray:
        if self._n and not self._finished:
            rem = self._n % _STRIDE
            self._buf.extend([self._last] * (_PAD + _STRIDE - (rem if rem else _STRIDE)))
            self._take_windows()
            self._flush()
        self._finished = True
        return self.probs()

    def probs(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, np.float32)
        return np.concatenate(self._chunks)[: self._n]


class CutTracker:
    """Incremental cut extraction from a growing probability array."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self._pos = 0  # next index not yet settled

    def update(self, probs: np.ndarray, times, final: bool = False) -> tuple[list[float], int]:
        """New cuts since the last call, and the last index whose cuts are final."""
        n = len(probs)
        cuts: list[float] = []
        i = self._pos
        while i < n:
            if probs[i] <= self.threshold:
                i += 1
                continue
            j = i
            while j + 1 < n and probs[j + 1] > self.threshold:
                j += 1
            if j == n - 1 and not final:
                break  # the run may continue in the next chunk
            if i > 0:  # a transition "at" frame 0 is the start of the video, not a cut
                peak = i + int(np.argmax(probs[i:j + 1]))
                cuts.append(round(float(times[min(peak + 1, n - 1)]), 4))
            i = j + 1
        self._pos = i
        return cuts, i - 1


def cuts_from_probs(probs: np.ndarray, times, threshold: float) -> list[float]:
    """Offline helper: all cuts of a complete probability array."""
    return CutTracker(threshold).update(np.asarray(probs), times, final=True)[0]
