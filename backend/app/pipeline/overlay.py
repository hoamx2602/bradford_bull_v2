"""Static broadcast-graphic mask (doc 01 C3): scorebugs, channel watermarks.

A graphic is the part of the picture that does not change while the camera
moves: pixels that stay within ±tol of their temporal median for most of a
sliding window, *and* lie on an edge of that median (flat sky or a static wide
shot has stable pixels but no persistent edges at the same place).

Detections are then tagged `context="graphic"` when most of the box is in the
mask AND boxes keep reappearing at the same coordinates. The second test is the
guard against LED boards or a long static camera: shirt logos move, graphics
don't. A fixed screen-corner rule would instead have deleted 93 real shirt
logos on clip H (doc 01 W4).

Pure numpy / OpenCV, no model; cost is negligible next to the detector.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.pipeline.datatypes import Detection
from app.pipeline.teamid.jersey import box_iou

# Canny hysteresis on the 8-bit median thumbnail; the standard 1:3 ratio
# (an algorithm constant, not a tuning knob).
_CANNY_LO, _CANNY_HI = 50, 150
_MIN_SAMPLES = 3  # a median of fewer frames is meaningless at any window length


@dataclass
class OverlayMasks:
    """Piecewise-constant masks: masks[i] applies to [starts[i], starts[i+1])."""

    starts: list[float] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)   # bool (h, w)
    width: int = 0
    height: int = 0

    def at(self, t: float) -> np.ndarray | None:
        if not self.masks:
            return None
        i = max(0, bisect_right(self.starts, t) - 1)
        return self.masks[i]

    def mean_coverage(self) -> float:
        return float(np.mean([m.mean() for m in self.masks])) if self.masks else 0.0


def build_masks(thumbs: np.ndarray, times: np.ndarray, *, window_s: float, step_s: float,
                tol: int, stable_frac: float, dilate_px: int,
                min_window_s: float) -> OverlayMasks:
    """thumbs: (N, h, w) uint8 grayscale sampled at `times` (seconds, ascending).

    Windows covering less than `min_window_s` of video get an empty mask:
    stability over a few seconds says nothing about a graphic.
    """
    n = len(thumbs)
    if n < _MIN_SAMPLES or float(times[-1] - times[0]) < min_window_s:
        return OverlayMasks()
    h, w = thumbs.shape[1:3]
    t_end = float(times[-1])
    kernel = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8) if dilate_px > 0 else None
    out = OverlayMasks(width=w, height=h)
    start = 0.0
    while start <= t_end:
        centre = start + step_s / 2
        lo = max(0.0, min(centre - window_s / 2, t_end - window_s))
        hi = lo + window_s
        i0, i1 = np.searchsorted(times, lo), np.searchsorted(times, hi, side="right")
        win = thumbs[i0:i1]
        mask = np.zeros((h, w), bool)
        if len(win) >= _MIN_SAMPLES and float(times[i1 - 1] - times[i0]) >= min_window_s:
            median = np.median(win, axis=0).astype(np.uint8)
            stable = (np.abs(win.astype(np.int16) - median) <= tol).mean(axis=0) >= stable_frac
            edges = cv2.Canny(median, _CANNY_LO, _CANNY_HI) > 0
            core = (stable & edges).astype(np.uint8)
            mask = (cv2.dilate(core, kernel) if kernel is not None else core) > 0
        out.starts.append(start)
        out.masks.append(mask)
        start += step_s
    return out


def _thumb_box(d: Detection, masks: OverlayMasks) -> tuple[int, int, int, int]:
    sx, sy = masks.width / max(1, d.frame_w), masks.height / max(1, d.frame_h)
    x1, y1, x2, y2 = d.xyxy
    return (int(np.floor(x1 * sx)), int(np.floor(y1 * sy)),
            int(np.ceil(x2 * sx)), int(np.ceil(y2 * sy)))


def box_mask_fraction(d: Detection, masks: OverlayMasks) -> float:
    m = masks.at(d.t)
    if m is None:
        return 0.0
    x1, y1, x2, y2 = _thumb_box(d, masks)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(masks.width, max(x2, x1 + 1)), min(masks.height, max(y2, y1 + 1))
    region = m[y1:y2, x1:x2]
    return float(region.mean()) if region.size else 0.0


def tag_graphics(detections: list[Detection], masks: OverlayMasks, *, min_box_frac: float,
                 static_iou: float, min_static_seconds: float, window_s: float,
                 bucket_px: int, default_dt: float) -> int:
    """Set context="graphic" on static in-mask detections; returns how many.

    "Static" = boxes of any brand at the same place (IoU >= static_iou) add up
    to >= min_static_seconds of screen time (Σ dt over distinct sample times)
    within ±window_s/2. Counting seconds, not samples, keeps the rule the same
    at any sampling rate.
    """
    if not masks.masks:
        return 0
    cands = [d for d in detections if box_mask_fraction(d, masks) >= min_box_frac]
    if not cands:
        return 0

    def bucket(d: Detection) -> tuple[int, int]:
        x1, y1, x2, y2 = _thumb_box(d, masks)
        return (x1 + x2) // (2 * bucket_px), (y1 + y2) // (2 * bucket_px)

    buckets: dict[tuple[int, int], list[Detection]] = defaultdict(list)
    for d in cands:
        buckets[bucket(d)].append(d)
    for lst in buckets.values():
        lst.sort(key=lambda o: o.t)
    keys = {b: [o.t for o in lst] for b, lst in buckets.items()}

    tagged = 0
    for d in cands:
        bx, by = bucket(d)
        seen: dict[float, float] = {}
        for nb in ((bx + dx, by + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            lst = buckets.get(nb)
            if not lst:
                continue
            ts = keys[nb]
            for o in lst[bisect_left(ts, d.t - window_s / 2):bisect_right(ts, d.t + window_s / 2)]:
                if o.t not in seen and box_iou(d.xyxy, o.xyxy) >= static_iou:
                    seen[o.t] = o.dt or default_dt
            if sum(seen.values()) >= min_static_seconds - 1e-9:
                break
        if sum(seen.values()) >= min_static_seconds - 1e-9:
            d.context = "graphic"
            tagged += 1
    return tagged
