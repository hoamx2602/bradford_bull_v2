"""Synthetic step 2 (design/16): low-level statistics that tell a synthetic
logo crop from a real one, label-free.

Review 05 found image embeddings separate synthetic from real crops almost
perfectly (AUC 0.998), so they cannot measure progress; and the step-1 prints
were about 2x as contrasted, sharp and saturated as real crops. These three
statistics, compared per size bucket between synthetic and real crops, are
the realism check of the generator (design/16 §5):

- contrast: grey-level std / mean over the crop's centre (crops carry a pad);
- sharpness: mean |Laplacian| / std after scaling the short side to 48 px;
- saturation: mean HSV saturation (0-255).
"""
from __future__ import annotations

import numpy as np


def crop_stats(rgb: np.ndarray, norm_px: int = 48) -> tuple[float, float, float]:
    import cv2

    h, w = rgb.shape[:2]
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    c = g[int(0.1 * h):max(int(0.1 * h) + 1, int(0.9 * h)), int(0.1 * w):max(int(0.1 * w) + 1, int(0.9 * w))]
    contrast = float(c.std() / (c.mean() + 1e-3))
    s = min(h, w)
    r = cv2.resize(g, (max(1, round(w * norm_px / s)), max(1, round(h * norm_px / s))),
                   interpolation=cv2.INTER_AREA)
    sharp = float(np.abs(cv2.Laplacian(r, cv2.CV_32F)).mean() / (r.std() + 1e-3))
    sat = float(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].mean())
    return contrast, sharp, sat


def border_saturation(rgb: np.ndarray, frac: float = 0.08) -> float:
    """Mean HSV saturation of the crop's outer ring: what the logo sits on (a
    white or black shirt reads low, a yellow one high)."""
    import cv2

    h, w = rgb.shape[:2]
    b = max(1, int(frac * min(h, w)))
    ring = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                           rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    return float(cv2.cvtColor(ring[None].astype(np.uint8), cv2.COLOR_RGB2HSV)[0, :, 1].mean())


def stroke_stats(rgb: np.ndarray, up: int = 4, ring: float = 0.1, min_dist: float = 12.0
                 ) -> tuple[float, float] | None:
    """Stroke weight of the mark in a logo crop (with its pad), label-free:
    (stroke width / short side of the ink, share of the ink box that is ink),
    or None when nothing stands out. Ink: pixels farther (Lab) from the crop
    rim's median than Otsu's split; stroke width: twice the median distance
    to the background along the ink skeleton. The crop is upsampled `up`x so
    a 2 px stroke is not a single quantised value."""
    import cv2
    from skimage.morphology import skeletonize

    h, w = rgb.shape[:2]
    if min(h, w) < 8:
        return None
    big = cv2.resize(rgb, (w * up, h * up), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(big.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(1, int(ring * min(lab.shape[:2])))
    rim = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                          lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    d = np.linalg.norm(lab - np.median(rim, axis=0), axis=2)
    if d.max() < min_dist:
        return None
    _, ink = cv2.threshold((d * 255 / d.max()).astype(np.uint8), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = ink.astype(bool)
    ink[:b], ink[-b:], ink[:, :b], ink[:, -b:] = False, False, False, False
    ys, xs = np.nonzero(ink)
    if len(ys) < 20:
        return None
    hh, ww = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    skel = skeletonize(ink)
    if skel.sum() < 5:
        return None
    width = 2 * float(np.median(cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)[skel]))
    return width / min(hh, ww), float(ink.sum() / (hh * ww))


BUCKETS = ((0, 16), (16, 32), (32, 64), (64, 10_000))


def by_size(rows: list[tuple[float, np.ndarray]], max_border_sat: float = 60.0) -> dict:
    """Median statistics per logo-size bucket (short side px), over crops whose
    surroundings are a low-saturation shirt, so synthetic and real crops are
    compared on the same kind of kit. rows: (short side px, RGB crop)."""
    out = {}
    for lo, hi in BUCKETS:
        st = [crop_stats(c) for px, c in rows if lo <= px < hi and border_saturation(c) < max_border_sat]
        out[f"{lo}-{hi if hi < 10_000 else ''}"] = (
            {"n": len(st)} | {k: round(float(v), 3) for k, v in
                              zip(("contrast", "sharpness", "saturation"), np.median(st, axis=0))}
            if st else {"n": 0})
    return out


def summarise(stats: list[tuple[float, float, float]]) -> dict:
    """10/50/90th percentiles of each statistic."""
    a = np.asarray(stats, float).reshape(-1, 3)
    if not len(a):
        return {}
    return {name: [round(float(v), 3) for v in np.percentile(a[:, i], [10, 50, 90])]
            for i, name in enumerate(("contrast", "sharpness", "saturation"))} | {"n": len(a)}
