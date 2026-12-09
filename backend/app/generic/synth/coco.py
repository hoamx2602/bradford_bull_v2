"""Synthetic step 2 (design/16 §3): labels in COCO form.

Positives are boxes. Ignore regions are MASKS (review 06: box ignores
swallowed whole shirts and the negatives on them): one `iscrowd=1`
annotation per connected piece of the ignore mask, with its run-length
encoding, so a trainer can drop the loss of predictions centred in it.
"""
from __future__ import annotations

import numpy as np


def rle(mask: np.ndarray) -> dict:
    """COCO uncompressed RLE (column-major runs, starting with background)."""
    flat = np.asfortranarray(mask.astype(np.uint8)).ravel(order="F")
    change = np.flatnonzero(np.diff(flat)) + 1
    runs = np.diff(np.r_[0, change, flat.size])
    counts = ([0] if flat.size and flat[0] else []) + runs.tolist()
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": [int(c) for c in counts]}


def ignore_annotations(mask: np.ndarray, min_px: int = 4) -> list[dict]:
    """Per connected piece of `mask`: bbox (xywh), area and RLE segmentation."""
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_px:
            continue
        out.append({"bbox": [x, y, w, h], "area": area, "iscrowd": 1, "segmentation": rle(lab == i)})
    return out
