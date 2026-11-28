"""Box geometry shared by every stage.

One IoU for the whole pipeline (CLAUDE.md §4: one implementation per job).
Until 2026-11-28 five private copies existed (logo tracker, jersey/team filter,
preview stabiliser, two bodyseg stabilisers), differing only in the epsilon
and in how degenerate boxes were handled.
"""
from __future__ import annotations

from collections.abc import Sequence


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes.

    0 for disjoint boxes; a box with x2 < x1 or y2 < y1 counts as empty.
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))
