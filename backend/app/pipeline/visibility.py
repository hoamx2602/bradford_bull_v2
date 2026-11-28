"""Tier 1 — per-frame visibility score.

Implements LOGOS_Exposure_Pricing_Algorithm.md §Tầng 1:

    Visibility = Size x Position x Clarity x OBB_penalty

- Size     = sqrt(box_area / frame_area)        (sqrt so a huge logo can't dominate)
- Position = exp(-dist_from_center^2 / (0.3*W)^2), sigma from the WIDTH on both
             axes. On a 16:9 frame: centre 1.0, middle of the top/bottom edge 0.415,
             middle of the left/right edge 0.062, corner 0.026 (not ~0.1 as the
             pricing spec says; design/06 W3).
- Clarity  = detector confidence (RF-DETR or YOLO). Not calibrated and brand-
             dependent: at the same logo size the median differs 2.6x between
             brands (design/06 W2).
- OBB_pen. = 1.0 (HBB model). The spec's area_HBB / area_OBB is >= 1, i.e. a BONUS
             for tilted logos; a penalty would be area_OBB / area_HBB. Do not enable
             either: design/06 §4 measures the logo area from a mask instead (W5).

The product has no unit (median 0.009 on two full matches, design/06 §1.3), so
the hard `visibility_floor` in exposure.py cuts most detections and small fixed
placements most of all (design/06 W1, §8).
"""
from __future__ import annotations

import math

from app.pipeline.datatypes import Detection

OBB_PENALTY = 1.0  # horizontal-box model; see module docstring.


def size_score(det: Detection) -> float:
    frame_area = max(1.0, det.frame_w * det.frame_h)
    return math.sqrt(min(1.0, det.area / frame_area))


def position_score(det: Detection) -> float:
    cx0, cy0 = det.frame_w / 2, det.frame_h / 2
    dist2 = (det.cx - cx0) ** 2 + (det.cy - cy0) ** 2
    sigma = 0.3 * det.frame_w
    return math.exp(-dist2 / (sigma * sigma)) if sigma > 0 else 0.0


def annotate(detections: list[Detection]) -> None:
    """Fill det.visibility and the individual factor components in place.

    The components (f_size/f_pos/f_clarity/f_obb) are stored so AI-percentage can
    later be recomputed under a different subset of enabled factors without
    re-running detection; visibility itself stays their clamped product.
    """
    for det in detections:
        det.f_size = size_score(det)
        det.f_pos = position_score(det)
        det.f_clarity = det.conf
        det.f_obb = OBB_PENALTY
        det.visibility = max(0.0, min(1.0, det.f_size * det.f_pos * det.f_clarity * det.f_obb))
