"""Logo-crop sharpness (doc 01 C8) — a recorded feature, not a filter.

Detector confidence does not track blur (Spearman −0.23…+0.22 across the five
held-out clips, doc 01 W7), so "clarity = confidence" says nothing about
motion blur. Each detection gets `f_sharp`: variance of the Laplacian of its
grayscale crop resized to a fixed size (`sharp_crop_width` x `sharp_crop_height`,
64x32 by default), so values compare across logo sizes.

Not used in visibility / EMV until doc 06 calibrates it against human ratings.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.config import get_settings
from app.pipeline.datatypes import Detection


def crop_sharpness(gray: np.ndarray, xyxy, size: tuple[int, int]) -> float | None:
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = cv2.resize(gray[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def annotate(detections: list[Detection], frame_bgr: np.ndarray) -> None:
    if not detections:
        return
    s = get_settings()
    size = (s.sharp_crop_width, s.sharp_crop_height)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    for d in detections:
        d.f_sharp = crop_sharpness(gray, d.xyxy, size)
