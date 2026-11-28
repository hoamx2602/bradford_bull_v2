"""The single box IoU used by every stage (app.pipeline.geometry)."""
from __future__ import annotations

import pytest

from app.pipeline.geometry import box_iou


def test_box_iou_basic_cases():
    a = (100, 100, 160, 130)
    assert box_iou(a, a) == pytest.approx(1.0)
    assert box_iou(a, (200, 200, 220, 220)) == 0.0          # disjoint
    assert box_iou(a, (160, 100, 200, 130)) == 0.0          # touching edge
    # 40 x 26 overlap of two 60 x 30 boxes: 1040 / (1800 + 1800 - 1040)
    assert box_iou(a, (120, 104, 180, 134)) == pytest.approx(1040 / 2560)
    assert box_iou(a, (120, 104, 180, 134)) == box_iou((120, 104, 180, 134), a)


def test_box_iou_degenerate_boxes_are_empty():
    assert box_iou((10, 10, 10, 50), (0, 0, 100, 100)) == 0.0       # zero width
    assert box_iou((50, 50, 10, 10), (0, 0, 100, 100)) == 0.0       # inverted
    assert isinstance(box_iou((0, 0, 2, 2), (1, 1, 3, 3)), float)
