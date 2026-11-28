"""Tier-1 visibility scoring."""
from __future__ import annotations

from app.pipeline.datatypes import Detection
from app.pipeline import visibility


def _det(xyxy, conf=1.0, w=1000, h=1000):
    return Detection(
        t=0.0, class_id=1, raw_name="x_home", brand_key="x", brand_name="X",
        conf=conf, xyxy=xyxy, track_id=1, frame_w=w, frame_h=h,
    )


def _vis(d):
    visibility.annotate([d])
    return d.visibility


def test_scores_in_unit_range():
    d = _det((400, 400, 600, 600))
    assert 0.0 <= _vis(d) <= 1.0


def test_position_values_documented_in_the_module_are_true():
    """design/06 W3: on 16:9 the corner is 0.026, not ~0.1."""
    w, h = 1920, 1080
    corner = _det((0, 0, 2, 2), w=w, h=h)
    side = _det((0, h / 2 - 1, 2, h / 2 + 1), w=w, h=h)
    top = _det((w / 2 - 1, 0, w / 2 + 1, 2), w=w, h=h)
    assert abs(visibility.position_score(corner) - 0.026) < 0.003
    assert abs(visibility.position_score(side) - 0.062) < 0.003
    assert abs(visibility.position_score(top) - 0.415) < 0.005


def test_centre_beats_corner():
    centre = _det((450, 450, 550, 550))
    corner = _det((0, 0, 100, 100))
    assert visibility.position_score(centre) > visibility.position_score(corner)


def test_bigger_logo_higher_size_score():
    small = _det((480, 480, 520, 520))
    big = _det((300, 300, 700, 700))
    assert visibility.size_score(big) > visibility.size_score(small)


def test_confidence_scales_visibility():
    hi = _det((400, 400, 600, 600), conf=0.9)
    lo = _det((400, 400, 600, 600), conf=0.2)
    assert _vis(hi) > _vis(lo)
