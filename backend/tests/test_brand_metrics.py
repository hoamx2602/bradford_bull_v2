"""Design/12: per-brand screen metrics (coverage, SoV, clean seconds, clutter, heatmap)."""
from __future__ import annotations

import pytest

from app.pipeline import brand_metrics
from app.pipeline.datatypes import Detection


def _d(t, brand, x=0.0, y=0.0, w=10.0, h=10.0, dt=0.5):
    d = Detection(t=t, class_id=0, raw_name=brand, brand_key=brand, brand_name=brand.upper(), conf=0.5,
                  xyxy=(x, y, x + w, y + h), track_id=-1, frame_w=100, frame_h=100)
    d.dt = dt
    return d


def _by(result):
    return {b["class"]: b for b in result["brands"]}


def test_coverage_is_time_weighted_and_sums_boxes_of_one_brand():
    # klg: one 1 % box at t=0, two 1 % boxes at t=0.5 (2 %); aon alone at t=1.0
    dets = [_d(0.0, "klg"), _d(0.5, "klg"), _d(0.5, "klg", x=50), _d(1.0, "aon", w=20)]
    r = brand_metrics.brand_analytics(dets, duration=10.0, sample_fps=2.0)
    klg, aon = _by(r)["klg"], _by(r)["aon"]
    assert klg["detections"] == 3
    assert klg["screenSeconds"] == 1.0                     # a brand counts once per sample
    assert klg["coveragePresentPct"] == pytest.approx(1.5)  # (0.5*1 + 0.5*2) / 1.0
    assert klg["coverageOverallPct"] == pytest.approx(0.15)
    assert klg["coverageMaxPct"] == 2.0
    assert aon["coverageMaxPct"] == 2.0
    assert r["anyLogoSeconds"] == 1.5
    assert klg["sovPct"] + aon["sovPct"] == pytest.approx(100.0)


def test_clean_seconds_and_clutter():
    dets = [_d(0.0, "klg"), _d(0.0, "aon"), _d(0.5, "klg"), _d(1.0, "klg"), _d(1.0, "aon"), _d(1.0, "mcp")]
    klg = _by(brand_metrics.brand_analytics(dets, 2.0, 2.0))["klg"]
    assert klg["cleanSeconds"] == 0.5                       # only at t=0.5 is it alone
    assert klg["avgOtherBrands"] == pytest.approx((1 + 0 + 2) / 3, abs=0.01)


def test_metrics_do_not_depend_on_sampling_rate():
    # The same 3 s on screen sampled at 2 fps and at 10 fps.
    slow = [_d(i * 0.5, "klg", dt=0.5) for i in range(6)]
    fast = [_d(i * 0.1, "klg", dt=0.1) for i in range(30)]
    a = _by(brand_metrics.brand_analytics(slow, 60.0, 2.0))["klg"]
    b = _by(brand_metrics.brand_analytics(fast, 60.0, 10.0))["klg"]
    for k in ("screenSeconds", "coveragePresentPct", "coverageOverallPct", "longestSeconds", "appearances"):
        assert a[k] == pytest.approx(b[k], abs=0.05), k
    assert a["detections"] != b["detections"]               # a count, not a time: documented


def test_over_time_buckets_and_heatmap_cells():
    # default 60 s buckets and a 6 x 4 grid
    dets = [_d(10.0, "klg", x=0, y=0), _d(70.0, "klg", x=90, y=90), _d(70.5, "klg", x=90, y=90)]
    klg = _by(brand_metrics.brand_analytics(dets, 120.0, 2.0))["klg"]
    assert klg["overTime"] == [0.5, 1.0]
    grid = klg["heatmap"]
    assert grid[0][0] == pytest.approx(1 / 3, abs=1e-3)     # top-left
    assert grid[-1][-1] == pytest.approx(2 / 3, abs=1e-3)   # bottom-right
    assert sum(map(sum, grid)) == pytest.approx(1.0)


def test_runs_break_at_cuts():
    dets = [_d(i * 0.5, "klg") for i in range(8)]           # 4 s continuous
    klg = _by(brand_metrics.brand_analytics(dets, 10.0, 2.0, cuts=[2.0]))["klg"]
    assert klg["appearances"] == 2
    assert klg["longestSeconds"] == 2.0
