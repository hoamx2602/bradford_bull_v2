"""Design/07: Screen seconds = brand presence with no visibility floor, next to the floored seconds."""
from __future__ import annotations

from app.pipeline import exposure
from app.pipeline.datatypes import Detection


def _d(t, brand, vis, x=0.0, dt=0.6):
    d = Detection(t=t, class_id=0, raw_name=brand, brand_key=brand, brand_name=brand.upper(), conf=0.5,
                  xyxy=(x, 0.0, x + 10.0, 10.0), track_id=-1, frame_w=100, frame_h=100)
    d.visibility, d.dt = vis, dt          # PTS dt (0.6), not the 1/fps fallback (0.5)
    return d


def test_screen_seconds_ignore_the_floor_and_count_a_brand_once_per_frame():
    dets = [_d(0.0, "klg", 0.05), _d(0.0, "klg", 0.001, x=50), _d(0.6, "klg", 0.001), _d(1.2, "aon", 0.001)]
    assert exposure.screen_seconds(dets, 2.0) == {"klg": 1.2, "aon": 0.6}
    logos = {lg["class"]: lg for lg in exposure.aggregate_logos(dets, 2.0)}
    assert set(logos) == {"klg"}                       # AON has nothing above the floor
    assert logos["klg"]["totalExposureSeconds"] == 0.6  # floored
    assert logos["klg"]["screenSeconds"] == 1.2
    assert all(lg["screenSeconds"] >= lg["totalExposureSeconds"] for lg in logos.values())
    summary = exposure.screen_summary(dets, 2.0)
    assert summary["total"] == 1.8
    assert [b["class"] for b in summary["brands"]] == ["klg", "aon"]   # AON listed although not in logos
