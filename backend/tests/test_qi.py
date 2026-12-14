"""QI valuation on made-up detections."""
from __future__ import annotations

import pytest

from app.pipeline.qi import QiParams, apply_qi, brand_scores

P = QiParams(full_size=0.1, location_floor=0.25, clutter_k=0.5, full_seconds=1.0, short_factor=0.5, gap_seconds=1.0)


def _facts(brand: str, times, size=0.1, pos=1.0, clarity=1.0) -> list[dict]:
    return [{"brandKey": brand, "t": t, "durSec": 0.5, "size": size, "pos": pos, "clarity": clarity} for t in times]


def _qi(facts) -> float:
    s = brand_scores(facts, P)["klg"]
    return s["qi"] / s["seconds"]


def test_a_big_central_sharp_logo_alone_for_long_enough_scores_everything():
    assert _qi(_facts("klg", [0, 0.5, 1.0])) == pytest.approx(1.0)


@pytest.mark.parametrize("facts, expected", [
    (_facts("klg", [0, 0.5], size=0.05), 0.5),                       # half the full size
    (_facts("klg", [0, 0.5], pos=0.0), 0.25),                        # far edge of the frame
    (_facts("klg", [0, 0.5], clarity=0.6), 0.6),
    (_facts("klg", [0, 0.5]) + _facts("aon", [0, 0.5]), 1 / 1.5),    # one other sponsor on screen
    (_facts("klg", [0]), 0.5),                                       # shorter than a second
    (_facts("klg", [0, 0.5], size=0.9), 1.0),                        # never above 100 %
])
def test_each_factor(facts, expected):
    assert _qi(facts) == pytest.approx(expected)


def test_two_boxes_of_a_brand_in_one_frame_count_once():
    s = brand_scores(_facts("klg", [0, 0.5]) + _facts("klg", [0, 0.5], size=0.02), P)["klg"]
    assert (s["seconds"], s["qi"]) == (1.0, pytest.approx(1.0))


def _result() -> dict:
    return {"metadata": {"audienceSize": 1000, "cpmBase": 30.0, "placementType": "Live Broadcast TV"},
            "logos": [{"class": "klg", "name": "KLG", "emvUsd": 7.0, "qualityExposureSeconds": 1.0}],
            "totalEmvUsd": 7.0}


def test_value_is_quality_seconds_priced_like_a_spot_and_the_original_is_kept():
    original = _result()
    out = apply_qi(original, _facts("klg", [t / 2 for t in range(60)], clarity=0.5), P)     # 30 s at 50 %
    assert out["totalEmvUsd"] == pytest.approx(15.0)            # 15/30 x 30/1000 x 1000
    assert out["metadata"]["fullMediaValue"] == pytest.approx(30.0)
    assert out["metadata"]["qiPct"] == 50.0 and out["logos"][0]["qiPct"] == 50.0
    assert original == _result()


def test_without_facts_there_is_no_value_rather_than_the_other_method():
    out = apply_qi(_result(), [], P)
    assert out["totalEmvUsd"] == 0.0 and out["metadata"]["valuationUnavailable"]
