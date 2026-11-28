"""Tier-2 exposure: brand-level presence, PTS dt, cuts, sampling-rate invariance."""
from __future__ import annotations

import random

from app.pipeline import exposure
from app.pipeline.datatypes import Detection


def _det(t, track_id=1, vis=0.5, dt=0.5, brand="bartercard", x=0.0):
    d = Detection(
        t=t, class_id=1, raw_name=f"{brand}_home", brand_key=brand,
        brand_name=brand.title(), conf=0.8, xyxy=(x, 0, x + 10, 10),
        track_id=track_id, frame_w=100, frame_h=100,
    )
    d.visibility = vis
    d.dt = dt
    return d


def test_continuous_presence_forms_one_segment():
    # 6 samples at 2 fps (dt=0.5) -> 3.0 s present -> one segment, 1-5 s band.
    dets = [_det(i * 0.5) for i in range(6)]
    logo = exposure.aggregate_logos(dets, sample_fps=2.0)[0]
    assert logo["name"] == "Bartercard"
    assert logo["segmentCount"] == 1
    assert logo["totalExposureSeconds"] == 3.0
    seg = logo["segments"][0]
    assert (seg["startTime"], seg["endTime"]) == (0.0, 3.0)
    assert seg["durationWeight"] == 1.0


def test_gap_longer_than_segment_gap_splits():
    # absent 3.5 s between bursts (> 1.0 s) -> two segments; time is not bridged.
    dets = [_det(t) for t in (0.0, 0.5, 1.0)] + [_det(t) for t in (5.0, 5.5, 6.0)]
    logo = exposure.aggregate_logos(dets, sample_fps=2.0)[0]
    assert logo["segmentCount"] == 2
    assert logo["totalExposureSeconds"] == 3.0


def test_short_dropout_is_bridged_but_not_counted():
    # one missed sample (0.5 s absent <= 1.0 s): one segment, 2.5 s of presence.
    dets = [_det(t) for t in (0.0, 0.5, 1.0, 2.0, 2.5)]
    logo = exposure.aggregate_logos(dets, sample_fps=2.0)[0]
    assert logo["segmentCount"] == 1
    assert logo["totalExposureSeconds"] == 2.5


def test_cut_breaks_segment():
    dets = [_det(i * 0.5) for i in range(6)]
    logo = exposure.aggregate_logos(dets, sample_fps=2.0, cuts=[1.2])[0]
    assert logo["segmentCount"] == 2
    assert [s["startTime"] for s in logo["segments"]] == [0.0, 1.5]


def test_long_segment_gets_premium_weight():
    dets = [_det(i * 0.5) for i in range(16)]  # 8 s
    logos = exposure.aggregate_logos(dets, sample_fps=2.0)
    assert logos[0]["segments"][0]["durationWeight"] == 1.2


def test_low_visibility_dropped():
    dets = [_det(i * 0.5, vis=0.001) for i in range(6)]
    assert exposure.aggregate_logos(dets, sample_fps=2.0) == []


def test_two_logos_of_one_brand_in_a_frame_count_once():
    # Two players wearing the sponsor in the same frames: union, not a sum.
    a = [_det(i * 0.5, track_id=1, x=0) for i in range(4)]
    b = [_det(i * 0.5, track_id=2, x=50) for i in range(4)]
    logos = exposure.aggregate_logos(a + b, sample_fps=2.0)
    assert len(logos) == 1
    assert logos[0]["totalExposureSeconds"] == 2.0
    assert logos[0]["segmentCount"] == 1


def test_track_fragmentation_does_not_change_seconds():
    # Same presence, every sample a new track id (a broken tracker).
    frag = [_det(i * 0.5, track_id=i) for i in range(10)]
    whole = [_det(i * 0.5, track_id=1) for i in range(10)]
    f, w = exposure.aggregate_logos(frag, 2.0)[0], exposure.aggregate_logos(whole, 2.0)[0]
    assert f["totalExposureSeconds"] == w["totalExposureSeconds"] == 5.0
    assert f["qualityExposureSeconds"] == w["qualityExposureSeconds"]


def test_real_dt_is_used_not_nominal():
    # 25 fps source sampled on the PTS grid: dt is what the sampler measured.
    dets = [_det(i * 0.48, dt=0.48) for i in range(5)]
    logo = exposure.aggregate_logos(dets, sample_fps=2.0)[0]
    assert logo["totalExposureSeconds"] == 2.4


def test_screen_time_is_invariant_to_sampling_rate():
    # A brand that flickers on and off in runs of 0.1-3 s over 120 s, observed
    # at 30 fps and at 2 fps (every phase). The 2 fps estimate must be unbiased.
    rng = random.Random(7)
    on: list[tuple[float, float]] = []
    t = 0.0
    while t < 120:
        dur = rng.uniform(0.1, 3.0)
        if rng.random() < 0.5:
            on.append((t, t + dur))
        t += dur + rng.uniform(0.1, 2.0)

    def present(x):
        return any(a <= x < b for a, b in on)

    def total(step, phase):
        n = int((120 - phase) / step)
        dets = [_det(phase + k * step, dt=step) for k in range(n) if present(phase + k * step)]
        logos = exposure.aggregate_logos(dets, sample_fps=1 / step)
        return logos[0]["totalExposureSeconds"] if logos else 0.0

    truth = total(1 / 30, 0.0)
    at_2fps = [total(0.5, k / 30) for k in range(15)]
    assert abs(sum(at_2fps) / len(at_2fps) - truth) / truth < 0.03


def test_graphics_summary_only_counts_graphic_context():
    live = [_det(i * 0.5) for i in range(4)]
    bug = [_det(i * 0.5, brand="topnotch") for i in range(6)]
    for d in bug:
        d.context = "graphic"
    rows = exposure.graphics_summary(live + bug)
    assert rows == [{"name": "Topnotch", "class": "topnotch", "seconds": 3.0, "detections": 6}]
