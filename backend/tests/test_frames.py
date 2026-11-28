"""Stage 1-2: PTS-based probe and sampling grid (doc 01 C1 / E5)."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from app.pipeline import frames, ingest


def _write(path: Path, pts_seconds: list[float], rate: int = 25) -> Path:
    """Tiny H.264/MPEG-4 file whose frames sit at the given PTS (VFR allowed)."""
    tb = Fraction(1, 1000)
    with av.open(str(path), "w") as out:
        st = out.add_stream("mpeg4", rate=rate)
        st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
        st.time_base = tb
        st.codec_context.time_base = tb
        for i, t in enumerate(pts_seconds):
            img = np.full((48, 64, 3), (i * 7) % 255, np.uint8)
            fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            fr.pts = int(round(t * 1000))
            fr.time_base = tb
            for pkt in st.encode(fr):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return path


@pytest.mark.parametrize("fps", [25, 30, 50])
def test_grid_gives_exact_rate_on_cfr(tmp_path, fps):
    path = _write(tmp_path / f"cfr{fps}.mp4", [i / fps for i in range(fps * 10)], rate=fps)
    meta = ingest.probe(path)
    assert meta.duration_seconds == pytest.approx(10.0, abs=0.05)
    sampler = frames.FrameSampler(path, 2.0)
    times = [t for t, _ in sampler]
    assert len(times) == 20
    assert times[:3] == pytest.approx([0.0, 0.5, 1.0], abs=0.5 / fps + 1e-3)  # 25 fps: 0.48|0.52 tie
    dts, _ = frames.sample_durations(times, sampler.end_time, 2.0, sampler.holes)
    assert sum(dts) == pytest.approx(10.0, abs=1 / fps)


def test_vfr_timestamps_do_not_drift(tmp_path):
    # Frame spacing alternates 1/50 and 1/20: the old idx/fps clock drifts here.
    pts, t = [], 0.0
    for i in range(600):
        pts.append(t)
        t += 0.02 if i % 2 else 0.05
    path = _write(tmp_path / "vfr.mp4", pts, rate=30)
    times = [t for t, _ in frames.FrameSampler(path, 2.0)]
    grid = np.arange(len(times)) * 0.5
    assert np.max(np.abs(np.array(times) - grid)) <= 0.05
    assert times[-1] == pytest.approx(pts[-1], abs=0.5)


def test_held_frame_in_mp4_counts_as_screen_time(tmp_path):
    # MP4 stores a 3 s jump as a 3 s-long frame (the picture is held), so the
    # time is on screen and must be counted, not capped.
    pts = [i / 25 for i in range(50)] + [5 + i / 25 for i in range(50)]
    path = _write(tmp_path / "held.mp4", pts)
    sampler = frames.FrameSampler(path, 2.0)
    times = [t for t, _ in sampler]
    dts, long_holds = frames.sample_durations(times, sampler.end_time, 2.0, sampler.holes, max_hold=5.0)
    assert sampler.holes == [] and long_holds == []
    assert sum(dts) == pytest.approx(sampler.end_time, abs=0.05)


def test_pts_clock_hole_none_and_reset():
    clock = frames.PtsClock(nominal_dur=0.04, hole_seconds=1.0)
    ts = [clock(p, 0.04)[0] for p in (10.0, 10.04, 10.08)]
    assert ts == pytest.approx([0.0, 0.04, 0.08])
    assert clock(None, None)[0] == pytest.approx(0.12)      # missing PTS continues
    assert clock(10.5, 0.04)[0] == pytest.approx(0.5) and clock.holes == []  # 0.34 s gap: not a hole
    assert clock(13.0, 0.04)[0] == pytest.approx(3.0)       # forward jump: a hole
    assert clock.holes == [pytest.approx((0.54, 3.0))]
    t_reset = clock(0.5, 0.04)[0]                           # PTS reset (3 s back: concatenated TS)
    assert t_reset == pytest.approx(3.04) and clock.rebased == 1
    assert clock(0.54, 0.04)[0] == pytest.approx(3.08)


def test_pts_clock_without_holes_treats_gaps_as_held():
    clock = frames.PtsClock(nominal_dur=0.04, hole_seconds=None)
    clock(0.0, 0.04)
    assert clock(5.0, 0.04)[0] == pytest.approx(5.0) and clock.holes == []


def test_sample_durations_subtracts_holes_only():
    dts, _ = frames.sample_durations([0.0, 0.5, 3.0], 3.5, 2.0, holes=[(0.6, 2.9)])
    assert dts == pytest.approx([0.5, 0.2, 0.5])


def test_long_hold_is_capped_and_reported():
    # a 5-minute gap in a remuxed capture: credit at most max_hold to one frame
    dts, long_holds = frames.sample_durations([0.0, 0.5, 300.5], 301.0, 2.0, max_hold=5.0)
    assert dts == pytest.approx([0.5, 5.0, 0.5])
    assert long_holds == [(0.5, 295.0)]


def test_pts_clock_small_backstep_is_clamped_not_rebased():
    clock = frames.PtsClock(nominal_dur=0.04, hole_seconds=None, reset_seconds=1.0)
    ts = [clock(p, 0.04)[0] for p in (0.0, 0.04, 0.12, 0.08, 0.16, 0.20)]
    assert clock.rebased == 0
    assert ts[4:] == pytest.approx([0.16, 0.20])          # later frames keep their time
    assert ts[3] == pytest.approx(0.121) and ts == sorted(ts)


def test_pts_clock_anchors_after_missing_pts():
    clock = frames.PtsClock(nominal_dur=0.04, hole_seconds=1.0)
    ts = [clock(None, 0.04)[0] for _ in range(3)] + [clock(p, 0.04)[0] for p in (50.0, 50.04)]
    assert ts == pytest.approx([0.0, 0.04, 0.08, 0.12, 0.16])
    assert clock.rebased == 0 and clock.holes == []


def test_nonzero_start_time_starts_clock_at_zero(tmp_path):
    path = _write(tmp_path / "late.mp4", [7.0 + i / 25 for i in range(100)])
    times = [t for t, _ in frames.FrameSampler(path, 2.0)]
    assert times[0] == 0.0 and times[1] == pytest.approx(0.5, abs=0.021)  # 25 fps: 0.48|0.52 tie


def test_bframes_h264_are_sampled_in_presentation_order(tmp_path):
    from fractions import Fraction

    if "libx264" not in av.codecs_available:
        pytest.skip("PyAV build without libx264")
    path, tb = tmp_path / "bframes.mp4", Fraction(1, 25)
    with av.open(str(path), "w") as out:
        st = out.add_stream("libx264", rate=25, options={"bframes": "3", "preset": "ultrafast"})
        st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
        for i in range(100):
            fr = av.VideoFrame.from_ndarray(np.full((48, 64, 3), (i * 2) % 255, np.uint8), format="rgb24")
            fr.pts, fr.time_base = i, tb
            for pkt in st.encode(fr):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    times = [t for t, _ in frames.FrameSampler(path, 2.0)]
    assert times == sorted(times) and len(times) == 8
    assert np.max(np.abs(np.array(times) - np.arange(8) * 0.5)) <= 0.021


def test_deinterlace_graph_keeps_timestamps(tmp_path):
    # bwdif only touches frames flagged interlaced; this exercises the filter
    # graph (push / pull / flush) and checks PTS survive it.
    path = _write(tmp_path / "prog.mp4", [i / 25 for i in range(100)])
    plain = [t for t, _ in frames.FrameSampler(path, 2.0)]
    through = [t for t, _ in frames.FrameSampler(path, 2.0, deinterlace=True)]
    assert through == plain


def test_expected_sample_count_matches_grid():
    meta = ingest.VideoMeta(duration_seconds=6.033, fps=30, width=1, height=1, frame_count=181)
    assert frames.expected_sample_count(meta, 2.0) == 13


def test_assign_sample_durations_by_timestamp():
    from app.pipeline.datatypes import Detection

    d = Detection(t=0.5, class_id=0, raw_name="x", brand_key="x", brand_name="X", conf=1,
                  xyxy=(0, 0, 1, 1), track_id=1, frame_w=10, frame_h=10)
    frames.assign_sample_durations([d], [0.0, 0.5, 1.0], [0.5, 0.48, 0.5])
    assert d.dt == 0.48
