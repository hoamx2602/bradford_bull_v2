"""design/18: every detection ends up in a stored, playable piece of the video."""
from __future__ import annotations

import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import console
from app.db.base import init_db, session_scope
from app.db.repository import AnalysisRepository, JobRepository
from app.jobs import segments as seg_jobs
from app.jobs.segment_queue import BACKGROUND, OPENED, SegmentQueue, SegmentTask
from app.main import create_app
from app.pipeline.segments import build_segments, split_video


def _facts(a, b, brand="klg", dt=0.5, **kw):
    return [{"t": a + i * dt, "brandKey": brand, "brandName": brand.upper(), "durSec": dt, "size": 0.1, **kw}
            for i in range(round((b - a) / dt))]


def _build(facts, duration, cuts=()):
    return build_segments(facts, duration, cuts, lo=6.0, hi=20.0, min_side=0.02)


# ── splitting ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cuts", [[], [3, 5, 9, 40, 41, 90], [0.5 * i for i in range(1, 200)], [99.9]])
def test_pieces_cover_the_video_without_gaps_and_stay_under_the_maximum(cuts):
    p = split_video(100.0, cuts, 6.0, 20.0)
    assert p[0][0] == 0.0 and p[-1][1] == 100.0
    assert all(a[1] == pytest.approx(b[0]) for a, b in zip(p, p[1:]))
    assert all(0 < b - a <= 20.0 + 1e-6 for a, b in p)


def test_boundaries_are_shot_cuts_and_short_shots_are_joined():
    assert split_video(30.0, [4.0, 8.0, 15.0], 6.0, 20.0) == [(0.0, 8.0), (8.0, 15.0), (15.0, 30.0)]


def test_every_detection_is_in_exactly_one_segment():
    facts = _facts(0, 100) + _facts(30, 33, "mcp")
    segs = _build(facts, 100.0, [7, 13, 50])
    assert sum(s["detections"] for s in segs) == len(facts)


def test_tiny_logos_are_kept_but_not_called_clear():
    """Scenes drop a wide shot with unreadable logos; here it must stay checkable."""
    far, near = _build(_facts(0, 10, side=0.01) + _facts(10, 20, side=0.1), 20.0, [10.0])
    assert (far["clear"], near["clear"]) == (False, True)
    assert far["brands"][0]["screenSeconds"] == 10.0


def test_pieces_without_logos_are_dropped_and_old_facts_have_no_clear_flag():
    segs = _build(_facts(45, 50), 100.0)
    assert [(s["start"], s["end"], s["clear"]) for s in segs] == [(40.0, 60.0, None)]


def test_segments_do_not_depend_on_the_sampling_rate():
    def run(dt):
        return [(s["id"], s["brands"]) for s in _build(_facts(12, 48, dt=dt, side=0.1), 60.0, [10, 30])]

    assert run(0.5) == run(0.1)


def test_clip_timeline_is_relative_to_the_clip_and_joins_neighbouring_samples():
    facts = _facts(21, 23) + _facts(30, 31) + _facts(39.5, 40.5)
    seg = build_segments(facts, 60.0, [20.0, 40.0], lo=6.0, hi=20.0, min_side=0.02)
    assert seg[0]["brands"][0]["intervals"] == [[1.0, 3.0], [10.0, 11.0], [19.5, 20.0]]


def test_a_detection_on_the_last_instant_is_not_lost():
    assert _build(_facts(20, 20.5), 20.0)[0]["detections"] == 1


# ── queue ────────────────────────────────────────────────────────────────

def _until(cond, seconds=5.0):
    end = time.time() + seconds
    while not cond() and time.time() < end:
        time.sleep(0.01)
    assert cond()


def test_an_opened_clip_overtakes_the_rest_and_background_waits_for_the_analysis(tmp_path):
    done, busy = [], threading.Event()
    busy.set()

    def render(task):
        done.append(task.out.name)
        task.out.write_bytes(b"x")
        return True

    q = SegmentQueue(render, busy.is_set, poll_seconds=0.01)
    tasks = [SegmentTask("a", tmp_path / "v.mp4", i, i + 1, tmp_path / f"{i}.mp4") for i in range(4)]
    assert q.add(tasks, BACKGROUND) == 4 and q.add(tasks, BACKGROUND) == 0
    time.sleep(0.05)
    assert done == [] and q.status(tasks[3].out) == "queued"
    q.add([tasks[3]], OPENED)
    _until(lambda: done == ["3.mp4"])
    busy.clear()
    _until(lambda: len(done) == 4)
    assert done == ["3.mp4", "0.mp4", "1.mp4", "2.mp4"]        # and 3 is not rendered twice
    _until(lambda: q.status(tasks[0].out) == "stored")
    q.shutdown()


def test_a_failed_clip_is_reported_does_not_stop_the_queue_and_can_be_retried(tmp_path):
    calls = []

    def render(task):
        calls.append(task.out.name)
        if len(calls) == 1:
            raise RuntimeError("boom")
        task.out.write_bytes(b"x")
        return True

    q = SegmentQueue(render, lambda: False, poll_seconds=0.01)
    a, b = (SegmentTask("a", tmp_path / "v.mp4", i, i + 1, tmp_path / f"{i}.mp4") for i in range(2))
    q.add([a, b])
    _until(lambda: q.status(b.out) == "stored")
    assert q.status(a.out) == "failed"
    q.add([a], OPENED)
    _until(lambda: q.status(a.out) == "stored")
    q.shutdown()


def test_sparse_detection_keeps_the_box_on_every_frame_and_survives_one_miss(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from app.pipeline.annotate import render_preview
    from app.pipeline.datatypes import Detection

    rng = np.random.default_rng(0)
    patch, src = rng.integers(0, 255, (24, 40, 3), np.uint8), tmp_path / "s.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 120))
    for i in range(30):
        f = np.full((120, 320, 3), 60, np.uint8)
        f[40:64, 20 + 3 * i:60 + 3 * i] = patch
        w.write(f)
    w.release()
    calls = []

    def detect(_frame, t, _size):
        i = round(t * 30)
        calls.append(i)
        if i == 12:
            return []                                     # one missed detection
        return [Detection(t=t, class_id=0, raw_name="klg", brand_key="klg", brand_name="KLG", conf=0.9,
                          xyxy=(20.0 + 3 * i, 40.0, 60.0 + 3 * i, 64.0), track_id=-1, frame_w=320, frame_h=120)]

    _, dets = render_preview(src, 30, 320, 120, detect, tmp_path / "o.mp4", max_width=320, max_frames=99,
                             detect_imgsz=0, stabilize=True, detect_every=3)
    assert calls == list(range(0, 30, 3))
    boxes = {round(d.t * 30): d.xyxy[0] for d in dets}
    assert set(range(3, 30)) <= set(boxes)                # drawn on every frame once confirmed
    assert all(abs(x - (20 + 3 * i)) < 4 for i, x in boxes.items())     # and it follows the logo


def test_boxes_are_moved_independently_by_one_flow_call():
    pytest.importorskip("cv2")
    import numpy as np

    from app.pipeline.annotate import _PreviewStabilizer

    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 255, (2, 30, 50), np.uint8)

    def frame(dxa, dyb):
        f = np.full((200, 400), 90, np.uint8)
        f[40:70, 50 + dxa:100 + dxa] = a
        f[120 + dyb:150 + dyb, 250:300] = b
        return f

    s = _PreviewStabilizer()
    s._prev_gray = frame(0, 0)
    flat = (320, 10, 380, 60)                              # nothing to track there
    fa, none, fb = s._flows(frame(4, -3), [(50, 40, 100, 70), flat, (250, 120, 300, 150)])
    assert none is None
    assert fa == pytest.approx((4, 0), abs=0.2) and fb == pytest.approx((0, -3), abs=0.2)


# ── API ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def client(tmp_path, monkeypatch):
    from app.storage.local import LocalStorage
    from app.api import routes_segments

    store = LocalStorage(tmp_path)
    for mod in (seg_jobs, routes_segments):
        monkeypatch.setattr(mod, "get_storage", lambda: store)

    def render(task):
        task.out.parent.mkdir(parents=True, exist_ok=True)
        task.out.write_bytes(b"clip")
        return True

    q = SegmentQueue(render, lambda: False, poll_seconds=0.01)
    monkeypatch.setattr(seg_jobs, "_queue", q)
    (tmp_path / "up.mp4").write_bytes(b"video")
    init_db()
    with TestClient(create_app()) as c:
        yield c
    q.shutdown()


def _store(aid: str, key: str = "up.mp4") -> str:
    res = {"id": aid, "eventName": "Test", "videoName": "v.mp4", "videoDurationSeconds": 40.0, "logos": [],
           "totalEmvUsd": 0, "structure": {"cutTimes": [10.0]}}
    with session_scope() as s:
        AnalysisRepository(s).create(res, facts=_facts(0, 40, side=0.1))
        job = JobRepository(s).create(event_name="Test", video_name="v.mp4", storage_key=key, kit="home",
                                      audience_size=0, placement_type="TV", cpm_base=1.0)
        JobRepository(s).mark_done(job.id, aid)
        return job.id


def test_open_one_then_store_all(client):
    _store("segments01")
    base = "/api/analyses/segments01/segments"
    d = client.get(base).json()
    assert d["videoStored"] and d["stored"] == 0 and {s["status"] for s in d["segments"]} == {"missing"}
    sid = d["segments"][0]["id"]
    assert client.get(f"{base}/{sid}/clip").status_code == 404
    client.post(f"{base}/{sid}/render")
    _until(lambda: client.get(f"{base}/{sid}/clip").status_code == 200)
    client.post(f"{base}/render")
    _until(lambda: client.get(base).json()["stored"] == len(d["segments"]))
    assert client.get(f"{base}/0-1/clip").status_code == 404
    assert client.get("/api/analyses/nope/segments").status_code == 404


def test_without_the_upload_the_list_still_works_but_nothing_can_be_rendered(client):
    _store("segments02", key="gone.mp4")
    d = client.get("/api/analyses/segments02/segments").json()
    assert d["segments"] and not d["videoStored"]
    assert client.post("/api/analyses/segments02/segments/render").status_code == 404


def test_a_finished_job_queues_all_its_segments(client):
    job_id = _store("segments03")
    n = len(client.get("/api/analyses/segments03/segments").json()["segments"])
    assert seg_jobs.queue_for_job(job_id) == n > 1


def test_quick_edit_is_left_alone_without_a_windows_console(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert console.disable_quick_edit() is False
