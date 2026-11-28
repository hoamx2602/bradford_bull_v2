"""Pass 0 pieces: static-overlay mask, graphic tagging, cut extraction, sharpness."""
from __future__ import annotations

import numpy as np

from app.pipeline import overlay, sharpness, shots
from app.pipeline.datatypes import Detection
from app.pipeline.structure import cut_between


def _thumbs(n=60, h=90, w=160, seed=0):
    """Moving noise everywhere + a static bordered 'scorebug' at x 10..40, y 70..85."""
    rng = np.random.default_rng(seed)
    th = rng.integers(0, 255, (n, h, w), dtype=np.uint8)
    th[:, 70:86, 10:41] = 40
    th[:, 72:84, 12:39] = 220
    return th, np.arange(n) * 0.5


def _masks():
    th, times = _thumbs()
    return overlay.build_masks(th, times, window_s=120, step_s=10, tol=10,
                               stable_frac=0.9, dilate_px=2, min_window_s=10)


def _det(t, xyxy, frame=(1600, 900), dt=0.5):
    d = Detection(t=t, class_id=0, raw_name="topnotch_home", brand_key="topnotch",
                  brand_name="Top Notch", conf=0.5, xyxy=xyxy, track_id=1,
                  frame_w=frame[0], frame_h=frame[1])
    d.dt = dt
    return d


_TAG = dict(min_box_frac=0.5, static_iou=0.7, min_static_seconds=1.0, window_s=120,
            bucket_px=8, default_dt=0.5)


def test_mask_covers_static_graphic_only():
    m = _masks().at(5.0)
    assert m[70:86, 10:41].mean() > 0.5
    assert m[:60].mean() < 0.01  # moving content is never stable


def test_static_in_mask_detection_is_tagged_graphic():
    masks = _masks()
    bug = [_det(t, (110, 715, 390, 845)) for t in (1.0, 1.5, 2.0, 2.5)]   # on the scorebug
    shirt = [_det(t, (800 + 40 * i, 300, 860 + 40 * i, 340)) for i, t in enumerate((1.0, 1.5, 2.0))]
    n = overlay.tag_graphics(bug + shirt, masks, **_TAG)
    assert n == 4
    assert all(d.context == "graphic" for d in bug)
    assert all(d.context == "live" for d in shirt)


def test_in_mask_but_not_static_stays_live():
    masks = _masks()
    once = [_det(1.0, (110, 715, 390, 845))]  # 0.5 s: could be a passing player
    assert overlay.tag_graphics(once, masks, **_TAG) == 0


def test_static_rule_is_the_same_at_2_and_30_fps():
    # 1.2 s of scorebug detections: static at both rates (counted in seconds).
    masks = _masks()
    at2 = [_det(1.0 + k * 0.5, (110, 715, 390, 845), dt=0.5) for k in range(3)]
    at30 = [_det(1.0 + k / 30, (110, 715, 390, 845), dt=1 / 30) for k in range(36)]
    assert overlay.tag_graphics(at2, masks, **_TAG) == 3
    assert overlay.tag_graphics(at30, masks, **_TAG) == 36
    # 0.5 s only: not static at either rate
    short2 = [_det(1.0, (110, 715, 390, 845), dt=0.5)]
    short30 = [_det(1.0 + k / 30, (110, 715, 390, 845), dt=1 / 30) for k in range(15)]
    assert overlay.tag_graphics(short2, masks, **_TAG) == 0
    assert overlay.tag_graphics(short30, masks, **_TAG) == 0


def test_short_video_gets_no_mask():
    th, times = _thumbs(n=10)
    assert overlay.build_masks(th, times, window_s=120, step_s=10, tol=10,
                               stable_frac=0.9, dilate_px=2, min_window_s=10).at(1.0) is None


def test_cut_tracker_streams_like_offline():
    rng = np.random.default_rng(1)
    probs = rng.uniform(0, 0.1, 400)
    probs[[50, 51, 52, 200, 330]] = [0.4, 0.9, 0.6, 0.95, 0.35]
    times = np.arange(400) / 25
    offline = shots.cuts_from_probs(probs, times, 0.3)
    assert offline == [round(times[52], 4), round(times[201], 4), round(times[331], 4)]
    tracker, streamed = shots.CutTracker(0.3), []
    for end in (51, 120, 260, 400):  # chunk boundary inside the first run
        new, _ = tracker.update(probs[:end], times, final=end == 400)
        streamed += new
    assert streamed == offline


def test_cut_between_is_half_open():
    cuts = [1.0, 5.0]
    assert cut_between(cuts, 0.5, 1.0)
    assert not cut_between(cuts, 1.0, 1.5)
    assert not cut_between(cuts, None, 1.0)


def test_sharpness_drops_with_blur():
    import cv2

    rng = np.random.default_rng(2)
    img = (rng.random((200, 300)) > 0.5).astype(np.uint8) * 255
    frame = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    sharp_d, blur_d = _det(0, (50, 50, 150, 100)), _det(0, (50, 50, 150, 100))
    sharpness.annotate([sharp_d], frame)
    sharpness.annotate([blur_d], cv2.GaussianBlur(frame, (15, 15), 5))
    assert sharp_d.f_sharp > 5 * blur_d.f_sharp


# ── StructurePass end to end on a tiny synthetic video (fake shot model) ──

def _two_shot_video(path, fps=25, n_each=60):
    from fractions import Fraction

    import av

    tb = Fraction(1, fps)
    rng = np.random.default_rng(3)
    with av.open(str(path), "w") as out:
        st = out.add_stream("mpeg4", rate=fps)
        st.width, st.height, st.pix_fmt = 96, 54, "yuv420p"
        for i in range(2 * n_each):
            base = 30 if i < n_each else 220          # hard cut at frame n_each
            img = np.clip(base + rng.integers(-10, 10, (54, 96, 3)), 0, 255).astype(np.uint8)
            fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            fr.pts, fr.time_base = i, tb
            for pkt in st.encode(fr):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return path


class _FakeShotModel:
    """Marks the last frame before a large brightness jump, like TransNetV2."""

    device = "cpu"

    def predict_raw(self, batch):
        import torch

        m = batch.float().mean(dim=(2, 3, 4))                      # [B, T]
        nxt = torch.cat([m[:, 1:], m[:, -1:]], dim=1)
        single = ((nxt - m).abs() > 60).float().unsqueeze(-1)    # [B, T, 1]
        return single, single


def _run_pass(tmp_path, monkeypatch, available):
    from app.config import get_settings
    from app.models_zoo import registry
    from app.pipeline import ingest
    from app.pipeline.structure import StructurePass

    monkeypatch.setattr(registry, "shot_model_available", lambda: available)
    monkeypatch.setattr(registry, "get_shot_model", lambda: _FakeShotModel())
    path = _two_shot_video(tmp_path / "two_shots.mp4")
    return StructurePass.create(path, ingest.probe(path), get_settings()).start()


def test_structure_pass_finds_the_cut(tmp_path, monkeypatch):
    sp = _run_pass(tmp_path, monkeypatch, available=True)
    sp.wait_for(1.0)
    sp.join()
    assert sp.shot_detection and sp.error is None
    assert sp.cuts == [2.4]                        # first frame of shot 2 = 60 / 25
    assert sp.cut_between(2.0, 2.5) and not sp.cut_between(2.5, 3.0)


def test_structure_pass_without_model_never_blocks(tmp_path, monkeypatch):
    import threading

    sp = _run_pass(tmp_path, monkeypatch, available=False)
    waiter = threading.Thread(target=sp.wait_for, args=(1e9,))
    waiter.start()
    waiter.join(timeout=10)
    assert not waiter.is_alive()
    assert sp.join().cuts == [] and not sp.shot_detection


class _SlowShotModel(_FakeShotModel):
    def predict_raw(self, batch):
        import time

        time.sleep(0.5)
        return super().predict_raw(batch)


def test_wait_for_gives_up_and_switches_cuts_off(tmp_path):
    from app.config import get_settings
    from app.pipeline import ingest
    from app.pipeline.structure import StructurePass

    path = _two_shot_video(tmp_path / "slow.mp4")
    settings = get_settings().model_copy(update={"structure_max_wait_seconds": 0.2,
                                                 "overlay_mask_enabled": False})
    sp = StructurePass(path, ingest.probe(path), settings, shot_model=_SlowShotModel()).start()
    sp.wait_for(4.0)
    assert not sp.cuts_enabled and "too slow" in sp.error
    assert sp.cut_between(2.0, 2.5) is None     # team tracker falls back to its own rule
    sp.join()
    assert sp.final_cuts() == [] and sp.summary(4.8)["cuts"] == 0


class _HungShotModel(_FakeShotModel):
    def predict_raw(self, batch):
        import time

        time.sleep(3)                     # stands for a decoder / model that never returns
        return super().predict_raw(batch)


def test_hung_worker_does_not_hang_the_job(tmp_path):
    import time

    from app.config import get_settings
    from app.pipeline import ingest
    from app.pipeline.structure import StructurePass, finish_structure

    path = _two_shot_video(tmp_path / "hung.mp4")
    settings = get_settings().model_copy(update={"structure_max_wait_seconds": 0.1,
                                                 "structure_join_timeout_seconds": 0.2,
                                                 "overlay_mask_enabled": False})
    sp = StructurePass(path, ingest.probe(path), settings, shot_model=_HungShotModel()).start()
    t0 = time.monotonic()
    sp.wait_for(4.0)
    d = _det(1.0, (0, 0, 10, 10))
    cuts, n, summary = finish_structure(sp, [d], 4.8)
    assert time.monotonic() - t0 < 2.0
    assert cuts == [] and n == 0 and "masks skipped" in summary["error"] and d.context == "live"


def test_finish_structure_tags_team_dropped_detections_too():
    from app.pipeline.structure import finish_structure

    from app.config import get_settings

    class _Stub:
        settings, alive = get_settings(), False

        def join(self, timeout=None):
            return self

        def tag_graphics(self, dets):
            for d in dets:
                d.context = "graphic"
            return len(dets)

        def final_cuts(self):
            return [1.0]

        def summary(self, duration):
            return {"cuts": 1}

    kept, dropped = _det(1.0, (0, 0, 10, 10)), _det(1.0, (0, 0, 10, 10))
    dropped.on_target_team = False
    cuts, n, summary = finish_structure(_Stub(), [kept, dropped], 4.0)
    assert (cuts, n, summary) == ([1.0], 2, {"cuts": 1})
    assert dropped.context == "graphic"


def test_finish_structure_never_raises():
    from app.pipeline.structure import finish_structure

    from app.config import get_settings

    class _Broken:
        settings, alive = get_settings(), False

        def join(self, timeout=None):
            raise RuntimeError("decoder died")

    d = _det(1.0, (0, 0, 10, 10))
    d.context = "graphic"
    broken = _Broken()
    cuts, n, summary = finish_structure(broken, [d], 4.0)
    assert cuts == [] and n == 0 and "decoder died" in summary["error"] and d.context == "live"
    # masks are dropped, so the preview timeline is not tagged either (doc 03 T9)
    assert broken.masks.mean_coverage() == 0.0


def test_transition_scorer_matches_upstream_windowing():
    import pytest
    torch = pytest.importorskip("torch")
    upstream = pytest.importorskip("transnetv2_pytorch.transnetv2_pytorch")

    class _IndexModel:
        """Output depends on each frame's content (its index), so any window or
        padding mistake shows up as a different value at that position."""

        device = "cpu"
        _input_size = (27, 48, 3)

        def predict_raw(self, batch):
            v = batch[..., 0, 0, 0].float() / 255.0          # [B, T]
            return v.unsqueeze(-1), v.unsqueeze(-1)

    for n in (1, 24, 49, 50, 51, 137):
        frames = np.zeros((n, 27, 48, 3), np.uint8)
        frames[:, 0, 0, 0] = (np.arange(n) * 7 + 3) % 256
        want, _ = upstream.TransNetV2.predict_frames(_IndexModel(), torch.from_numpy(frames), quiet=True)
        sc = shots.TransitionScorer(_IndexModel(), batch_windows=3)
        for f in frames:
            sc.push(f)
        got = sc.finish()
        assert len(got) == n
        assert np.allclose(got, want.numpy().reshape(-1)), n


def test_body_zone_remove_ignores_detections_never_added():
    from app.pipeline.bodyzones import BodyZoneAccumulator

    acc = BodyZoneAccumulator()
    d = _det(1.0, (0, 0, 10, 10))
    d.visibility = 0.3
    acc.remove([d])                      # pose off: nothing was added
    assert acc.total == 0.0 and acc.attributed == 0.0
