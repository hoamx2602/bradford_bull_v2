"""Doc 04 §8: why the team filter kept or dropped each logo, and one pose pass per frame."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.pipeline.teamid.classifier import OTHER, TARGET, UNKNOWN
from app.pipeline.teamid.tracker import TeamTracker
from test_teamid import _det, _person


def _tracker(keep_unknown, keep_unassigned):
    tr = object.__new__(TeamTracker)
    tr.settings = SimpleNamespace(team_keep_unknown=keep_unknown, team_keep_unassigned=keep_unassigned,
                                  team_min_votes=2)
    return tr


def _states(tr):
    dets = {"target": _det(150, 150), "other": _det(450, 150), "unknown": _det(750, 150),
            "low_mass": _det(1050, 150), "unassigned": _det(1500, 900)}
    persons = [_person(100, 100, 200, 250, team=TARGET, mass=5), _person(400, 100, 500, 250, team=OTHER, mass=5),
               _person(700, 100, 800, 250, team=UNKNOWN, mass=5), _person(1000, 100, 1100, 250, team=TARGET, mass=1)]
    tr.annotate(list(dets.values()), persons)
    return {k: (d.team_state, d.on_target_team) for k, d in dets.items()}


def test_state_is_recorded_and_policy_only_decides_unknown_and_unassigned():
    drop = _states(_tracker(False, False))
    keep = _states(_tracker(True, True))
    assert drop == {"target": ("target", True), "other": ("other", False), "unknown": ("unknown", False),
                    "low_mass": ("unknown", False), "unassigned": ("unassigned", False)}
    assert keep == {"target": ("target", True), "other": ("other", False), "unknown": ("unknown", True),
                    "low_mass": ("unknown", True), "unassigned": ("unassigned", True)}


def test_team_summary_counts_by_reason(monkeypatch):
    from app.pipeline.teamid import tracker as T

    monkeypatch.setattr(T, "get_settings", lambda: SimpleNamespace(team_keep_unknown=True, team_keep_unassigned=False))
    a, b, c = _det(1, 1), _det(2, 2), _det(3, 3)
    a.team_state, b.team_state, c.team_state = "target", "unknown", "unassigned"
    s = T.team_summary([a, b], [c])
    assert (s["kept"], s["dropped"], s["dropRate"]) == (2, 1, 0.333)
    assert s["policy"] == {"keepUnknown": True, "keepUnassigned": False}
    assert s["byState"] == {"target": {"kept": 1, "dropped": 0}, "unknown": {"kept": 1, "dropped": 0},
                            "unassigned": {"kept": 0, "dropped": 1}}


def test_pose_result_is_reused_only_for_same_frame_and_settings():
    tr = object.__new__(TeamTracker)
    frame, other = np.zeros((4, 4, 3)), np.zeros((4, 4, 3))   # equal content, different frames
    tr.last_pose = (frame, 960, 0.35, "RAW")
    assert tr.pose_result(frame, 960, 0.35) == "RAW"
    assert tr.pose_result(other, 960, 0.35) is None
    assert tr.pose_result(frame, 640, 0.35) is None
    assert tr.pose_result(frame, 960, 0.25) is None


def test_pose_estimator_uses_given_result_without_running_the_model():
    from app.pipeline.pose import PoseEstimator

    class NoModel:
        def predict(self, *a, **k):
            raise AssertionError("pose model must not run twice")

    kp = np.zeros((1, 17, 3))
    kp[0, 5] = (10, 20, 0.9)
    raw = SimpleNamespace(boxes=SimpleNamespace(shape=(1, 4), xyxy=np.array([[0.0, 0.0, 50.0, 100.0]])),
                          keypoints=SimpleNamespace(data=kp))
    pe = object.__new__(PoseEstimator)
    pe.model = NoModel()
    persons = pe.infer(np.zeros((4, 4, 3)), result=raw)
    assert len(persons) == 1 and persons[0].xyxy == (0.0, 0.0, 50.0, 100.0)
    assert persons[0].keypoints[5] == (10.0, 20.0, 0.9)


def test_bootstrap_detects_people_with_an_instance_that_never_tracks(monkeypatch, tmp_path):
    """A shared person model carried the previous video's BoT-SORT into the next
    video's bootstrap (ultralytics keeps tracker callbacks on the model object)."""
    import cv2

    from app.models_zoo import registry
    from app.pipeline.teamid import bootstrap

    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for _ in range(3):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()

    calls = []

    class Detector:
        def predict(self, frame, **kw):
            calls.append(frame.shape)
            return []

    def tracking_instance():
        raise AssertionError("bootstrap must not use the tracking instance")

    monkeypatch.setattr(registry, "get_person_model", tracking_instance)
    monkeypatch.setattr(registry, "get_person_detector", lambda: Detector())
    assert bootstrap._collect_crops(video, 3, "cpu") == ([], [])
    assert calls  # it did run detection on the frames

    from app.pipeline.teamid import refbuild   # the UI's manual-refs path, same rule

    calls.clear()
    monkeypatch.setattr(refbuild.registry, "device", lambda: "cpu")
    refbuild.extract_for_labeling(video, "home", n_frames=3)
    assert calls


def test_person_detector_and_tracking_model_are_separate_objects(monkeypatch):
    import sys
    import types

    from app.models_zoo import registry

    fake = types.ModuleType("ultralytics")
    fake.YOLO = lambda path: object()
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    monkeypatch.setattr(registry, "resolve_weights", lambda p: p)
    registry.get_person_model.cache_clear()
    registry.get_person_detector.cache_clear()
    try:
        assert registry.get_person_detector() is not registry.get_person_model()
        assert registry.get_person_detector() is registry.get_person_detector()   # still cached
    finally:
        registry.get_person_model.cache_clear()
        registry.get_person_detector.cache_clear()
