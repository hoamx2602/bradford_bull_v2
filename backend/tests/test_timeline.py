"""Doc 03 T9: the player timeline shows kit exposure only."""
from __future__ import annotations

from app.pipeline.datatypes import Detection
from app.pipeline.timeline import build_detection_timeline


def _det(t, brand, context="live"):
    d = Detection(t=t, class_id=0, raw_name=brand, brand_key=brand, brand_name=brand.title(),
                  conf=0.9, xyxy=(0, 0, 10, 10), track_id=-1, frame_w=100, frame_h=100)
    d.context = context
    return d


def test_graphic_detections_never_become_timeline_bars():
    dets = [_det(0.0, "top_notch"), _det(0.5, "top_notch")]
    dets += [_det(t / 2, "top_notch", "graphic") for t in range(2, 20)]  # scorebug 1-10 s
    tl = build_detection_timeline(dets, fps=2.0)
    (tn,) = tl
    assert tn["intervals"] == [{"start": 0.0, "end": 1.0}]


def test_only_graphic_brand_is_absent():
    tl = build_detection_timeline([_det(1.0, "aon", "graphic")], fps=2.0)
    assert tl == []


class _StubStructure:
    def __init__(self, alive=False, boom=False):
        self.alive, self.boom, self.seen_dt = alive, boom, []

    def tag_graphics(self, dets):
        if self.boom:
            for d in dets:
                d.context = "graphic"
            raise RuntimeError("mask gone")
        self.seen_dt = [d.dt for d in dets]
        for d in dets:
            d.context = "graphic"
        return len(dets)


def test_preview_detections_are_tagged_with_frame_duration():
    from app.pipeline.structure import tag_preview_graphics

    dets = [_det(i / 30, "top_notch") for i in range(3)]
    s = _StubStructure()
    assert tag_preview_graphics(s, dets, fps=30.0) == 3
    assert s.seen_dt == [1 / 30] * 3  # seconds per preview frame, not 1/sample_fps
    assert build_detection_timeline(dets, fps=30.0) == []


def test_preview_tagging_is_a_safe_no_op():
    from app.pipeline.structure import tag_preview_graphics

    dets = [_det(0.0, "aon")]
    assert tag_preview_graphics(None, dets, 30.0) == 0
    assert tag_preview_graphics(_StubStructure(alive=True), dets, 30.0) == 0  # hung worker
    assert tag_preview_graphics(_StubStructure(boom=True), dets, 30.0) == 0
    assert dets[0].context == "live"  # an error leaves the bars as they were
