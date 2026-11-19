"""Annotated preview video.

Goal: a preview that looks like the *original* uploaded video — full frame rate,
boxes glued to the logos on every frame. Like the reference YOLO notebook
(`model.predict(source=video, save=True, stream=True)`), we run detection on
EVERY frame for the preview, rather than sampling. That's what makes it smooth.

This is deliberately separate from the analytics pass (which samples at
SAMPLE_FPS for cheap EMV/exposure): the preview is capped at `max_frames` so a
long match doesn't trigger full-fps inference over hours of footage. Detection
here can run at a smaller `detect_imgsz` for speed since boxes don't need 1280px
precision.

'avc1' (H.264) is browser-friendly; falls back to mp4v if a build lacks it.
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from app.config import display_name
from app.pipeline.colors import brand_bgr
from app.pipeline.datatypes import Detection

log = logging.getLogger("app.pipeline")

# detect_fn(frame, t, imgsz) -> detections in that frame
DetectFn = Callable[[object, float, int], list[Detection]]


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (aa + ab - inter + 1e-9)


def _shift(box, dx: float, dy: float):
    x1, y1, x2, y2 = box
    return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


def _center(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class _PreviewStabilizer:
    """Temporal smoother for the full-fps preview.

    The preview detects per frame, so RF-DETR's low-confidence boxes blink on/off
    and occasionally flip brand between frames. This tracks boxes across frames
    and:
      * votes each box's brand over its life (stops label flipping),
      * holds ("coasts") a box for `coast` frames after its detection drops
        (stops blinking), and
      * waits `min_hits` frames before drawing a new box (suppresses 1-frame
        false positives).

    A coasted box MOVES with the content under it. It used to stay frozen
    where the logo was last seen, which on 1080p close-ups left a third of all
    drawn boxes standing still while the player ran on, and a tenth of them as
    ghosts next to the logo's fresh box (IoU with a fast, small box drops
    under the match threshold within a frame or two). Motion comes from
    Lucas-Kanade flow inside the box when the frame is given (without a frame,
    or without trackable texture, the box stays put); matching is against
    that predicted box.
    Backend-agnostic: operates on the Detection list, so YOLO and RF-DETR
    previews both get the same smoothing.
    """

    def __init__(self, iou_thr: float = 0.3, coast: int = 4, min_hits: int = 2,
                 smooth: float = 0.5, reach: float = 0.6):
        self.iou_thr = iou_thr
        self.coast = coast
        self.min_hits = min_hits
        self.smooth = smooth   # weight of the prediction when a detection arrives
        self.reach = reach     # centre-distance match radius, x the box's longer side
        self._tracks: list[dict] = []
        self._next_id = 1
        self._prev_gray = None

    def _flow(self, gray, box) -> tuple[float, float] | None:
        """Median LK displacement of corner points inside `box`, or None."""
        prev = self._prev_gray
        if prev is None or gray is None or prev.shape != gray.shape:
            return None
        H, W = gray.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return None
        pts = cv2.goodFeaturesToTrack(prev[y1:y2, x1:x2], maxCorners=25,
                                      qualityLevel=0.01, minDistance=2)
        if pts is None or len(pts) < 3:
            return None
        pts = pts + np.array([[x1, y1]], dtype=np.float32)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None,
                                             winSize=(15, 15), maxLevel=3)
        if nxt is None:
            return None
        ok = st.ravel() == 1
        if ok.sum() < 3:
            return None
        d = (nxt[ok] - pts[ok]).reshape(-1, 2)
        return float(np.median(d[:, 0])), float(np.median(d[:, 1]))

    def _predict(self, tr: dict, gray) -> tuple:
        # Measured on 1080p highlights: after 4 missed frames flow is off by
        # ~0.04 logo-widths, a frozen box by ~0.3. Constant velocity was no
        # better than frozen, so without usable flow the box simply stays.
        f = self._flow(gray, tr["box"])
        return _shift(tr["box"], *f) if f is not None else tr["box"]

    def _score(self, det: Detection, tr: dict, pred) -> float:
        """> 0 when `det` can continue track `tr`, predicted at `pred`."""
        iou = _iou(det.xyxy, pred)
        if iou >= self.iou_thr:
            return 1.0 + iou
        # Distance matching only within a brand: sponsors sit a few pixels
        # apart on one shirt, and a box must not hop to its neighbour.
        if tr["votes"].most_common(1)[0][0] != det.brand_key:
            return 0.0
        (dx, dy), (px, py) = _center(det.xyxy), _center(pred)
        limit = self.reach * max(pred[2] - pred[0], pred[3] - pred[1], 1.0)
        dist = float(np.hypot(dx - px, dy - py))
        return 1.0 - dist / limit if dist < limit else 0.0

    def step(self, dets: list[Detection], t: float, frame=None) -> list[Detection]:
        gray = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if frame is not None and frame.ndim == 3 else frame)
        preds = [self._predict(tr, gray) for tr in self._tracks]

        # Greedy match on the predicted boxes, best continuation first.
        pairs = []
        for di, d in enumerate(dets):
            for ti in range(len(self._tracks)):
                sc = self._score(d, self._tracks[ti], preds[ti])
                if sc > 0:
                    pairs.append((sc, di, ti))
        pairs.sort(reverse=True)
        md: set[int] = set()
        mt: set[int] = set()
        for _, di, ti in pairs:
            if di in md or ti in mt:
                continue
            d, tr, pr = dets[di], self._tracks[ti], preds[ti]
            a = self.smooth
            box = tuple(a * p + (1 - a) * q for p, q in zip(pr, d.xyxy))
            tr["box"] = box
            tr["missed"] = 0
            tr["hits"] += 1
            tr["votes"][d.brand_key] += 1
            tr["last"] = d
            md.add(di)
            mt.add(ti)
        # Unmatched tracks coast along their prediction until the window closes,
        # or until a fresh box of the same brand covers them (a duplicate).
        fresh = [self._tracks[ti] for ti in mt]
        survivors = []
        for ti, tr in enumerate(self._tracks):
            if ti not in mt:
                tr["missed"] += 1
                tr["box"] = preds[ti]
                brand = tr["votes"].most_common(1)[0][0]
                dup = any(f["votes"].most_common(1)[0][0] == brand
                          and _iou(f["box"], tr["box"]) > 0.2 for f in fresh)
                if tr["missed"] > self.coast or dup:
                    continue
            survivors.append(tr)
        self._tracks = survivors
        # New tracks for unmatched detections.
        for di, d in enumerate(dets):
            if di not in md:
                self._tracks.append({"id": self._next_id, "box": d.xyxy, "missed": 0,
                                     "hits": 1, "votes": Counter({d.brand_key: 1}),
                                     "last": d})
                self._next_id += 1
        self._prev_gray = gray
        # Emit confirmed tracks (incl. coasted ones) with the voted brand.
        out: list[Detection] = []
        for tr in self._tracks:
            if tr["hits"] < self.min_hits:
                continue
            brand = tr["votes"].most_common(1)[0][0]
            out.append(replace(tr["last"], t=t, xyxy=tuple(float(v) for v in tr["box"]),
                               brand_key=brand, brand_name=display_name(brand),
                               track_id=tr["id"]))
        return out


def _open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter | None:
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            if codec != "avc1":
                log.warning("preview: H.264 unavailable, using %s (may not play in all browsers)", codec)
            return writer
    log.error("preview: no usable video codec; preview skipped")
    return None


def _draw(img, dets: list[Detection], scale: float) -> None:
    for d in dets:
        x1, y1, x2, y2 = (int(v * scale) for v in d.xyxy)
        color = brand_bgr(d.brand_key)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{d.brand_name} {d.conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def render_preview(
    video_path: Path,
    fps: float,
    width: int,
    height: int,
    detect_fn: DetectFn,
    out_path: Path,
    *,
    max_width: int,
    max_frames: int,
    detect_imgsz: int,
    stabilize: bool = False,
    coast: int = 4,
    min_hits: int = 2,
) -> tuple[Path | None, list[Detection]]:
    """Detect + draw on every frame at native fps. Returns (path, all detections).

    The returned detections (with timestamps) drive the per-brand timeline so it
    matches the boxes exactly. When `stabilize` is set, boxes are temporally
    smoothed (tracked + brand-voted + coasted) so they don't flicker.
    """
    if fps <= 0 or width <= 0 or height <= 0:
        return None, []

    stab = _PreviewStabilizer(coast=coast, min_hits=min_hits) if stabilize else None

    scale = min(1.0, max_width / width)
    ow, oh = int(round(width * scale)), int(round(height * scale))
    ow -= ow % 2  # H.264 wants even dimensions
    oh -= oh % 2
    size = (max(2, ow), max(2, oh))

    writer = _open_writer(out_path, max(1.0, fps), size)
    if writer is None:
        return None, []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        writer.release()
        return None, []

    all_dets: list[Detection] = []
    written = 0
    try:
        i = 0
        while written < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            i += 1

            dets = detect_fn(frame, t, detect_imgsz)
            if stab is not None:
                dets = stab.step(dets, t, frame)
            all_dets.extend(dets)

            img = cv2.resize(frame, size) if scale != 1.0 else frame
            _draw(img, dets, scale)
            writer.write(img)
            written += 1
    finally:
        cap.release()
        writer.release()

    if written == 0:
        out_path.unlink(missing_ok=True)
        return None, []
    return out_path, all_dets
