"""Stage 3 — legacy YOLO logo-detector backend.

`YoloBackend` wraps ultralytics `.track()/.predict()` and returns `RawBox` rows
(class id, confidence, xyxy, track id); `detect_track._YoloBackend` turns them
into `Detection`s. Used only with LOGO_BACKEND=yolo. The production RF-DETR path
is `registry.get_rfdetr_logo_model` + `detect_track._RFDETRBackend`.
"""
from __future__ import annotations

import logging
from typing import NamedTuple

log = logging.getLogger("app.models")


class RawBox(NamedTuple):
    cls_id: int
    conf: float
    xyxy: tuple[float, float, float, float]
    track_id: int


class LogoBackend:
    """Common surface used by `LogoDetector`."""

    names: dict[int, str]

    def track(self, frame) -> list[RawBox]:
        """Detect + track in one BGR frame (track ids persist across calls)."""
        raise NotImplementedError

    def detect(self, frame, imgsz: int | None = None) -> list[RawBox]:
        """Plain per-frame detection (no tracker); track_id is -1."""
        raise NotImplementedError

    def reset(self) -> None:
        """Drop tracker state so a new video starts fresh."""


# ── YOLO (ultralytics) ────────────────────────────────────────────────────
class YoloBackend(LogoBackend):
    def __init__(self, settings, device: str):
        from ultralytics import YOLO

        self.settings = settings
        self.device = device
        path = settings.resolved_model_path()
        log.info("loading logo model (yolo): %s", path)
        self.model = YOLO(path)
        self.names = self.model.names  # {class_id: raw_name}

    def track(self, frame) -> list[RawBox]:
        s = self.settings
        results = self.model.track(
            frame,
            persist=True,
            tracker=s.tracker,
            imgsz=s.imgsz,
            conf=s.conf,
            iou=s.iou,
            device=self.device,
            verbose=False,
        )
        return self._boxes(results, with_id=True)

    def detect(self, frame, imgsz: int | None = None) -> list[RawBox]:
        s = self.settings
        results = self.model.predict(
            frame,
            imgsz=imgsz or s.imgsz,
            conf=s.conf,
            iou=s.iou,
            device=self.device,
            verbose=False,
        )
        return self._boxes(results, with_id=False)

    @staticmethod
    def _boxes(results, with_id: bool) -> list[RawBox]:
        out: list[RawBox] = []
        if not results:
            return out
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or boxes.shape[0] == 0:
            return out
        ids = boxes.id if with_id else None
        for i in range(boxes.shape[0]):
            cls_id = int(boxes.cls[i].item())
            xyxy = tuple(float(v) for v in boxes.xyxy[i].tolist())
            track_id = int(ids[i].item()) if ids is not None else -1
            out.append(RawBox(cls_id, float(boxes.conf[i].item()), xyxy, track_id))  # type: ignore[arg-type]
        return out


def load_logo_backend(settings, device: str) -> LogoBackend:
    """The YOLO backend. RF-DETR is loaded by `registry.get_rfdetr_logo_model`
    and wrapped in `detect_track._RFDETRBackend` (one loader per model)."""
    backend = (settings.logo_backend or "").lower()
    if backend != "yolo":
        raise ValueError(f"load_logo_backend serves LOGO_BACKEND=yolo only, got {backend!r}")
    log.warning("LOGO_BACKEND=yolo: legacy YOLO26 weights, not validated on the match split (doc 02 W9)")
    return YoloBackend(settings, device)
