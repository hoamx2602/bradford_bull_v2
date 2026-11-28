"""Pass 0 — broadcast structure (doc 01 §4.1): cuts + static-graphic masks.

A second, cheap software decode of the video that runs in a background thread
*alongside* the analytics pass. Every frame is downscaled once by libswscale:

- to 48x27 RGB for TransNetV2 (native fps, on CPU: the model's BatchNorm3d has
  no MPS kernel), and
- on the overlay grid (`overlay_fps`) to a small grayscale thumbnail for the
  static-overlay mask.

TransNetV2 on CPU scored ~150 frames/s on an M4 Pro [ĐO-DA, 26 s clips]. With
the detector on MPS the analytics pass was the slower one, so `wait_for(t)`
rarely blocked [SL: not measured on a full match, nor on a CUDA host where
analytics can outrun a CPU-bound TransNetV2]. Waiting is capped by
`structure_max_wait_seconds`; past it cuts are switched off for the job.

The shot model is loaded on the caller's thread (`StructurePass.create`), before
the worker starts: its constructor changes process-wide torch state, which must
not race with other model loads.

Each part degrades on its own: a missing TransNetV2 install means no cuts, a
crash or stall in the worker is logged and leaves the job running without it.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.config import Settings
from app.pipeline import frames, overlay, shots
from app.pipeline.datatypes import Detection, VideoMeta

log = logging.getLogger("app.pipeline")


class StructurePass:
    """Background pass 0. `create(...).start()`, query `wait_for(t)` /
    `cut_between`, then `join()` and `tag_graphics`."""

    def __init__(self, video_path: Path, meta: VideoMeta, settings: Settings, shot_model=None):
        self.video_path = Path(video_path)
        self.meta = meta
        self.settings = settings
        self.shot_model = shot_model
        self.cuts: list[float] = []
        self.masks = overlay.OverlayMasks()
        self.seconds = 0.0
        self.error: str | None = None
        self._cuts_off = False             # set when waiting for cuts timed out
        self._scored_until = -1.0          # cuts final for t <= this
        self._done = False
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None

    @classmethod
    def create(cls, video_path: Path, meta: VideoMeta, settings: Settings) -> StructurePass:
        """Load the shot model here, on the calling thread (see module docstring)."""
        from app.models_zoo import registry

        model = None
        if settings.shot_detection_enabled:
            if registry.shot_model_available():
                model = registry.get_shot_model()
            else:
                log.warning("structure: transnetv2-pytorch not installed; no shot boundaries")
        return cls(video_path, meta, settings, shot_model=model)

    # ── public ──────────────────────────────────────────────────────────
    @property
    def shot_detection(self) -> bool:
        return self.shot_model is not None

    @property
    def cuts_enabled(self) -> bool:
        return self.shot_detection and not self._cuts_off

    def start(self) -> StructurePass:
        if self.shot_model is None and not self.settings.overlay_mask_enabled:
            self._done = True  # nothing to compute: no thread, no extra decode
            return self
        self._thread = threading.Thread(target=self._run, name="structure-pass", daemon=True)
        self._thread.start()
        return self

    def wait_for(self, t: float) -> None:
        """Block until every cut at or before `t` is known, the pass ended, or
        the wait budget ran out (then cuts are switched off for this job)."""
        if not self.cuts_enabled:
            return
        need = t + self.settings.structure_cut_lookahead_seconds
        deadline = time.monotonic() + self.settings.structure_max_wait_seconds
        with self._cond:
            while not self._done and self._scored_until < need:
                left = deadline - time.monotonic()
                if left <= 0:
                    self._cuts_off = True
                    self._stop.set()  # a stalled worker must not keep decoding
                    self.error = (f"structure pass too slow: no cut decision for t={t:.1f}s "
                                  f"after {self.settings.structure_max_wait_seconds:.0f}s; "
                                  "cuts disabled for this job")
                    log.warning(self.error)
                    return
                self._cond.wait(timeout=min(1.0, left))

    def cut_between(self, t_prev: float | None, t: float) -> bool | None:
        """True/False from the shot list; None when cuts are off (the team
        tracker then falls back to its own scene-change rule)."""
        if not self.cuts_enabled:
            return None
        with self._cond:
            return cut_between(self.cuts, t_prev, t)

    def stop(self) -> None:
        """Ask the worker to stop decoding (the analytics pass failed)."""
        self._stop.set()

    def join(self, timeout: float | None = None) -> StructurePass:
        if self._thread is not None:
            self._thread.join(timeout)
        return self

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def final_cuts(self) -> list[float]:
        """Cuts to use downstream: none if they were switched off mid-job."""
        return list(self.cuts) if self.cuts_enabled else []

    def tag_graphics(self, detections: list[Detection]) -> int:
        """Tag static scorebug / watermark detections context="graphic" (after join)."""
        s = self.settings
        return overlay.tag_graphics(
            detections, self.masks, min_box_frac=s.overlay_min_box_frac,
            static_iou=s.overlay_static_iou, min_static_seconds=s.overlay_min_static_seconds,
            window_s=s.overlay_window_seconds, bucket_px=s.overlay_bucket_px,
            default_dt=1.0 / max(0.1, s.sample_fps),
        )

    def summary(self, duration: float) -> dict:
        cuts = self.final_cuts()
        return {
            "shotDetection": self.cuts_enabled,
            "cuts": len(cuts),
            "meanShotSeconds": round(duration / (len(cuts) + 1), 2) if duration else None,
            "overlayMaskPct": round(100.0 * self.masks.mean_coverage(), 2),
            "passSeconds": round(self.seconds, 1),
            "error": self.error,
        }

    # ── worker ──────────────────────────────────────────────────────────
    def _run(self) -> None:
        t_start = time.time()
        try:
            self._decode_and_score()
        except Exception as exc:  # never fail the job because of pass 0
            log.exception("structure pass failed")
            self.error = str(exc)
        finally:
            self.seconds = time.time() - t_start
            with self._cond:
                self._done = True
                self._cond.notify_all()
            log.info("structure: %d cuts, overlay mask %.1f %% of frame, %.1fs",
                     len(self.cuts), 100 * self.masks.mean_coverage(), self.seconds)

    def _decode_and_score(self) -> None:
        import av

        s = self.settings
        scorer = (shots.TransitionScorer(self.shot_model, batch_windows=s.shot_batch_windows)
                  if self.shot_model is not None else None)
        cutter = shots.CutTracker(s.shot_threshold)
        tw = s.overlay_thumb_width
        th = max(2, round(tw * self.meta.height / self.meta.width)) if self.meta.width else round(tw * 9 / 16)
        step = 1.0 / max(0.1, s.overlay_fps)

        frame_times: list[float] = []
        thumbs: list[np.ndarray] = []
        thumb_times: list[float] = []
        next_thumb = 0.0
        container = av.open(str(self.video_path))
        try:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            clock = frames.PtsClock(frames.nominal_frame_duration(stream), None)  # time base only
            for frame in container.decode(stream):
                if self._stop.is_set():
                    log.info("structure: stopped early")
                    return
                t, _ = clock(*frames.frame_pts_seconds(frame, stream))
                if scorer is not None:
                    frame_times.append(t)
                    if scorer.push(frame.reformat(width=48, height=27, format="rgb24",
                                                  interpolation="BICUBIC").to_ndarray()):
                        self._publish(cutter, scorer, frame_times)
                if s.overlay_mask_enabled and t >= next_thumb - 1e-6:
                    thumbs.append(frame.reformat(width=tw, height=th, format="gray",
                                                 interpolation="AREA").to_ndarray())
                    thumb_times.append(t)
                    next_thumb = (math.floor(t / step + 1e-6) + 1) * step  # no burst after a gap
        finally:
            container.close()

        if scorer is not None:
            scorer.finish()
            self._publish(cutter, scorer, frame_times, final=True)
        if s.overlay_mask_enabled and thumbs:
            self.masks = overlay.build_masks(
                np.stack(thumbs), np.asarray(thumb_times),
                window_s=s.overlay_window_seconds, step_s=s.overlay_step_seconds,
                tol=s.overlay_tol, stable_frac=s.overlay_stable_frac, dilate_px=s.overlay_dilate_px,
                min_window_s=s.overlay_min_window_seconds,
            )

    def _publish(self, cutter: shots.CutTracker, scorer: shots.TransitionScorer,
                 frame_times: list[float], final: bool = False) -> None:
        new_cuts, final_idx = cutter.update(scorer.probs(), frame_times, final=final)
        with self._cond:
            self.cuts.extend(new_cuts)
            if final_idx >= 0:
                self._scored_until = frame_times[final_idx]
            self._cond.notify_all()


def finish_structure(structure: StructurePass | None, detections: list[Detection],
                     duration: float) -> tuple[list[float], int, dict | None]:
    """Join pass 0 (bounded wait), tag broadcast graphics, summarise. Never
    raises: on any error every detection stays "live" and the job carries on."""
    if structure is None:
        return [], 0, None
    try:
        structure.join(structure.settings.structure_join_timeout_seconds)
        if structure.alive:  # hung worker: give up on it, keep the job
            structure.stop()
            structure.error = (structure.error or "") + " worker still running at join; masks skipped"
            log.warning("structure: %s", structure.error)
            return [], 0, structure.summary(duration)
        n_graphic = structure.tag_graphics(detections)
        return structure.final_cuts(), n_graphic, structure.summary(duration)
    except Exception as exc:
        log.warning("structure results ignored: %s", exc)
        for d in detections:
            d.context = "live"
        structure.masks = overlay.OverlayMasks()  # keep the preview timeline consistent
        return [], 0, {"error": str(exc)}


def tag_preview_graphics(structure: StructurePass | None, detections: list[Detection],
                         fps: float) -> int:
    """Tag graphics on the full-fps preview detections that drive the timeline
    of short videos (doc 03 T9). Each preview frame stands for 1/fps seconds, so
    the "static for >= N s" rule stays in seconds. No-op when the pass did not
    finish; never raises (the preview is cosmetic)."""
    if structure is None or structure.alive or not detections:
        return 0
    try:
        for d in detections:
            d.dt = 1.0 / max(0.1, fps)
        return structure.tag_graphics(detections)
    except Exception as exc:
        log.warning("preview graphics not tagged: %s", exc)
        for d in detections:
            d.context = "live"
        return 0


def cut_between(cuts: Sequence[float], t_prev: float | None, t: float) -> bool:
    """True if a cut falls in (t_prev, t] — i.e. sample t starts a new shot."""
    if t_prev is None:
        return False
    i = bisect_right(cuts, t_prev)
    return i < len(cuts) and cuts[i] <= t
