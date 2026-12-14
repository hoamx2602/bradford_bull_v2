"""Segment clips of an analysis (design/18): which ones it has, where they are
stored, and how one is rendered. Shared by the API and the job queue.
"""
from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Analysis, Job
from app.jobs.segment_queue import BACKGROUND, SegmentQueue, SegmentTask
from app.pipeline.segments import build_segments
from app.storage import get_storage

log = logging.getLogger("app.jobs")

_queue: SegmentQueue | None = None


def get_segment_queue() -> SegmentQueue:
    """Process-wide singleton: one rendering thread."""
    from app.jobs import get_queue

    global _queue
    if _queue is None:
        _queue = SegmentQueue(render_segment, busy=lambda: get_queue().busy)
    return _queue


def segments_of(a: Analysis) -> list[dict]:
    s = get_settings()
    cuts = ((a.result_json or {}).get("structure") or {}).get("cutTimes") or []
    return build_segments(a.facts_json or [], a.video_duration_seconds or 0.0, cuts,
                          lo=s.scene_min_seconds, hi=s.scene_max_seconds,
                          min_side=s.scene_min_logo_height_pct / 100.0)


def source_video(session: Session, analysis_id: str) -> Path | None:
    """The kept upload of an analysis, if it is still there."""
    job = session.scalars(select(Job).where(Job.analysis_id == analysis_id)).first()
    src = get_storage().local_path(job.storage_key) if job is not None else None
    return src if src is not None and src.is_file() else None


def clip_path(analysis_id: str, segment_id: str) -> Path:
    return get_storage().local_path(f"clips/{analysis_id}/segment_{segment_id}.mp4")


def task_of(analysis_id: str, src: Path, seg: dict) -> SegmentTask:
    return SegmentTask(analysis_id, src, seg["start"], seg["end"], clip_path(analysis_id, seg["id"]))


def queue_for_job(job_id: str) -> int:
    """Queue every segment of the analysis a finished job produced."""
    from app.db.base import session_scope

    with session_scope() as s:
        job = s.get(Job, job_id)
        a = s.get(Analysis, job.analysis_id) if job is not None and job.analysis_id else None
        src = source_video(s, a.id) if a is not None else None
        if src is None:
            return 0
        tasks = [task_of(a.id, src, seg) for seg in segments_of(a)]
    n = get_segment_queue().add(tasks, BACKGROUND)
    log.info("job %s: %d segment clips queued", job_id, n)
    return n


def render_segment(task: SegmentTask) -> bool:
    """Cut the piece from the upload, detect, draw on every frame, add the sound."""
    from app.pipeline import clips, ingest
    from app.pipeline.annotate import render_preview
    from app.pipeline.av import mux_audio
    from app.pipeline.detect_track import LogoDetector

    s = get_settings()
    raw, boxed, final = (task.out.with_name(f".{task.out.stem}.{part}.mp4") for part in ("raw", "boxed", "final"))
    try:
        for leftover in (raw, boxed, final):
            leftover.unlink(missing_ok=True)
        if clips.cut_clip(task.src, task.start, task.end, raw, max_width=s.segment_width) is None:
            return False
        meta = ingest.probe(raw)
        path, _ = render_preview(
            raw, meta.fps, meta.width, meta.height, LogoDetector().detect_boxes, boxed,
            max_width=s.segment_width, max_frames=10 ** 9, detect_imgsz=s.preview_imgsz,
            stabilize=s.preview_stabilize, coast=s.preview_stab_coast, min_hits=s.preview_stab_min_hits,
            detect_every=max(1, round(meta.fps / s.segment_detect_fps)))
        if path is None:
            return False
        mux_audio(path, raw, final, compress=True).replace(task.out)     # atomic: a half-written clip is never served
        return True
    finally:
        for leftover in (raw, boxed, final):
            leftover.unlink(missing_ok=True)
