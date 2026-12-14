"""Logo segment endpoints (design/18): list the pieces of a video that contain
logos, play or download the stored clip with detection boxes, and queue clips.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.db.base import get_session
from app.db.models import Analysis
from app.db.repository import AnalysisRepository
from app.jobs.segment_queue import BACKGROUND, OPENED
from app.jobs.segments import clip_path, get_segment_queue, segments_of, source_video, task_of
from app.pipeline import clips
from app.storage import get_storage

router = APIRouter(prefix="/api/analyses/{analysis_id}/segments", tags=["segments"])


def _analysis(session: Session, analysis_id: str) -> Analysis:
    a = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return a


def _segment(a: Analysis, segment_id: str) -> dict:
    """Only ids of this analysis' own segments pass, so an id never becomes a path."""
    seg = next((x for x in segments_of(a) if x["id"] == segment_id), None)
    if seg is None:
        raise HTTPException(status_code=404, detail="Segment not found")
    return seg


def _source(session: Session, analysis_id: str) -> Path:
    src = source_video(session, analysis_id)
    if src is None:
        raise HTTPException(status_code=404, detail="The uploaded video is no longer stored")
    return src


@router.get("")
def list_segments(analysis_id: str, session: Session = Depends(get_session)) -> dict:
    a = _analysis(session, analysis_id)
    queue = get_segment_queue()
    segs = [{**x, "status": queue.status(clip_path(a.id, x["id"]))} for x in segments_of(a)]
    return {
        "videoStored": source_video(session, a.id) is not None,
        "hasFacts": bool(a.facts_json),
        "stored": sum(x["status"] == "stored" for x in segs),
        "pending": sum(x["status"] in ("queued", "rendering") for x in segs),
        "segments": segs,
    }


@router.post("/render")
def render_all(analysis_id: str, session: Session = Depends(get_session)) -> dict:
    """Queue every clip that is not stored yet."""
    a = _analysis(session, analysis_id)
    src = _source(session, a.id)
    return {"queued": get_segment_queue().add([task_of(a.id, src, x) for x in segments_of(a)], BACKGROUND)}


@router.post("/{segment_id}/render")
def render_one(analysis_id: str, segment_id: str, session: Session = Depends(get_session)) -> dict:
    """Queue one clip ahead of the rest (somebody is waiting for it)."""
    a = _analysis(session, analysis_id)
    seg = _segment(a, segment_id)
    queue = get_segment_queue()
    out = clip_path(a.id, segment_id)
    if queue.status(out) != "stored":
        queue.add([task_of(a.id, _source(session, a.id), seg)], OPENED)
    return {"status": queue.status(out)}


@router.get("/{segment_id}/clip")
def segment_clip(analysis_id: str, segment_id: str, download: bool = False,
                 session: Session = Depends(get_session)):
    a = _analysis(session, analysis_id)
    seg = _segment(a, segment_id)
    out = clip_path(a.id, segment_id)
    if not out.is_file():
        raise HTTPException(status_code=404, detail="This clip is not stored yet")
    name = f"{a.event_name or 'match'}_{int(seg['start'])}s-{int(seg['end'])}s.mp4" if download else None
    return FileResponse(out, media_type="video/mp4", filename=name)


@router.get("/{segment_id}/thumb")
def segment_thumb(analysis_id: str, segment_id: str, session: Session = Depends(get_session)):
    a = _analysis(session, analysis_id)
    seg = _segment(a, segment_id)
    out = clips.thumbnail(_source(session, a.id), seg["peak"],
                          get_storage().local_path(f"clips/{a.id}/segment_{segment_id}.jpg"))
    if out is None:
        raise HTTPException(status_code=500, detail="Could not make the thumbnail (ffmpeg)")
    return FileResponse(out, media_type="image/jpeg")
