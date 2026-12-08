"""Scene clip endpoints (design/12): play or download a scene, its thumbnail, a brand reel.

The scene list lives in the analysis result (`scenes`); files are cut from the
kept upload on first request and cached under `clips/<analysis id>/` in storage.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import get_session
from app.db.models import Analysis, Job
from app.db.repository import AnalysisRepository
from app.pipeline import clips
from app.storage import get_storage

router = APIRouter(prefix="/api/analyses", tags=["scenes"])

_SAFE = re.compile(r"^[A-Za-z0-9_-]+$")


def _load(session: Session, analysis_id: str) -> tuple[Analysis, dict, Path]:
    a = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    block = (a.result_json or {}).get("scenes")
    if not block:
        raise HTTPException(status_code=404, detail="This analysis has no scenes (analysed before 2026-12-08?)")
    job = session.scalars(select(Job).where(Job.analysis_id == analysis_id)).first()
    src = get_storage().local_path(job.storage_key) if job is not None else None
    if src is None or not src.exists():
        raise HTTPException(status_code=404, detail="The uploaded video is no longer stored")
    return a, block, src


def _scene(block: dict, scene_id: str) -> dict:
    for sc in block.get("scenes", []):
        if sc["id"] == scene_id:
            return sc
    raise HTTPException(status_code=404, detail="Scene not found")


def _cache(analysis_id: str, name: str) -> Path:
    if not (_SAFE.match(analysis_id) and _SAFE.match(Path(name).stem)):
        raise HTTPException(status_code=400, detail="Bad id")
    return get_storage().local_path(f"clips/{analysis_id}/{name}")


def _scene_file(analysis_id: str, src: Path, sc: dict) -> Path:
    out = clips.cut_clip(src, sc["start"], sc["end"], _cache(analysis_id, f"{sc['id']}.mp4"))
    if out is None:
        raise HTTPException(status_code=500, detail="Could not cut the clip (ffmpeg)")
    return out


@router.get("/{analysis_id}/scenes/{scene_id}/clip")
def scene_clip(analysis_id: str, scene_id: str, download: bool = False,
               session: Session = Depends(get_session)):
    a, block, src = _load(session, analysis_id)
    sc = _scene(block, scene_id)
    out = _scene_file(analysis_id, src, sc)
    name = f"{a.event_name or 'match'}_{scene_id}.mp4" if download else None
    return FileResponse(out, media_type="video/mp4", filename=name)


@router.get("/{analysis_id}/scenes/{scene_id}/thumb")
def scene_thumb(analysis_id: str, scene_id: str, session: Session = Depends(get_session)):
    _, block, src = _load(session, analysis_id)
    sc = _scene(block, scene_id)
    out = clips.thumbnail(src, (sc["start"] + sc["end"]) / 2, _cache(analysis_id, f"{scene_id}.jpg"))
    if out is None:
        raise HTTPException(status_code=500, detail="Could not make the thumbnail (ffmpeg)")
    return FileResponse(out, media_type="image/jpeg")


@router.get("/{analysis_id}/reels/{brand}")
def brand_reel(analysis_id: str, brand: str, download: bool = False,
               session: Session = Depends(get_session)):
    a, block, src = _load(session, analysis_id)
    reel = next((r for r in block.get("reels", []) if r["class"] == brand), None)
    if reel is None:
        raise HTTPException(status_code=404, detail="No reel for this brand")
    parts = [_scene_file(analysis_id, src, _scene(block, sid)) for sid in reel["sceneIds"]]
    out = clips.concat_clips(parts, _cache(analysis_id, f"reel_{brand}.mp4"))
    if out is None:
        raise HTTPException(status_code=500, detail="Could not join the reel (ffmpeg)")
    name = f"{a.event_name or 'match'}_{brand}_reel.mp4" if download else None
    return FileResponse(out, media_type="video/mp4", filename=name)
