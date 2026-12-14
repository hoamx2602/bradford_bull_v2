"""List the analysed videos with the disk space they take, and delete chosen ones.
Behind the dashboard page /edit/videos, which nothing links to. That hides the
page; it does not protect these endpoints (the API has no login)."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.base import get_session
from app.db.repository import AnalysisRepository
from app.jobs.cleanup import ClipBusy, delete_analysis, files_of

router = APIRouter(prefix="/api/cleanup/videos", tags=["cleanup"])


class DeleteVideos(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=500)


@router.get("")
def list_videos(session: Session = Depends(get_session)) -> list[dict]:
    rows = []
    for a in AnalysisRepository(session).list():
        files = files_of(session, a)
        rows.append({
            "id": a.id, "eventName": a.event_name, "videoName": a.video_name,
            "durationSeconds": a.video_duration_seconds, "analyzedAt": a.analyzed_at.isoformat(),
            "detections": len(a.facts_json) if a.facts_json else None,
            "bytes": files.size(), "hasVideo": files.video is not None,
        })
    return rows


@router.post("/delete")
def delete_videos(body: DeleteVideos, session: Session = Depends(get_session)) -> dict:
    repo = AnalysisRepository(session)
    deleted, problems, freed = [], [], 0
    for analysis_id in dict.fromkeys(body.ids):
        a = repo.get(analysis_id)
        if a is None:
            problems.append({"id": analysis_id, "reason": "Already gone."})
            continue
        try:
            size, left = delete_analysis(session, a)
        except ClipBusy as e:
            problems.append({"id": analysis_id, "reason": str(e)})
            continue
        deleted.append(analysis_id)
        freed += size
        if left:
            problems.append({"id": analysis_id, "reason": f"Deleted, but these files stayed: {', '.join(left)}"})
    return {"deleted": deleted, "problems": problems, "freedBytes": freed}
