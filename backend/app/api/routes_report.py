"""Download the Excel report of one match (contents: `report_export`)."""
from __future__ import annotations

import re
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.report_export import build_report
from app.api.routes_commercial import match_commercial
from app.api.routes_kits import picture_path
from app.api.routes_registry import current_registry
from app.api.valuation import Valuer
from app.db.base import get_session
from app.db.repository import AnalysisRepository
from app.jobs.segments import segments_of
from app.pipeline.kit_picture import numbered_picture

router = APIRouter(prefix="/api/analyses/{analysis_id}", tags=["report"])

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@router.get("/report.xlsx")
def match_report(analysis_id: str, session: Session = Depends(get_session)) -> Response:
    a = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    kit_map = match_commercial(analysis_id, session)["kitMap"]
    path = picture_path(current_registry(session), kit_map["validFrom"], kit_map["kit"])
    content = build_report(
        Valuer(session)(a), kit_map=kit_map, segments=segments_of(a),
        picture=numbered_picture(path, kit_map["view"], kit_map["sections"]) if path else None,
        detections=len(a.facts_json) if a.facts_json else None,
    )
    name = re.sub(r'[<>:"/\\|?*\s]+', "_", a.event_name or a.video_name or "match").strip("_")
    return Response(content, media_type=XLSX,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}_report.xlsx"})
