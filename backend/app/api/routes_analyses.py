"""Analysis endpoints: list (match selector), detail, CSV export."""
from __future__ import annotations

import csv
import io

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.schemas import MatchEntryOut, MatchInfo
from app.api.valuation import Valuer
from app.api.xlsx_export import build_location_workbook
from app.config import SPONSOR_DISPLAY, display_name, get_settings, normalize_class
from app.db.base import get_session
from app.db.models import Analysis, Job
from app.db.repository import AnalysisRepository, SettingsRepository
from app.pipeline.location_breakdown import (
    compute_ai_adjusted,
    compute_location_ai_percentages,
    compute_location_detail,
)
from app.storage import get_storage

router = APIRouter(prefix="/api/analyses", tags=["analyses"])


@router.get("", response_model=list[MatchEntryOut])
def list_analyses(session: Session = Depends(get_session)) -> list[MatchEntryOut]:
    rows = AnalysisRepository(session).list()
    valued = Valuer(session)
    return [
        MatchEntryOut(
            id=a.id,
            eventName=a.event_name,
            date=a.result_json.get("analyzedAt", a.analyzed_at.isoformat()),
            videoName=a.video_name,
            durationSeconds=a.video_duration_seconds,
            logoCount=a.logo_count,
            totalEmv=r.get("totalEmvUsd", a.total_emv_usd),
            detections=len(a.facts_json) if a.facts_json else None,
            result=r,
        )
        for a in rows
        for r in [valued(a)]
    ]


@router.get("/{analysis_id}")
def get_analysis(analysis_id: str, session: Session = Depends(get_session)) -> dict:
    a = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return Valuer(session)(a)


class AnalysisPatch(BaseModel):
    eventName: str | None = None
    videoName: str | None = None


@router.patch("/{analysis_id}")
def update_analysis(
    analysis_id: str, body: AnalysisPatch, session: Session = Depends(get_session)
) -> dict:
    """Rename an analysis (event and/or video name). Blank values are ignored."""
    ev = body.eventName.strip() if body.eventName else None
    vn = body.videoName.strip() if body.videoName else None
    if not ev and not vn:
        raise HTTPException(status_code=422, detail="Nothing to update")
    a = AnalysisRepository(session).rename(analysis_id, event_name=ev, video_name=vn)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return {"id": a.id, "eventName": a.event_name, "videoName": a.video_name}


@router.put("/{analysis_id}/match-info")
def put_match_info(analysis_id: str, body: MatchInfo, session: Session = Depends(get_session)) -> dict:
    """Set the match details of a finished analysis (design/17)."""
    info = body.stored()
    if AnalysisRepository(session).set_match_info(analysis_id, info) is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return info


def _brand_label(brand_key: str | None) -> str:
    if not brand_key:
        return ""
    key = normalize_class(brand_key)
    return SPONSOR_DISPLAY.get(key, display_name(key))


def _team_filtered(a: Analysis) -> bool:
    """Whether the target-team filter actually ran for this analysis."""
    tf = (a.result_json or {}).get("teamFilter") or {}
    return bool(tf.get("enabled"))


def analysis_kit(session: Session, analysis_id: str) -> str:
    """Which kit this analysis was run on ("home" / "away").

    Read from the originating job (drives which main sponsor is on the chest:
    Top Notch on home/white, Floor Tonic on away/black). Defaults to "away".
    """
    job = (
        session.query(Job)
        .filter(Job.analysis_id == analysis_id)
        .order_by(Job.created_at.desc())
        .first()
    )
    return (job.kit if job and job.kit else "away")


def _build_breakdown(
    session: Session, a: Analysis, criteria: str | None
) -> tuple[list[str], str, list[dict], dict[str, dict]]:
    """Shared builder for the breakdown table + the per-anchor AI detail.

    Returns (enabled_criteria, kit, rows, location_detail). `rows` matches the
    JSON the breakdown endpoint returns; `location_detail` maps location id ->
    factor metrics (used by the Excel export to explain each AI %).
    """
    settings_repo = SettingsRepository(session)
    locations = settings_repo.list_locations()
    overrides = settings_repo.get_overrides(a.id)
    kit = analysis_kit(session, a.id)

    if criteria is not None:
        enabled = [c.strip() for c in criteria.split(",") if c.strip()]
    else:
        enabled = settings_repo.get_ai_criteria()

    facts = getattr(a, "facts_json", None) or []
    video_seconds = a.video_duration_seconds or 0.0

    def effective_brand(loc) -> str | None:
        """Logo at this location for this video: kit-aware default, beaten by a
        per-video manual override."""
        ov = overrides.get(loc.id)
        default_brand = (
            loc.brand_key_away if (kit == "away" and loc.brand_key_away) else loc.brand_key
        )
        return (ov.brand_key if ov and ov.brand_key else default_brand)

    eff_brand = {loc.id: effective_brand(loc) for loc in locations}
    # Each location owns the detections of its own brand (design/05 Z1); a slot
    # with no sponsor gets nothing.
    loc_detail = compute_location_detail(
        facts, enabled, eff_brand, {loc.id: loc.anchor_id for loc in locations})
    ai_pct = compute_location_ai_percentages(loc_detail)

    # A location only has a MEASURED value when its brand was actually detected
    # in this video. Otherwise its cells stay empty
    # rather than reporting a computed 0.00 %, which would read as "measured
    # zero exposure".
    def _has_data(loc) -> bool:
        return loc_detail.get(loc.id, {}).get("detections", 0) > 0

    has_data = {loc.id: _has_data(loc) for loc in locations}

    # AI Adjusted — reconcile measured AI % with the human reference (manual
    # Human-AI % per row when set, else contractual Human %). Computed over the
    # locations WITH data only, so the blend (and its 100 % total) isn't diluted
    # by slots that contributed no measurement.
    reference: dict[str, float] = {}
    for loc in locations:
        if not has_data[loc.id]:
            continue
        ov = overrides.get(loc.id)
        human = (ov.human_percentage if ov and ov.human_percentage is not None
                 else loc.human_percentage)
        human_ai = ov.human_ai_percentage if ov else None
        reference[loc.id] = human_ai if human_ai is not None else (human or 0.0)
    adjust_weight = settings_repo.get_ai_adjust_weight()
    ai_adj = compute_ai_adjusted(
        {k: v for k, v in ai_pct.items() if has_data.get(k)}, reference, adjust_weight
    )

    rows = []
    for loc in locations:
        ov = overrides.get(loc.id)
        brand_key = eff_brand[loc.id]
        measured = has_data[loc.id]
        human = (ov.human_percentage if ov and ov.human_percentage is not None
                 else loc.human_percentage)
        human_ai = ov.human_ai_percentage if ov else None
        # Visibility = how much of the whole video the logo was on screen at this
        # location: attributed on-screen seconds / video duration. Raw presence
        # (not criteria-weighted), so it does not sum to 100 %. No measurement ->
        # null, not 0.
        on_screen = (
            loc_detail.get(loc.id, {}).get("totalDuration", 0.0) if measured else None
        )
        visibility = (
            round(on_screen / video_seconds * 100, 2)
            if (measured and video_seconds) else None
        )
        rows.append({
            "locationId": loc.id,
            "locationName": loc.name,
            "anchorId": loc.anchor_id,
            "brandKey": brand_key,
            "logo": _brand_label(brand_key),
            "humanPercentage": round(human, 2),
            "aiPercentage": ai_pct.get(loc.id) if measured else None,
            "aiAdjusted": ai_adj.get(loc.id) if measured else None,
            "visibility": visibility,
            "onScreenSeconds": round(on_screen, 1) if measured else None,
            "humanAiPercentage": human_ai,
            "notes": ov.notes if ov else "",
        })
    return enabled, kit, rows, loc_detail


@router.get("/{analysis_id}/location-breakdown")
def location_breakdown(
    analysis_id: str,
    criteria: str | None = None,
    session: Session = Depends(get_session),
) -> dict:
    """Per-location table: Location | Logo | Human % | AI % | Human-AI %.

    Merges the global location taxonomy with this analysis's overrides, and
    recomputes AI % from the stored exposure facts. `criteria` (comma-separated
    factor keys) previews a different criteria set without saving; omitted, the
    saved ai_criteria setting is used.
    """
    a: Analysis | None = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    enabled, kit, rows, _ = _build_breakdown(session, a, criteria)
    adjust_weight = SettingsRepository(session).get_ai_adjust_weight()
    return {
        "analysisId": analysis_id,
        "kit": kit,
        # Locations go by brand, so without the team filter they include every
        # detection of the brand (opponents, boards, crowd) — say so (design/05 §8.2).
        "teamFiltered": _team_filtered(a),
        "enabledCriteria": enabled,
        "adjustWeight": adjust_weight,
        "rows": rows,
    }


@router.get("/{analysis_id}/location-export.xlsx")
def export_location_xlsx(
    analysis_id: str,
    criteria: str | None = None,
    session: Session = Depends(get_session),
):
    """Excel workbook of the location breakdown + the parameters behind each AI %."""
    a: Analysis | None = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    enabled, kit, rows, loc_detail = _build_breakdown(session, a, criteria)
    content = build_location_workbook(
        analysis=a, rows=rows, location_detail=loc_detail, enabled=enabled, kit=kit,
        team_filtered=_team_filtered(a),
    )
    filename = f"{a.event_name or a.video_name or 'analysis'}_locations.xlsx".replace(" ", "_")
    return StreamingResponse(
        iter([content]),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


class LocationOverrideIn(BaseModel):
    locationId: str
    brandKey: str | None = None
    humanPercentage: float | None = None
    humanAiPercentage: float | None = None
    notes: str | None = None


@router.put("/{analysis_id}/location-overrides")
def save_location_overrides(
    analysis_id: str,
    rows: list[LocationOverrideIn],
    session: Session = Depends(get_session),
) -> dict:
    a = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    SettingsRepository(session).save_overrides(
        analysis_id, [r.model_dump() for r in rows]
    )
    return {"saved": True, "count": len(rows)}


@router.get("/{analysis_id}/video")
def get_preview_video(analysis_id: str, session: Session = Depends(get_session)):
    """Annotated preview MP4 (logo boxes drawn). FileResponse handles HTTP Range
    requests so the <video> element can seek."""
    a: Analysis | None = AnalysisRepository(session).get(analysis_id)
    if a is None or not a.preview_key:
        raise HTTPException(status_code=404, detail="No preview video for this analysis")
    path = get_storage().local_path(a.preview_key)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Preview file missing")
    # No `filename=` -> inline (Content-Disposition: inline) so <video> plays it.
    return FileResponse(path, media_type="video/mp4")


@router.get("/{analysis_id}/bodyseg-video")
def get_bodyseg_video(analysis_id: str, session: Session = Depends(get_session)):
    """DensePose body-part segmentation overlay MP4 (Range-enabled, inline)."""
    a: Analysis | None = AnalysisRepository(session).get(analysis_id)
    if a is None or not a.bodyseg_key:
        raise HTTPException(status_code=404, detail="No body-segmentation video for this analysis")
    path = get_storage().local_path(a.bodyseg_key)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Body-segmentation file missing")
    return FileResponse(path, media_type="video/mp4")


@router.get("/{analysis_id}/teamdet-video")
def get_teamdet_video(analysis_id: str, session: Session = Depends(get_session)):
    """Team-detection overlay MP4 (tracked persons boxed TARGET vs OTHER)."""
    a: Analysis | None = AnalysisRepository(session).get(analysis_id)
    if a is None or not getattr(a, "teamdet_key", None):
        raise HTTPException(status_code=404, detail="No team-detection video for this analysis")
    path = get_storage().local_path(a.teamdet_key)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Team-detection file missing")
    return FileResponse(path, media_type="video/mp4")


@router.get("/{analysis_id}/export.csv")
def export_csv(analysis_id: str, session: Session = Depends(get_session)):
    a = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "brand", "class", "total_exposure_seconds", "quality_exposure_seconds",
            "avg_visibility_score", "segment_count", "longest_segment_seconds", "emv_usd",
            "screen_seconds", "currency",
        ]
    )
    for logo in Valuer(session)(a).get("logos", []):
        writer.writerow(
            [
                logo["name"], logo["class"], logo["totalExposureSeconds"],
                logo["qualityExposureSeconds"], logo["avgVisibilityScore"],
                logo["segmentCount"], logo["longestSegmentSeconds"], logo.get("emvUsd", 0),
                logo.get("screenSeconds", ""),
                # emv_usd is a historical column name: the value is in this currency
                (a.result_json.get("metadata") or {}).get("currency") or get_settings().default_currency,
            ]
        )
    buf.seek(0)
    filename = f"{a.event_name or 'analysis'}.csv".replace(" ", "_")
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
