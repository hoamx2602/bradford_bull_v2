"""Data-access layer.

Routes and the worker go through these helpers instead of touching the ORM
directly, so the persistence choice stays swappable and the call sites stay
readable.
"""
from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import BRAND_ALIASES
from app.db.models import (
    Analysis,
    AppSetting,
    Job,
    JobStatus,
    LocationConfig,
    RegistryPack,
    VideoLocationOverride,
)


def _new_id() -> str:
    return uuid.uuid4().hex[:12]



def _brand_key(value) -> str | None:
    """Stored brand keys use the canonical spelling (config.BRAND_ALIASES)."""
    return BRAND_ALIASES.get(value, value) if value else None

class JobRepository:
    def __init__(self, session: Session):
        self.s = session

    def create(
        self,
        *,
        event_name: str,
        video_name: str,
        storage_key: str,
        audience_size: int,
        placement_type: str,
        cpm_base: float,
        kit: str = "away",
        team_refs_key: str | None = None,
        audience_source: str = "",
        currency: str = "GBP",
        match_info: dict | None = None,
    ) -> Job:
        job = Job(
            id=_new_id(),
            status=JobStatus.queued,
            stage="queued",
            event_name=event_name,
            video_name=video_name,
            storage_key=storage_key,
            audience_size=audience_size,
            placement_type=placement_type,
            cpm_base=cpm_base,
            kit=kit,
            team_refs_key=team_refs_key,
            audience_source=audience_source,
            currency=currency,
            match_info=match_info,
        )
        self.s.add(job)
        self.s.commit()
        self.s.refresh(job)
        return job

    def get(self, job_id: str) -> Job | None:
        return self.s.get(Job, job_id)

    def update_progress(
        self, job_id: str, *, progress: int, stage: str, detail: str = ""
    ) -> None:
        job = self.s.get(Job, job_id)
        if job is None:
            return
        job.status = JobStatus.processing
        job.progress = max(0, min(100, progress))
        job.stage = stage
        job.stage_detail = detail
        self.s.commit()

    def mark_done(self, job_id: str, analysis_id: str) -> None:
        job = self.s.get(Job, job_id)
        if job is None:
            return
        job.status = JobStatus.done
        job.progress = 100
        job.stage = "done"
        job.stage_detail = "Analysis complete"
        job.analysis_id = analysis_id
        self.s.commit()

    def mark_error(self, job_id: str, message: str) -> None:
        job = self.s.get(Job, job_id)
        if job is None:
            return
        job.status = JobStatus.error
        job.error = message
        job.stage_detail = "Failed"
        self.s.commit()


class AnalysisRepository:
    def __init__(self, session: Session):
        self.s = session

    def create(
        self,
        result: dict,
        preview_key: str | None = None,
        bodyseg_key: str | None = None,
        teamdet_key: str | None = None,
        facts: list | None = None,
    ) -> Analysis:
        analysis = Analysis(
            id=result["id"],
            event_name=result.get("eventName", ""),
            video_name=result.get("videoName", ""),
            video_duration_seconds=result.get("videoDurationSeconds", 0.0),
            total_emv_usd=result.get("totalEmvUsd", 0.0),
            logo_count=len(result.get("logos", [])),
            preview_key=preview_key,
            bodyseg_key=bodyseg_key,
            teamdet_key=teamdet_key,
            result_json=result,
            facts_json=facts or [],
        )
        self.s.add(analysis)
        self.s.commit()
        self.s.refresh(analysis)
        return analysis

    def get(self, analysis_id: str) -> Analysis | None:
        return self.s.get(Analysis, analysis_id)

    def rename(
        self, analysis_id: str, *,
        event_name: str | None = None, video_name: str | None = None,
    ) -> Analysis | None:
        """Update the event/video name on both the columns (match list) and the
        result_json blob (detail view). Returns the row, or None if not found."""
        a = self.s.get(Analysis, analysis_id)
        if a is None:
            return None
        rj = dict(a.result_json or {})
        if event_name is not None:
            a.event_name = event_name
            rj["eventName"] = event_name
        if video_name is not None:
            a.video_name = video_name
            rj["videoName"] = video_name
        a.result_json = rj  # reassign so the JSON column is flagged dirty
        self.s.commit()
        self.s.refresh(a)
        return a

    def set_match_info(self, analysis_id: str, info: dict) -> Analysis | None:
        """Replace the match details of a finished analysis (result_json.matchInfo)."""
        a = self.s.get(Analysis, analysis_id)
        if a is None:
            return None
        a.result_json = {**(a.result_json or {}), "matchInfo": info}
        self.s.commit()
        return a

    def list(self) -> list[Analysis]:
        stmt = select(Analysis).order_by(Analysis.analyzed_at.desc())
        return list(self.s.scalars(stmt))

    @staticmethod
    def new_id() -> str:
        return _new_id()


class SettingsRepository:
    """Global location taxonomy, ai_criteria setting, and per-video overrides."""

    def __init__(self, session: Session):
        self.s = session

    # ── Location taxonomy (global mapping + human %) ──────────────────────
    def list_locations(self) -> list[LocationConfig]:
        stmt = select(LocationConfig).order_by(LocationConfig.order_index)
        return list(self.s.scalars(stmt))

    def replace_locations(self, rows: list[dict]) -> list[LocationConfig]:
        """Full replace of the taxonomy. Each row: id?, name, anchorId, brandKey,
        humanPercentage. Missing id -> slug from name."""
        for existing in self.list_locations():
            self.s.delete(existing)
        self.s.flush()
        out: list[LocationConfig] = []
        seen: set[str] = set()
        for i, r in enumerate(rows):
            lid = (r.get("id") or _slugify(r.get("name", ""))) or f"location-{i}"
            while lid in seen:
                lid = f"{lid}-{i}"
            seen.add(lid)
            row = LocationConfig(
                id=lid,
                name=(r.get("name") or "").strip(),
                order_index=i,
                anchor_id=(r.get("anchorId") or "").strip(),
                brand_key=_brand_key(r.get("brandKey")),
                brand_key_away=_brand_key(r.get("brandKeyAway")),
                human_percentage=float(r.get("humanPercentage") or 0.0),
            )
            self.s.add(row)
            out.append(row)
        self.s.commit()
        return out

    # ── Kit picture sections (design/19): "club/valid_from/kit" -> KitLayout ──
    def get_kit_layouts(self) -> dict[str, dict]:
        row = self.s.get(AppSetting, "kit_layouts")
        return dict(row.value) if row is not None else {}

    def set_kit_layout(self, key: str, layout: dict | None) -> None:
        """Store one layout; None forgets it."""
        value = {k: v for k, v in self.get_kit_layouts().items() if k != key}
        if layout is not None:
            value[key] = layout
        row = self.s.get(AppSetting, "kit_layouts")
        if row is None:
            self.s.add(AppSetting(key="kit_layouts", value=value))
        else:
            row.value = value  # reassign so the JSON column is flagged dirty
        self.s.commit()

    # ── AI criteria (which factors are enabled) ───────────────────────────
    def get_ai_criteria(self) -> list[str]:
        row = self.s.get(AppSetting, "ai_criteria")
        if row is None:
            return []
        return list(row.value.get("enabled", []))

    def set_ai_criteria(self, enabled: list[str]) -> list[str]:
        row = self.s.get(AppSetting, "ai_criteria")
        if row is None:
            row = AppSetting(key="ai_criteria", value={"enabled": enabled})
            self.s.add(row)
        else:
            row.value = {"enabled": enabled}
        self.s.commit()
        return enabled

    # ── AI Adjusted blend weight (β: how much to pull AI % toward the human
    #    reference when computing the AI Adjusted column) ────────────────────
    def get_ai_adjust_weight(self) -> float:
        row = self.s.get(AppSetting, "ai_adjust")
        if row is None:
            return 0.5
        try:
            return float(row.value.get("weight", 0.5))
        except (TypeError, ValueError):
            return 0.5

    def set_ai_adjust_weight(self, weight: float) -> float:
        w = min(1.0, max(0.0, float(weight)))
        row = self.s.get(AppSetting, "ai_adjust")
        if row is None:
            row = AppSetting(key="ai_adjust", value={"weight": w})
            self.s.add(row)
        else:
            row.value = {"weight": w}
        self.s.commit()
        return w

    # ── Valuation method (design/20): "visibility" (design/08) or "qi" ────
    def get_valuation_method(self) -> str:
        row = self.s.get(AppSetting, "valuation")
        return row.value.get("method", "visibility") if row else "visibility"

    def set_valuation_method(self, method: str) -> str:
        row = self.s.get(AppSetting, "valuation")
        if row is None:
            self.s.add(AppSetting(key="valuation", value={"method": method}))
        else:
            row.value = {"method": method}
        self.s.commit()
        return method

    # ── Commercial settings (design/17): club fees, broadcast matches a season ──
    def get_commercial(self) -> dict:
        row = self.s.get(AppSetting, "commercial")
        value = row.value if row else {}
        return {"seasonMatches": value.get("seasonMatches"), "fees": dict(value.get("fees") or {})}

    def set_commercial(self, value: dict) -> dict:
        row = self.s.get(AppSetting, "commercial")
        if row is None:
            self.s.add(AppSetting(key="commercial", value=value))
        else:
            row.value = value
        self.s.commit()
        return self.get_commercial()

    # ── Per-video overrides (incl. manual Human-AI %) ─────────────────────
    def get_overrides(self, analysis_id: str) -> dict[str, VideoLocationOverride]:
        stmt = select(VideoLocationOverride).where(
            VideoLocationOverride.analysis_id == analysis_id
        )
        return {o.location_id: o for o in self.s.scalars(stmt)}

    def save_overrides(self, analysis_id: str, rows: list[dict]) -> None:
        """Upsert per-location overrides. Each row: locationId, brandKey?,
        humanPercentage?, humanAiPercentage?, notes?."""
        existing = self.get_overrides(analysis_id)
        for r in rows:
            lid = r.get("locationId")
            if not lid:
                continue
            o = existing.get(lid)
            if o is None:
                o = VideoLocationOverride(analysis_id=analysis_id, location_id=lid)
                self.s.add(o)
            o.brand_key = _brand_key(r.get("brandKey"))
            o.human_percentage = _opt_float(r.get("humanPercentage"))
            o.human_ai_percentage = _opt_float(r.get("humanAiPercentage"))
            o.notes = (r.get("notes") or "").strip()
        self.s.commit()


def _slugify(text: str) -> str:
    out = "".join(c if c.isalnum() else "-" for c in text.strip().lower())
    return "-".join(p for p in out.split("-") if p)


def _opt_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class RegistryRepository:
    """Runtime-uploaded registry packs (the git-tracked ones live in registry/)."""

    def __init__(self, session: Session):
        self.s = session

    def list(self, kind: str | None = None) -> list[RegistryPack]:
        q = select(RegistryPack).order_by(RegistryPack.id)
        if kind is not None:
            q = q.where(RegistryPack.kind == kind)
        return list(self.s.scalars(q))

    def add(self, kind: str, key: str, league: str, payload: dict,
            valid_from=None, files_key: str = "") -> RegistryPack:
        row = RegistryPack(kind=kind, key=key, league=league, payload=payload,
                           valid_from=valid_from, files_key=files_key)
        self.s.add(row)
        self.s.commit()
        return row

    def replace_fixtures(self, key: str, league: str, payload: dict) -> RegistryPack:
        """Fixture packs are not versioned: one row per league season."""
        for row in self.list("fixtures"):
            if row.key == key:
                self.s.delete(row)
        return self.add("fixtures", key, league, payload)
