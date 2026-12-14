"""Commercial insight endpoints (design/17): one match, the season, and the
club's own commercial settings (fees, broadcast matches per season).

Everything is computed from stored analyses on request, nothing is baked into
them: a new video needs no extra step, and a new benchmark file or fee shows up
at once on old analyses too.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.api.routes_analyses import analysis_kit
from app.api.routes_kits import layout_of
from app.api.routes_registry import current_registry
from app.api.valuation import Valuer
from app.config import get_settings
from app.db.base import get_session
from app.db.models import Analysis
from app.db.repository import AnalysisRepository, SettingsRepository
from app.generic.registry import Registry
from app.generic.registry.schema import ClubPack, KitLayout
from app.pipeline import commercial, kit_map, season
from app.pipeline.benchmarks import Benchmarks, load_benchmarks

router = APIRouter(prefix="/api", tags=["commercial"])


@dataclass(frozen=True)
class KitPlan:
    """What is printed where on one kit, and how its picture is divided."""

    pack: ClubPack | None
    kit: str
    placements: dict[str, list[str]]     # brand -> slots on that kit
    zones: dict[str, list[str]]          # slot -> pose zones
    layout: KitLayout

    @property
    def sections(self) -> list[dict]:
        return self.layout.model_dump()["sections"]

    def asset_rows(self, a: Analysis, result: dict) -> tuple[list[dict], list[dict]]:
        return commercial.asset_rows(result, a.facts_json or [], self.placements, self.zones)

    def section_shares(self, a: Analysis, result: dict) -> dict[str, dict]:
        return kit_map.section_shares(result, a.facts_json or [], self.sections,
                                      self.placements, self.zones)


class Plans:
    """Kit plans of the club's pack in force on a match date; the latest pack when
    the date is unknown or before the first."""

    def __init__(self, session: Session):
        self.reg: Registry = current_registry(session)
        self.valued = Valuer(session)
        self.saved = SettingsRepository(session).get_kit_layouts()

    def get(self, kit: str, on: str | None) -> KitPlan:
        club_id = get_settings().commercial_club
        pack = self.reg.club(club_id, date.fromisoformat(on) if on else None) or self.reg.club(club_id)
        if pack is None:
            return KitPlan(None, kit, {}, {}, KitLayout())
        return KitPlan(pack, kit, {b: list(v.slots.get(kit, [])) for b, v in pack.brands.items()},
                       {s: sorted(slot.all_anchors) for s, slot in self.reg.slots_for(pack).items()},
                       layout_of(pack, kit, self.saved))

    def of(self, a: Analysis, kit: str) -> KitPlan:
        return self.get(kit, ((a.result_json or {}).get("matchInfo") or {}).get("matchDate"))


def _kit_map(plan: KitPlan, entries: list[dict], reference: list[dict], bench: Benchmarks | None, *,
             single: bool, other_model: int) -> dict:
    """The `kitMap` block: the picture to show and one row per section."""
    pack = plan.pack
    names = {b: v.name for b, v in pack.brands.items()} if pack else {}
    league = kit_map.league_change(plan.sections, [e["assets"] for e in entries], plan.placements, bench)
    return {
        "kit": plan.kit, "name": pack.kits[plan.kit].name if pack and plan.kit in pack.kits else plan.kit,
        "season": pack.season if pack else "", "validFrom": pack.valid_from if pack else None,
        "view": list(plan.layout.view),
        "sections": kit_map.build(plan.sections, [e["sections"] for e in entries], names=names,
                                  reference=[e["sections"] for e in reference], league=league, single=single),
        "matches": len(entries), "clips": not any(e["kind"] == "full_match" for e in entries),
        "referenceMatches": len(reference), "otherModel": other_model,
    }


def _currency(result: dict) -> str:
    return (result.get("metadata") or {}).get("currency") or get_settings().default_currency


def _benchmark_block(bench: Benchmarks | None, error: str | None) -> dict:
    """What the dashboard shows about the market itself, with sources."""
    if bench is None:
        return {"available": False, "error": error}
    media, fees = bench.media_values, bench.fees
    return {
        "available": True, "error": None, "currency": bench.currency,
        "sources": {k: v.model_dump() for k, v in bench.sources.items()},
        "mediaPeriod": media.period if media else None,
        "feePeriod": fees.period if fees else None,
        "feeRatio": {"low": bench.fee_ratio.low_fee, "high": bench.fee_ratio.high_fee} if bench.fee_ratio else None,
    }


@router.get("/analyses/{analysis_id}/commercial")
def match_commercial(analysis_id: str, session: Session = Depends(get_session)) -> dict:
    """Value, share and market comparison per kit asset for one analysis."""
    a = AnalysisRepository(session).get(analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    kit = analysis_kit(session, a.id)
    bench, error = load_benchmarks()
    settings = SettingsRepository(session).get_commercial()
    plans = Plans(session)
    plan, result = plans.of(a, kit), plans.valued(a)
    rows, unplaced = plan.asset_rows(a, result)
    commercial.add_benchmarks(rows, bench, settings["fees"], _currency(result))
    kind = commercial.content_kind(result, get_settings().commercial_full_match_min_seconds)
    ref, sentence = commercial.audience_insight(result, bench)
    md = result.get("metadata") or {}
    return {
        "analysisId": a.id, "eventName": a.event_name, "kit": kit, "kind": kind,
        "currency": _currency(result), "matchInfo": result.get("matchInfo") or {},
        "audience": md.get("audienceSize") or None, "audienceSource": md.get("audienceSource") or "",
        "audienceUsable": commercial.audience_usable(result), "audienceReference": ref,
        "totalValue": result.get("totalEmvUsd") if md.get("audienceSize") else None,
        "kitMap": _match_map(session, a, plans, bench), "assets": rows, "unplaced": unplaced,
        "insights": ([sentence] if sentence else []) + commercial.asset_insights(rows, kind == "full_match"),
        "gaps": commercial.match_gaps(result, kind, rows),
        "benchmark": _benchmark_block(bench, error),
    }


def _match_map(session: Session, a: Analysis, plans: Plans, bench: Benchmarks | None) -> dict:
    """The map of one match, next to the club's other full matches in the same kit."""
    this = _entry(session, a, plans)
    others = [_entry(session, x, plans) for x in AnalysisRepository(session).list()
              if x.id != a.id and (x.video_duration_seconds or 0) >= get_settings().commercial_full_match_min_seconds
              and analysis_kit(session, x.id) == this["kit"]]
    # the same match analysed again is not another match
    others = [e for e in season.one_per_match([this, *others]) if e["id"] != this["id"]
              and season.match_key(e) != season.match_key(this)]
    same = [e for e in others if e["model"] == this["model"]]
    return _kit_map(plans.of(a, this["kit"]), [this], same, bench, single=True, other_model=len(others) - len(same))


def _season_map(session: Session, entries: list[dict], plans: Plans, bench: Benchmarks | None,
                season_name: str, competition: str, kit: str) -> dict:
    """The map of a season in one kit. Only matches analysed by the newest match's
    model are averaged: across models a change of share is not a change on the pitch."""
    current, previous, _ = season.select(entries, season_name, competition)
    kits = [e["kit"] for e in current if e["kind"] == "full_match"] or [e["kit"] for e in current]
    kit = kit or max(sorted(set(kits)), key=kits.count, default="home")
    mine = [e for e in current if e["kit"] == kit]
    full = [e for e in mine if e["kind"] == "full_match"] or mine
    model = max(full, key=lambda e: e["analyzedAt"])["model"] if full else None
    same = [e for e in full if e["model"] == model]
    before = [e for e in previous if e["kit"] == kit and e["kind"] == "full_match" and e["model"] == model]
    newest = max((e["info"].get("matchDate") or "" for e in same), default="")
    return _kit_map(plans.get(kit, newest or None), same, before, bench, single=False,
                    other_model=len(full) - len(same))


def _entry(session: Session, a: Analysis, plans: Plans) -> dict:
    """One analysis as `season.season_summary` reads it."""
    result, kit = plans.valued(a), analysis_kit(session, a.id)
    md = result.get("metadata") or {}
    plan = plans.of(a, kit)
    return {
        "id": a.id, "eventName": a.event_name, "videoName": a.video_name, "kit": kit,
        "analyzedAt": result.get("analyzedAt") or a.analyzed_at.isoformat(),
        "duration": a.video_duration_seconds or 0.0,
        "kind": commercial.content_kind(result, get_settings().commercial_full_match_min_seconds),
        "info": result.get("matchInfo") or {}, "placement": md.get("placementType") or "",
        "audience": md.get("audienceSize") or 0, "audienceUsable": commercial.audience_usable(result),
        "currency": _currency(result), "value": result.get("totalEmvUsd") or 0.0,
        "model": (result.get("detector") or {}).get("sha256"),
        "assets": plan.asset_rows(a, result)[0], "sections": plan.section_shares(a, result),
    }


@router.get("/commercial/season")
def season_commercial(
    season_name: str = Query("", alias="season"), competition: str = "", kit: str = "",
    session: Session = Depends(get_session),
) -> dict:
    """Season overview. Empty filters = every match analysed so far; `kit` picks the
    kit on the map (default: the one worn most) and nothing else."""
    bench, error = load_benchmarks()
    plans = Plans(session)
    entries = [_entry(session, a, plans) for a in AnalysisRepository(session).list()]
    out = season.season_summary(
        entries, bench, SettingsRepository(session).get_commercial(),
        bench.currency if bench else get_settings().default_currency, season_name, competition)
    return {**out, "kitMap": _season_map(session, entries, plans, bench, season_name, competition, kit),
            "benchmark": _benchmark_block(bench, error)}


class CommercialSettings(BaseModel):
    """What the club knows and no video shows. Fees are per season, in the benchmark currency."""

    seasonMatches: int | None = Field(default=None, ge=1, le=100)
    fees: dict[str, float] = {}

    @field_validator("fees")
    @classmethod
    def _known_assets(cls, v: dict[str, float]) -> dict[str, float]:
        unknown = sorted(set(v) - commercial.ASSET_IDS)
        if unknown:
            raise ValueError(f"unknown kit assets: {unknown}")
        if any(x < 0 for x in v.values()):
            raise ValueError("fees must be >= 0")
        return {k: x for k, x in v.items() if x > 0}


@router.get("/settings/commercial")
def get_commercial_settings(session: Session = Depends(get_session)) -> dict:
    return SettingsRepository(session).get_commercial()


@router.put("/settings/commercial")
def put_commercial_settings(body: CommercialSettings, session: Session = Depends(get_session)) -> dict:
    return SettingsRepository(session).set_commercial(body.model_dump())
