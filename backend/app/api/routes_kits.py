"""Kit pictures and the sections drawn on them (design/19), for the Kit Setup
page and the kit map. Only the club the dashboard reports on
(`Settings.commercial_club`).

The registry pack may ship a layout; one saved here replaces it and can be reset.
A layout belongs to one pack version and one kit, so next season's kit starts
with its own boxes.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.routes_registry import current_registry
from app.config import get_settings
from app.db.base import get_session
from app.db.repository import SettingsRepository
from app.generic.registry import Registry
from app.generic.registry.loader import Entry
from app.generic.registry.schema import ClubPack, KitLayout

router = APIRouter(prefix="/api/kits", tags=["kits"])


def layout_key(pack: ClubPack, kit: str) -> str:
    return f"{pack.club}/{pack.valid_from.isoformat()}/{kit}"


def layout_of(pack: ClubPack, kit: str, saved: dict[str, dict]) -> KitLayout:
    """The layout saved on the Kit Setup page, else the one in the pack."""
    stored = saved.get(layout_key(pack, kit))
    if stored is not None:
        return KitLayout.model_validate(stored)
    return pack.kits[kit].layout if kit in pack.kits else KitLayout()


def placements_on(reg: Registry, pack: ClubPack, kit: str) -> list[dict]:
    """What is printed on the kit and can be put in a section: one row per brand and slot."""
    slots = reg.slots_for(pack)
    return [{"slot": s, "label": s.replace("_", " "), "side": slots[s].side, "brand": key, "brandName": b.name}
            for key, b in pack.brands.items() if b.kind != "club_badge"
            for s in b.slots.get(kit, []) if s in slots]


def _entry(reg: Registry, valid_from: date, kit: str) -> Entry:
    club = get_settings().commercial_club
    found = next((e for e in reg.clubs.get(club, []) if e.pack.valid_from == valid_from and kit in e.pack.kits), None)
    if found is None:
        raise HTTPException(status_code=404, detail=f"No kit '{kit}' of {valid_from} for club '{club}'")
    return found


def picture_of(entry: Entry, kit: str) -> Path | None:
    if entry.base_dir is None:
        return None
    path = entry.base_dir / entry.pack.kits[kit].images[0].file
    return path if path.is_file() else None


def picture_path(reg: Registry, valid_from: date | None, kit: str) -> Path | None:
    """The picture of one kit version, or None when there is no such kit or file."""
    club = get_settings().commercial_club
    entry = next((e for e in reg.clubs.get(club, []) if e.pack.valid_from == valid_from and kit in e.pack.kits), None)
    return picture_of(entry, kit) if entry else None


@router.get("")
def list_kits(session: Session = Depends(get_session)) -> dict:
    """Every kit of the club, newest season first."""
    reg = current_registry(session)
    saved = SettingsRepository(session).get_kit_layouts()
    club = get_settings().commercial_club
    return {"club": club, "kits": [
        {"validFrom": e.pack.valid_from, "season": e.pack.season, "kit": k, "name": kit.name or k,
         "custom": layout_key(e.pack, k) in saved, "hasPicture": picture_of(e, k) is not None}
        for e in reversed(reg.clubs.get(club, [])) for k, kit in e.pack.kits.items()]}


@router.get("/{valid_from}/{kit}")
def get_layout(valid_from: date, kit: str, session: Session = Depends(get_session)) -> dict:
    reg = current_registry(session)
    entry = _entry(reg, valid_from, kit)
    saved = SettingsRepository(session).get_kit_layouts()
    return {"validFrom": valid_from, "kit": kit, "custom": layout_key(entry.pack, kit) in saved,
            **layout_of(entry.pack, kit, saved).model_dump(), "placements": placements_on(reg, entry.pack, kit)}


@router.put("/{valid_from}/{kit}")
def save_layout(valid_from: date, kit: str, body: KitLayout, session: Session = Depends(get_session)) -> dict:
    reg = current_registry(session)
    entry = _entry(reg, valid_from, kit)
    unknown = {s for sec in body.sections for s in sec.slots} - {p["slot"] for p in placements_on(reg, entry.pack, kit)}
    if unknown:
        raise HTTPException(status_code=422, detail=f"Nothing is printed on this kit at: {', '.join(sorted(unknown))}")
    SettingsRepository(session).set_kit_layout(layout_key(entry.pack, kit), body.model_dump(mode="json"))
    return get_layout(valid_from, kit, session)


@router.delete("/{valid_from}/{kit}")
def reset_layout(valid_from: date, kit: str, session: Session = Depends(get_session)) -> dict:
    """Forget the saved boxes; the ones of the registry pack apply again."""
    entry = _entry(current_registry(session), valid_from, kit)
    SettingsRepository(session).set_kit_layout(layout_key(entry.pack, kit), None)
    return get_layout(valid_from, kit, session)


@router.get("/{valid_from}/{kit}/picture")
def kit_picture(valid_from: date, kit: str, session: Session = Depends(get_session)):
    path = picture_of(_entry(current_registry(session), valid_from, kit), kit)
    if path is None:
        raise HTTPException(status_code=404, detail="The kit picture file is missing")
    return FileResponse(path)
