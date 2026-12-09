"""Registry endpoints (design/11 Phase 3a.3): list, validate and onboard packs.

The registry is the git-tracked YAML under registry/ plus packs uploaded here
(table registry_packs, files in storage under registry/<league>/<club>/<date>/).
An upload with any validation error is rejected with the full issue list (422);
warnings are returned with the stored pack.
"""
from __future__ import annotations

import shutil
import uuid
from datetime import date

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.config import REGISTRY_DIR, get_settings
from app.db.base import get_session
from app.db.repository import RegistryRepository
from app.generic.registry import Registry, load_registry, validate_registry
from app.generic.registry import onboard
from app.generic.registry.schema import ClubPack, FixturePack
from app.storage import get_storage

router = APIRouter(prefix="/api/registry", tags=["registry"])


def current_registry(session: Session) -> Registry:
    """Git packs + uploaded packs, as one registry."""
    reg = load_registry(REGISTRY_DIR)
    storage = get_storage()
    for row in RegistryRepository(session).list():
        if row.kind == "club":
            reg.add(ClubPack.model_validate(row.payload), storage.local_path(row.files_key))
        elif row.kind == "fixtures":
            reg.add(FixturePack.model_validate(row.payload))
    return reg


def _issues(issues) -> list[dict]:
    return [i.to_dict() for i in issues]


@router.get("")
def list_registry(session: Session = Depends(get_session)) -> dict:
    reg = current_registry(session)
    issues = validate_registry(reg)

    def origin(e) -> str:
        return "git" if e.path and e.path.is_relative_to(REGISTRY_DIR) else "upload"

    return {
        "leagues": [{"league": k, "versions": [
            {"validFrom": e.pack.valid_from, "season": e.pack.season, "origin": origin(e),
             "slots": len(e.pack.slots)} for e in v]} for k, v in sorted(reg.leagues.items())],
        "clubs": [{"club": k, "name": v[-1].pack.name, "league": v[-1].pack.league, "versions": [
            {"validFrom": e.pack.valid_from, "season": e.pack.season, "origin": origin(e),
             "kits": sorted(e.pack.kits), "brands": len(e.pack.brands),
             "placementsSource": e.pack.placements_source} for e in v]}
            for k, v in sorted(reg.clubs.items())],
        "fixtures": len(reg.fixtures),
        "errors": sum(i.level == "error" for i in issues),
        "warnings": sum(i.level == "warning" for i in issues),
    }


@router.get("/validate")
def validate(session: Session = Depends(get_session)) -> dict:
    return {"issues": _issues(validate_registry(current_registry(session)))}


@router.get("/clubs/{club}/candidates")
def candidates(club: str, kit: str, slot: str | None = None, on: date | None = Query(None),
               session: Session = Depends(get_session)) -> dict:
    reg = current_registry(session)
    if reg.club(club, on) is None:
        raise HTTPException(status_code=404, detail=f"No club pack '{club}' valid on {on or 'today'}")
    return {"club": club, "kit": kit, "slot": slot, "on": on,
            "brands": reg.candidates(club, kit, slot=slot, on=on)}


@router.post("/clubs", status_code=201)
def upload_club_pack(file: UploadFile = File(...), session: Session = Depends(get_session)):
    """Zip with club.yaml + the kit pictures and logos it names."""
    settings = get_settings()
    storage = get_storage()
    incoming = storage.local_path(f"registry/_incoming/{uuid.uuid4().hex}")
    zip_path = incoming.with_suffix(".zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zip_path.open("wb") as out:
            shutil.copyfileobj(file.file, out, length=1024 * 1024)
        try:
            yaml_path = onboard.unpack_zip(
                zip_path, incoming, int(settings.registry_pack_max_mb * 2**20),
                settings.registry_pack_max_files)
            pack, issues = onboard.check_club(current_registry(session), yaml_path)
        except onboard.PackRejected as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        if onboard.has_error(issues):
            return JSONResponse(status_code=422, content={"club": pack.club,
                                                          "issues": _issues(issues)})
        final_key = f"registry/{pack.league}/{pack.club}/{pack.valid_from.isoformat()}"
        final = storage.local_path(final_key)
        root = storage.local_path("registry").resolve()
        if not final.resolve().is_relative_to(root):      # ids are validated; belt and braces
            raise HTTPException(status_code=400, detail="league/club id không hợp lệ")
        if final.exists():              # left by an upload that failed before its DB row
            shutil.rmtree(final)
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(yaml_path.parent), str(final))
        RegistryRepository(session).add(
            "club", pack.club, pack.league, pack.model_dump(mode="json"),
            valid_from=pack.valid_from, files_key=f"{final_key}/{yaml_path.name}")
        return {"club": pack.club, "validFrom": pack.valid_from, "issues": _issues(issues)}
    finally:
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(incoming, ignore_errors=True)


@router.post("/fixtures", status_code=201)
def upload_fixtures(pack: FixturePack, session: Session = Depends(get_session)):
    """Fixture pack as JSON; replaces an earlier upload for the same league season."""
    issues = onboard.check_fixtures(current_registry(session), pack)
    if onboard.has_error(issues):
        return JSONResponse(status_code=422, content={"issues": _issues(issues)})
    RegistryRepository(session).replace_fixtures(
        f"{pack.league}:{pack.season}", pack.league, pack.model_dump(mode="json"))
    return {"fixtures": len(pack.fixtures), "issues": _issues(issues)}
