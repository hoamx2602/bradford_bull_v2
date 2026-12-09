"""Design/11 Phase 3a: onboarding a Club Pack and a Fixture pack through the API.

Uploads go against the real league pack in registry/ (super_league); the DB and
storage are the throwaway ones from conftest.
"""
from __future__ import annotations

import io
import zipfile

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app

CLUB = {
    "club": "test_rhinos", "name": "Test Rhinos", "league": "super_league", "season": "2026",
    "valid_from": "2026-02-01", "placements_source": "club_confirmed",
    "kits": {"home": {"images": [{"file": "kits/home.png", "views": ["front", "back"]}]}},
    "brands": {"acme": {"name": "Acme", "logos": ["logos/acme.png"],
                        "slots": {"home": ["chest_main"]}}},
}


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 90, 200)).save(buf, format="PNG")
    return buf.getvalue()


def _zip(club: dict, folder: str = "", extra: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{folder}club.yaml", yaml.safe_dump(club))
        zf.writestr(f"{folder}kits/home.png", _png())
        zf.writestr(f"{folder}logos/acme.png", _png())
        zf.writestr("__MACOSX/._club.yaml", b"junk")          # Finder zips carry these
        for name, data in (extra or {}).items():
            zf.writestr(name, data)
    return buf.getvalue()


def _post(client, data: bytes):
    return client.post("/api/registry/clubs", files={"file": ("pack.zip", data, "application/zip")})


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def test_upload_valid_pack_then_query_it(client):
    r = _post(client, _zip(CLUB, folder="Test Rhinos pack/"))
    assert r.status_code == 201, r.text
    assert {i["code"] for i in r.json()["issues"]} <= {"area_unknown"}
    listing = client.get("/api/registry").json()
    clubs = {c["club"]: c for c in listing["clubs"]}
    assert clubs["test_rhinos"]["versions"][0]["origin"] == "upload"
    assert clubs["bradford_bulls"]["versions"][0]["origin"] == "git"
    cands = client.get("/api/registry/clubs/test_rhinos/candidates", params={"kit": "home"}).json()
    assert cands["brands"] == {"acme": ["chest_main"], "super_league_badge": ["sleeve_r"]}
    # the stored files are found again for validation after the move
    issues = client.get("/api/registry/validate").json()["issues"]
    assert not [i for i in issues if "test_rhinos" in i["where"] and i["level"] == "error"]


def test_same_version_again_is_rejected(client):
    r = _post(client, _zip(CLUB))
    if r.status_code == 201:           # this test ran first: upload once more
        r = _post(client, _zip(CLUB))
    assert r.status_code == 422
    assert "duplicate_version" in {i["code"] for i in r.json()["issues"]}


def test_pack_with_errors_is_rejected_with_every_issue(client):
    bad = yaml.safe_load(yaml.safe_dump(CLUB))
    bad["valid_from"] = "2026-03-01"
    bad["brands"]["acme"]["slots"] = {"home": ["chest_mian", "sleeve_r"]}
    r = _post(client, _zip(bad))
    assert r.status_code == 422
    codes = {i["code"] for i in r.json()["issues"]}
    assert {"slot_unknown", "mandatory_slot_taken"} <= codes


@pytest.mark.parametrize("name", ["../escape.png", "/abs/escape.png"])
def test_unsafe_zip_paths_are_refused(client, name):
    r = _post(client, _zip(CLUB, extra={name: b"x"}))
    assert r.status_code == 400
    assert "không an toàn" in r.json()["detail"]


def test_not_a_zip_or_no_yaml(client):
    assert _post(client, b"plain text").status_code == 400
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("logos/a.png", _png())
    assert _post(client, buf.getvalue()).status_code == 400


def test_fixture_pack(client):
    good = {"league": "super_league", "season": "2026", "fixtures": [
        {"id": "r1", "date": "2026-02-14", "league": "super_league",
         "home": {"club": "test_rhinos", "kit": "home"},
         "away": {"club": "bradford_bulls", "kit": "away"}}]}
    _post(client, _zip(CLUB))          # make sure the club exists whatever the test order
    r = client.post("/api/registry/fixtures", json=good)
    assert r.status_code == 201, r.text
    bad = yaml.safe_load(yaml.safe_dump(good))
    bad["fixtures"][0]["away"]["kit"] = "third"
    r = client.post("/api/registry/fixtures", json=bad)
    assert r.status_code == 422
    assert r.json()["issues"][0]["code"] == "kit_unknown"


def _logo_png() -> bytes:
    buf = io.BytesIO()
    im = Image.new("RGBA", (60, 24), (0, 0, 0, 0))
    im.paste((230, 30, 30, 255), (6, 6, 54, 18))
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_upload_builds_artefacts_and_they_can_be_rebuilt(client):
    club = yaml.safe_load(yaml.safe_dump(CLUB))
    club["club"], club["valid_from"] = "artefact_rhinos", "2026-04-01"
    club["brands"]["acme"]["logos"] = ["logos/acme_mark.png"]
    r = _post(client, _zip(club, extra={"logos/acme_mark.png": _logo_png()}))
    assert r.status_code == 201, r.text
    assert r.json()["artefacts"] == "building"
    st = client.get("/api/registry/clubs/artefact_rhinos/artefacts").json()   # background ran
    assert st["status"] == "ready", st
    assert st["summary"]["renders"]["acme"] > 0
    assert set(st["kitColours"]) == {"home"}
    img = client.get("/api/registry/clubs/artefact_rhinos/artefacts/review.jpg")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.post("/api/registry/clubs/artefact_rhinos/artefacts").status_code == 202
    assert client.get("/api/registry/clubs/artefact_rhinos/artefacts").json()["status"] == "ready"
    assert client.get("/api/registry/clubs/nobody/artefacts").status_code == 404


def test_a_second_build_request_does_not_start_a_second_build(client, monkeypatch):
    from app.api import routes_registry as rr

    started = []
    monkeypatch.setattr(rr, "_build", lambda entry: started.append(entry))   # never finishes
    entry = rr.current_registry(next(rr.get_session())).club_entry("bradford_bulls")
    assert rr._claim(entry)                       # a build is already running
    try:
        r = client.post("/api/registry/clubs/bradford_bulls/artefacts")
        assert r.status_code == 202 and r.json()["status"] == "building"
        assert started == []
        assert client.get("/api/registry/clubs/bradford_bulls/artefacts").json()["status"] == "building"
    finally:
        rr._BUILDING.discard(rr._artefact_dir(entry))


def test_a_failed_build_is_reported_and_a_rebuild_clears_it(client, monkeypatch):
    from app.api import routes_registry as rr
    from app.generic import artefacts as art

    club = yaml.safe_load(yaml.safe_dump(CLUB))
    club["club"], club["valid_from"] = "failing_rhinos", "2026-05-01"
    club["brands"]["acme"]["logos"] = ["logos/acme_mark.png"]
    real = art.build_artefacts

    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(rr.artefacts, "build_artefacts", boom)
    assert _post(client, _zip(club, extra={"logos/acme_mark.png": _logo_png()})).status_code == 201
    st = client.get("/api/registry/clubs/failing_rhinos/artefacts").json()
    assert st["status"] == "failed" and "disk full" in st["error"]
    monkeypatch.setattr(rr.artefacts, "build_artefacts", real)
    client.post("/api/registry/clubs/failing_rhinos/artefacts")
    st = client.get("/api/registry/clubs/failing_rhinos/artefacts").json()
    assert st["status"] == "ready", st
