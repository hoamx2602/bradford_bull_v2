"""design/19: sections drawn on the kit picture and their figures in percent."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import REGISTRY_DIR, get_settings
from app.db.base import init_db, session_scope
from app.db.repository import AnalysisRepository, JobRepository, SettingsRepository
from app.generic.registry import load_registry
from app.generic.registry.schema import KitLayout
from app.main import create_app
from app.pipeline import kit_map
from app.pipeline.benchmarks import Benchmarks

PLACEMENTS = {"front_co": ["chest_main"], "back_co": ["back_upper"], "left_co": ["shorts_back_l"],
              "right_co": ["shorts_back_r"], "maker": ["chest_upper_centre", "sock_lower"]}
ZONES = {"chest_upper_centre": ["chest-center"], "sock_lower": ["sock-l", "sock-r"]}
BOX = (0.1, 0.1, 0.2, 0.2)


def _sec(name: str, *slots: str) -> dict:
    return {"name": name, "box": BOX, "slots": list(slots)}


def _result(duration: float = 100.0, **quality: float) -> dict:
    return {"videoDurationSeconds": duration, "metadata": {},
            "logos": [{"name": b, "class": b, "qualityExposureSeconds": q, "totalExposureSeconds": q}
                      for b, q in quality.items()]}


def _fact(brand: str, t: float, zone: str | None = None) -> dict:
    return {"t": t, "brandKey": brand, "zone": zone, "size": 0.1, "pos": 1.0, "clarity": 1.0, "obb": 1.0, "durSec": 0.5}


def _shares(result, sections, facts=()):
    return kit_map.section_shares(result, list(facts), sections, PLACEMENTS, ZONES)


def _rows(share: float | None, seen: bool = True) -> dict[str, dict]:
    return {"front": {"brands": [], "seen": seen, "sharePct": share, "soloPct": None, "onScreenPct": None}}


def _build(matches, reference, single=True, league=None):
    return kit_map.build([_sec("Front", "chest_main")], matches, reference=reference, league=league or {},
                         single=single)[0]


# ── figures ──────────────────────────────────────────────────────────────

def test_a_share_is_of_the_whole_kit_whatever_else_is_drawn():
    res = _result(front_co=6, back_co=3, left_co=1)
    alone = _shares(res, [_sec("Jersey Front", "chest_main")])
    both = _shares(res, [_sec("Jersey Front", "chest_main"), _sec("Jersey Back", "back_upper")])
    assert alone["jersey front"]["sharePct"] == both["jersey front"]["sharePct"] == 60


def test_a_section_can_hold_several_positions_or_none():
    got = _shares(_result(front_co=6, left_co=1, right_co=3), [_sec("Shorts", "shorts_back_l", "shorts_back_r"),
                                                             _sec("For sale")])
    assert got["shorts"]["sharePct"] == 40 and len(got["shorts"]["brands"]) == 2
    assert "for sale" not in got
    row = kit_map.build([_sec("For sale")], [got], reference=[], league={}, single=True)[0]
    assert row["sharePct"] is None and not row["seen"]


def test_a_brand_printed_twice_keeps_its_undrawn_part_out_of_the_drawn_section():
    facts = [_fact("maker", 0, "chest-center"), _fact("maker", 1, "sock-l"), _fact("maker", 2, "sock-r"),
             _fact("maker", 3, "sock-l")]
    got = _shares(_result(maker=4, front_co=4), [_sec("Kit Maker", "chest_upper_centre")], facts)
    assert got["kit maker"]["sharePct"] == 12.5            # a quarter of the maker's half


def test_on_screen_is_a_share_of_the_video():
    got = _shares(_result(duration=10, front_co=1), [_sec("Front", "chest_main")], [_fact("front_co", t) for t in (0, 1)])
    assert got["front"]["onScreenPct"] == 10


def test_match_against_the_other_matches():
    r = _build([_rows(30.0)], [_rows(10.0), _rows(20.0)])
    assert (r["sharePct"], r["averagePct"], r["maxPct"], r["changePct"]) == (30, 15, 20, 100)
    r = _build([_rows(30.0)], [])
    assert r["sharePct"] == 30 and r["averagePct"] is None and r["changePct"] is None


def test_season_average_best_and_change_on_the_season_before():
    r = _build([_rows(10.0), _rows(20.0)], [_rows(30.0)], single=False)
    assert (r["sharePct"], r["averagePct"], r["maxPct"], r["changePct"]) == (15, 15, 20, -50)


def test_no_change_from_next_to_nothing_and_none_for_a_section_never_seen():
    assert _build([_rows(5.0)], [_rows(0.1)])["changePct"] is None
    r = _build([_rows(0.0, seen=False)], [_rows(20.0)], league={"front": -100})
    assert r["sharePct"] is None and r["changePct"] is None and r["leagueChangePct"] is None


def test_league_comparison_only_for_a_whole_position():
    bench = Benchmarks.model_validate({"sources": {"a": {"title": "t"}}, "media_values": {
        "source": "a", "period": "p", "assets": {"shirt_front": {"average": 50}, "shorts_back_leg": {"average": 50}}}})
    assets = [[{"id": "shirt_front", "qualitySeconds": 3.0}, {"id": "shorts_back_leg", "qualitySeconds": 1.0}]]
    secs = [_sec("Front", "chest_main"), _sec("Left leg", "shorts_back_l"), _sec("Back", "back_upper")]
    assert kit_map.league_change(secs, assets, PLACEMENTS, bench) == {"front": 50}
    whole = [_sec("Legs", "shorts_back_l", "shorts_back_r")]
    assert kit_map.league_change(whole, assets, PLACEMENTS, bench) == {"legs": -50}
    assert kit_map.league_change(secs, assets, PLACEMENTS, None) == {}


# ── layouts ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sections", [
    [_sec("Front", "chest_main"), _sec("Other", "chest_main")],             # counted twice
    [_sec("Front", "chest_main"), _sec(" front ", "back_upper")],           # one name, two boxes
    [{"name": "", "box": BOX}],
    [{"name": "Out", "box": (0.9, 0.1, 0.2, 0.2)}],
    [{"name": "Flat", "box": (0.1, 0.1, 0.0, 0.2)}]])
def test_bad_layouts_are_refused(sections):
    with pytest.raises(ValidationError):
        KitLayout.model_validate({"sections": sections})


def test_shipped_kits_draw_every_sponsor_position():
    club = load_registry(REGISTRY_DIR).club(get_settings().commercial_club)
    for kid, kit in club.kits.items():
        printed = {s for b in club.brands.values() if b.kind != "club_badge" for s in b.slots.get(kid, [])}
        assert {s for sec in kit.layout.sections for s in sec.slots} == printed, kid


# ── API ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def client(tmp_path, monkeypatch):
    from app.pipeline import benchmarks

    monkeypatch.setattr(benchmarks, "benchmarks_path", lambda: tmp_path / "none.yaml")
    init_db()
    with session_scope() as s:
        SettingsRepository(s).set_kit_layout("other/2020-01-01/home", {"sections": []})
    with TestClient(create_app()) as c:
        yield c


def _store(aid: str, kit: str = "home", model: str = "m1", season: str = "2041", **quality: float) -> None:
    res = {"id": aid, "eventName": aid, "videoName": f"{aid}.mp4", "totalEmvUsd": 0, "detector": {"sha256": model},
           "matchInfo": {"season": season, "round": aid}, **_result(6000, **quality)}
    with session_scope() as s:
        AnalysisRepository(s).create(res, facts=[_fact(b, 0.0) for b in quality])
        job = JobRepository(s).create(event_name=aid, video_name=f"{aid}.mp4", storage_key="k", kit=kit,
                                      audience_size=0, placement_type="TV", cpm_base=1.0)
        JobRepository(s).mark_done(job.id, aid)


def _front(doc: dict) -> dict:
    return next(x for x in doc["kitMap"]["sections"] if x["name"] == "Jersey Front")


def test_draw_save_and_reset(client):
    kits = client.get("/api/kits").json()["kits"]
    url = f"/api/kits/{kits[0]['validFrom']}/home"
    before = client.get(url).json()
    assert not before["custom"] and before["sections"]
    assert "chest_main" in {p["slot"] for p in before["placements"]}
    assert client.get(f"{url}/picture").headers["content-type"] == "image/jpeg"

    _store("kitmap01", top_notch=3, mcp=1)
    mine = {"view": [0, 0, 1, 1], "sections": [{"name": "Big one", "box": [0.1, 0.1, 0.2, 0.2], "slots": ["chest_main"]}]}
    assert client.put(url, json=mine).json()["custom"]
    m = client.get("/api/analyses/kitmap01/commercial").json()["kitMap"]
    assert [(x["name"], x["sharePct"]) for x in m["sections"]] == [("Big one", 75)]
    assert client.put(url, json={"sections": [{"name": "X", "box": [0, 0, 1, 1], "slots": ["hat"]}]}).status_code == 422
    assert client.delete(url).json() == before
    assert client.get("/api/kits/1999-01-01/home").status_code == 404


def test_each_match_shows_its_own_kit_and_compares_like_with_like(client):
    _store("kitmap11", model="k1", top_notch=3, mcp=1)
    _store("kitmap12", model="k1", top_notch=1, mcp=1)
    _store("kitmap13", model="k1", kit="away", floor_tonic=9, mcp=1)
    _store("kitmap14", model="k2", top_notch=9, mcp=1)            # another detector: not comparable
    d = client.get("/api/analyses/kitmap11/commercial").json()
    f = _front(d)
    assert d["kitMap"]["kit"] == "home" and d["kitMap"]["referenceMatches"] == 1 and d["kitMap"]["otherModel"] >= 1
    assert (f["sharePct"], f["averagePct"], f["changePct"]) == (75, 50, 50)
    away = client.get("/api/analyses/kitmap13/commercial").json()
    assert away["kitMap"]["kit"] == "away" and _front(away)["brands"][0]["key"] == "floor_tonic"


def test_season_map_per_kit(client):
    for aid, q in (("kitmap21", 3), ("kitmap22", 1)):
        _store(aid, model="s1", season="2051", top_notch=q, mcp=1)
    _store("kitmap23", model="s1", season="2050", top_notch=1, mcp=3)
    _store("kitmap24", model="s1", season="2051", kit="away", floor_tonic=1)
    d = client.get("/api/commercial/season", params={"season": "2051"}).json()
    f = _front(d)
    assert d["kitMap"]["kit"] == "home" and d["kitMap"]["matches"] == 2
    assert (f["averagePct"], f["maxPct"], f["changePct"]) == (62.5, 75, 150)
    d = client.get("/api/commercial/season", params={"season": "2051", "kit": "away"}).json()
    assert d["kitMap"]["kit"] == "away" and _front(d)["sharePct"] == 100
