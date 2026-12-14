"""design/17: commercial insights. All figures here are invented; the real
benchmarks are confidential data outside git."""
from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.db.base import init_db, session_scope
from app.db.repository import AnalysisRepository, JobRepository
from app.main import create_app
from app.pipeline import commercial, season
from app.pipeline.benchmarks import Benchmarks, load_benchmarks

BENCH = Benchmarks.model_validate({
    "currency": "GBP",
    "sources": {"a": {"title": "Test report"}},
    "media_values": {"source": "a", "period": "S1", "assets": {
        "shirt_front": {"average": 300, "max": 900}, "back_upper": {"average": 100}}},
    "fee_ratio": {"source": "a", "low_fee": 4, "high_fee": 2},
    "fees": {"source": "a", "positions": {"shirt_front": {"values": [10, 20, 60]}}},
    "audiences": [
        {"competition": "Cup", "season": "2024", "average": 50},
        {"competition": "Cup", "season": "2025", "average": 100},
        {"competition": "Cup", "season": "2025", "channel": "BBC", "average": 400}],
})
PLACEMENTS = {"front_co": ["chest_main"], "back_co": ["back_upper"], "maker": ["chest_upper_centre", "sock_lower"],
              "crest": ["chest_upper_l"]}
ZONES = {"chest_main": ["chest-center"], "chest_upper_centre": ["chest-center"], "back_upper": ["back-top"],
         "sock_lower": ["sock-l", "sock-r"]}


def _logo(brand: str, quality: float, emv: float) -> dict:
    return {"name": brand, "class": brand, "qualityExposureSeconds": quality, "emvUsd": emv,
            "totalExposureSeconds": 10.0, "screenSeconds": 12.0}


def _fact(brand: str, t: float, zone: str | None = None, size: float = 0.1, dur: float = 0.5) -> dict:
    return {"t": t, "brandKey": brand, "zone": zone, "size": size, "pos": 1.0, "clarity": 1.0, "obb": 1.0,
            "durSec": dur}


def _result(logos: list[dict], audience: int = 1000, source: str = "BARB", **extra) -> dict:
    return {"logos": logos, "totalEmvUsd": sum(x["emvUsd"] for x in logos), "videoDurationSeconds": 6000,
            "metadata": {"audienceSize": audience, "audienceSource": source, "currency": "GBP"}, **extra}


def _by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows}


# ── one match ────────────────────────────────────────────────────────────

def test_assets_plus_unplaced_brands_keep_the_analysis_total():
    res = _result([_logo("front_co", 6, 60), _logo("back_co", 2, 20), _logo("maker", 2, 20), _logo("stranger", 1, 10)])
    facts = [_fact("maker", 0, "chest-center"), _fact("maker", 1, "sock-l"), _fact("maker", 2, "sock-r")]
    rows, unplaced = commercial.asset_rows(res, facts, PLACEMENTS, ZONES)
    assert sum(r["value"] for r in rows if r["value"]) + unplaced[0]["value"] == pytest.approx(110, abs=0.02)
    assert [u["key"] for u in unplaced] == ["stranger"]
    got = _by_id(rows)
    # pose splits only the brand printed twice: 1 of its 3 samples on the chest
    assert got["manufacturer"]["value"] == pytest.approx(20 / 3, abs=0.01)
    assert got["socks"]["value"] == pytest.approx(40 / 3, abs=0.01)
    assert "crest" not in {c["key"] for r in rows for c in r["brands"]}


def test_a_single_asset_brand_stays_on_its_asset_whatever_pose_says():
    rows, _ = commercial.asset_rows(_result([_logo("back_co", 2, 20)]), [_fact("back_co", 0, "chest-center")],
                                    PLACEMENTS, ZONES)
    assert _by_id(rows)["back_upper"]["value"] == 20


def test_a_brand_printed_twice_is_seen_only_where_pose_put_it():
    rows, _ = commercial.asset_rows(_result([_logo("maker", 2, 20)]), [_fact("maker", 0, "chest-center")],
                                    PLACEMENTS, ZONES)
    got = _by_id(rows)
    assert got["manufacturer"]["seen"] and not got["socks"]["seen"] and got["socks"]["value"] is None


def test_clips_get_figures_but_no_price_advice():
    rows, _ = commercial.asset_rows(_result([_logo("front_co", 1, 1), _logo("back_co", 1, 1)]), [], PLACEMENTS, ZONES)
    commercial.add_benchmarks(rows, BENCH, {}, "GBP")
    clip, full = (" ".join(commercial.asset_insights(rows, f)) for f in (False, True))
    assert "2.0x" in clip and "renewal" not in clip and "renewal" in full


def test_split_without_pose_is_even_and_flagged():
    rows, _ = commercial.asset_rows(_result([_logo("maker", 2, 20)]), [_fact("maker", 0, None)], PLACEMENTS, ZONES)
    got = _by_id(rows)
    assert got["socks"]["value"] == got["manufacturer"]["value"] == 10
    assert got["socks"]["splitEstimated"]


def test_shares_exist_without_an_audience_but_money_does_not():
    rows, _ = commercial.asset_rows(_result([_logo("front_co", 3, 0), _logo("back_co", 1, 0)], audience=0), [],
                                    PLACEMENTS, ZONES)
    commercial.add_benchmarks(rows, BENCH, {}, "GBP")
    front = _by_id(rows)["shirt_front"]
    assert front["sharePct"] == 75 and front["shareIndex"] == 100
    assert front["value"] is None


def test_never_detected_is_empty_not_zero_and_gives_no_advice():
    rows, _ = commercial.asset_rows(_result([_logo("front_co", 3, 30)]), [_fact("front_co", 0)], PLACEMENTS, ZONES)
    commercial.add_benchmarks(rows, BENCH, {}, "GBP")
    back = _by_id(rows)["back_upper"]
    assert not back["seen"] and back["value"] is None
    assert not [s for s in commercial.asset_insights(rows, True) if "Upper back" in s]
    assert any("Upper back" in g for g in commercial.match_gaps(_result([]), "full_match", rows))


def test_share_index_ignores_scale_and_money():
    """Same spread over the kit at 100x the exposure = same index."""
    def index(k):
        rows, _ = commercial.asset_rows(_result([_logo("front_co", 1 * k, k), _logo("back_co", 1 * k, k)]), [],
                                        PLACEMENTS, ZONES)
        commercial.add_benchmarks(rows, BENCH, {}, "GBP")
        return {r["id"]: r["shareIndex"] for r in rows}

    assert index(1) == index(100)
    assert index(1)["back_upper"] == 200 and index(1)["shirt_front"] == 67
    assert index(1)["socks"] is None  # not in the report


def test_execution_counts_time_once_and_does_not_depend_on_sampling():
    def execution(fps):
        dt, n = 1 / fps, 4 * fps
        facts = [_fact("front_co", i * dt, dur=dt) for i in range(n)]
        facts += [_fact("front_co", i * dt, dur=dt) for i in range(n)]              # a second player
        facts += [_fact("back_co", i * dt, dur=dt) for i in range(n // 2)]          # first half only
        rows, _ = commercial.asset_rows(_result([_logo("front_co", 1, 1)]), facts, PLACEMENTS, ZONES)
        r = _by_id(rows)["shirt_front"]
        return {k: r[k] for k in ("screenSeconds", "soloPct", "otherBrands", "logoSizePct")}

    assert execution(2) == execution(10) == {"screenSeconds": 4.0, "soloPct": 50.0, "otherBrands": 0.5,
                                             "logoSizePct": 1.0}


def test_fees_rank_and_currency():
    def front(currency):
        rows, _ = commercial.asset_rows(_result([_logo("front_co", 1, 100)]), [], PLACEMENTS, ZONES)
        commercial.add_benchmarks(rows, BENCH, {"shirt_front": 30}, currency)
        return _by_id(rows)["shirt_front"]

    r = front("GBP")
    assert (r["feeVsMedianPct"], r["feeRank"]) == (50, 2)
    assert r["feeMarket"]["mean"] == 30 and r["feeMarket"]["clubs"] == 3
    assert front("USD")["feeVsMedianPct"] is None


def test_audience_reference_prefers_the_channel_then_the_season():
    assert BENCH.audience_for("cup", "2025", "BBC Two").average == 400
    assert BENCH.audience_for("Cup", "2025", "Sky").average == 100
    assert BENCH.audience_for("Cup", "2031").season == "2025"
    assert BENCH.audience_for("Friendly", "2025") is None


# ── season ───────────────────────────────────────────────────────────────

def _entry(i: int, *, audience=1000, kind="full_match", value=100.0, usable=True, info=None, **over) -> dict:
    rows = [{"id": "shirt_front", "label": "Front of shirt", "spaces": 1, "seen": True, "qualitySeconds": value / 10,
             "screenSeconds": 10.0, "otherBrands": 1.0, "value": value,
             "brands": [{"key": "front_co", "name": "Front Co", "seen": True}]}]
    return {"id": f"a{i}", "eventName": f"Match {i}", "videoName": f"v{i}.mp4", "kit": "home", "placement": "TV",
            "analyzedAt": f"2026-01-{i + 1:02d}", "duration": 6000.0 if kind == "full_match" else 26.0, "kind": kind,
            "info": info if info is not None else {"season": "2026", "round": str(i)}, "audience": audience,
            "audienceUsable": usable, "currency": "GBP", "value": value, "assets": rows, **over}


def _season(entries, n=None, **kw):
    return season.season_summary(entries, BENCH, {"seasonMatches": n, "fees": {}}, "GBP", **kw)


def test_projection_is_the_full_match_average_times_the_broadcasts():
    s = _season([_entry(1, value=100), _entry(2, value=300), _entry(3, kind="clip", value=9999)], n=10)
    r = s["assets"][0]
    assert (r["value"], r["bestMatchValue"], r["seasonValue"]) == (200, 300, 2000)
    assert r["seasonFeeRange"] == {"min": 500, "max": 1000}


def test_clips_give_shares_but_never_money():
    s = _season([_entry(1, kind="clip")], n=10)
    assert s["basis"] == "clips" and s["assets"][0]["sharePct"] == 100
    assert s["assets"][0]["value"] is None and s["assets"][0]["seasonValue"] is None


def test_reruns_and_cuts_of_one_match_count_once():
    info = {"season": "2026", "matchDate": "2026-03-01", "opponent": "Leeds"}
    s = _season([_entry(1, info=info), _entry(2, info={**info, "opponent": "leeds "}, kind="clip"),
                 _entry(3, info={}), _entry(4, info={}, videoName="v3.mp4")])
    assert s["coverage"]["matches"] == 2 and s["coverage"]["duplicates"] == 2
    assert s["coverage"]["fullMatches"] == 2                      # the longest cut is kept


def test_unsourced_audience_is_left_out_of_audience_and_money():
    s = _season([_entry(1, audience=1000, value=100), _entry(2, audience=2_400_000, value=240_000, usable=False)])
    assert s["audience"]["average"] == 1000 and s["assets"][0]["value"] == 100
    assert s["coverage"]["noAudienceSource"] == 1


def test_year_on_year_and_results():
    old = [_entry(i, audience=500, value=50, info={"matchDate": f"2025-03-0{i}", "opponent": f"o{i}"}) for i in (1, 2)]
    new = [_entry(3, audience=1500, info={"season": "2026", "round": "2", "result": "W"}),
           _entry(4, audience=500, info={"season": "2026", "round": "1", "result": "L"})]
    s = _season(old + new, season="2026")
    assert s["seasons"] == ["2026", "2025"]
    assert (s["audience"]["average"], s["audience"]["changePct"]) == (1000, 100)
    assert s["assets"][0]["changePct"] == 100
    assert [m["round"] for m in s["audience"]["byRound"]] == ["1", "2"]
    assert {g["name"]: g["averageAudience"] for g in s["byResult"]} == {"W": 1500, "L": 500}


def test_no_matches_at_all_is_not_an_error():
    s = _season([])
    assert s["assets"] == [] and s["audience"]["average"] is None and s["insights"] == []


# ── benchmark file ───────────────────────────────────────────────────────

def test_benchmark_file_missing_or_broken(tmp_path):
    assert load_benchmarks(tmp_path / "none.yaml") == (None, None)
    bad = tmp_path / "bad.yaml"
    bad.write_text("sources: {}\nfees: {source: a}\n", encoding="utf-8")
    bench, error = load_benchmarks(bad)
    assert bench is None and "bad.yaml" in error


def test_asset_slots_exist_in_the_registry():
    from app.config import REGISTRY_DIR, get_settings
    from app.generic.registry import load_registry

    reg = load_registry(REGISTRY_DIR)
    club = reg.club(get_settings().commercial_club)
    slots = reg.slots_for(club)
    assert {s for _, _, ss in commercial.ASSETS for s in ss} <= set(slots)
    # every sponsor on the kit plan has at least one asset to be reported under
    sold = {s for _, _, ss in commercial.ASSETS for s in ss}
    for key, b in club.brands.items():
        if b.kind != "club_badge":
            assert all(set(ss) & sold for ss in b.slots.values()), key


# ── API ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def client(tmp_path, monkeypatch):
    from app.pipeline import benchmarks

    monkeypatch.setattr(benchmarks, "benchmarks_path", lambda: tmp_path / "kit_benchmarks.yaml")
    init_db()
    with TestClient(create_app()) as c:
        c.bench_file = tmp_path / "kit_benchmarks.yaml"
        yield c


def _store(aid: str, kit: str = "home") -> None:
    res = {"id": aid, "eventName": "Test", "videoName": f"{aid}.mp4",
           **_result([_logo("top_notch", 3, 30), _logo("mcp", 1, 10)])}
    with session_scope() as s:
        AnalysisRepository(s).create(res, facts=[_fact("top_notch", 0.0), _fact("mcp", 0.0)])
        job = JobRepository(s).create(event_name="Test", video_name=f"{aid}.mp4", storage_key="k", kit=kit,
                                      audience_size=1000, placement_type="TV", cpm_base=1.0)
        JobRepository(s).mark_done(job.id, aid)


def test_match_endpoint_with_and_without_the_benchmark_file(client):
    _store("commercial01")
    d = client.get("/api/analyses/commercial01/commercial").json()
    got = _by_id(d["assets"])
    assert got["shirt_front"]["sharePct"] == 75 and got["shirt_front"]["league"] is None
    assert d["benchmark"] == {"available": False, "error": None}
    client.bench_file.write_text(BENCH.model_dump_json(), encoding="utf-8")     # JSON is YAML
    d = client.get("/api/analyses/commercial01/commercial").json()
    assert _by_id(d["assets"])["shirt_front"]["shareIndex"] == 100 and d["benchmark"]["available"]
    assert client.get("/api/analyses/nope/commercial").status_code == 404


def test_match_info_moves_a_match_into_its_season(client):
    _store("commercial02")
    r = client.put("/api/analyses/commercial02/match-info",
                   json={"matchDate": "2031-04-05", "competition": "Cup", "opponent": "Leeds", "result": "W"})
    assert r.status_code == 200 and r.json()["season"] == "2031"
    s = client.get("/api/commercial/season", params={"season": "2031", "competition": "Cup"}).json()
    assert [m["analysisId"] for m in s["audience"]["byRound"]] == ["commercial02"]
    assert s["coverage"]["matches"] == 1
    assert client.put("/api/analyses/commercial02/match-info", json={"result": "X"}).status_code == 422
    assert client.put("/api/analyses/nope/match-info", json={}).status_code == 404


def test_commercial_settings_round_trip(client):
    r = client.put("/api/settings/commercial", json={"seasonMatches": 27, "fees": {"shirt_front": 100, "socks": 0}})
    assert r.json() == {"seasonMatches": 27, "fees": {"shirt_front": 100}}
    assert client.get("/api/settings/commercial").json() == r.json()
    assert client.put("/api/settings/commercial", json={"fees": {"hat": 1}}).status_code == 422
    client.put("/api/settings/commercial", json={})


def test_legacy_jobs_table_gets_match_info(tmp_path, monkeypatch):
    from app.db import base

    db = tmp_path / "legacy.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE jobs (id VARCHAR(32) PRIMARY KEY, status VARCHAR(16))")
    con.execute("INSERT INTO jobs VALUES ('j1', 'done')")
    con.commit()
    con.close()
    monkeypatch.setattr(base, "engine", create_engine(f"sqlite:///{db}"))
    base.init_db()
    assert sqlite3.connect(db).execute("SELECT match_info FROM jobs").fetchone() == (None,)
