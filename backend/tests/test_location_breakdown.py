"""Design/05 Z1: a location owns the detections of its own brand, not its pose anchor."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.pipeline.location_breakdown import compute_location_ai_percentages, compute_location_detail

ALL = ["size", "position", "clarity", "obb", "durationWeight"]


def _f(t, brand, zone, size=0.1):
    return {"t": t, "zone": zone, "brandKey": brand, "size": size, "pos": 1.0, "clarity": 1.0,
            "obb": 1.0, "durSec": 0.5}


def test_location_counts_its_brand_wherever_pose_put_it_and_nothing_else():
    facts = [_f(0.0, "bartercard", "sleeve-l"), _f(0.5, "bartercard", "shoulder-l"),
             _f(0.0, "romantica", "shoulder-l"), _f(0.5, "mcp", "shoulder-l")]
    brands = {"sleeve-3": "bartercard", "chest": "romantica", "top-back": "mcp", "collar": None}
    anchors = {"sleeve-3": "shoulder-l", "chest": "chest-r", "top-back": "back-top", "collar": "back-top"}
    d = compute_location_detail(facts, ALL, brands, anchors)
    assert d["sleeve-3"]["detections"] == 2           # both Bartercard, incl. the one off-anchor
    assert d["chest"]["detections"] == 1 and d["top-back"]["detections"] == 1
    assert "collar" not in d                          # no sponsor -> no share
    pct = compute_location_ai_percentages(d)
    assert sum(pct.values()) == pytest.approx(100.0)


def test_brand_keys_are_normalised_through_aliases():
    d = compute_location_detail([_f(0.0, "romantica_home", "chest-r"), _f(0.5, "acs_group", "back-lower")],
                                ALL, {"chest": "romatica", "bottom": "asc_group"},
                                {"chest": "chest-r", "bottom": "back-lower"})
    assert d["chest"]["detections"] == 1 and d["bottom"]["detections"] == 1


def test_brand_at_several_locations_is_split_by_anchor():
    facts = [_f(0.0, "ellgren", "chest-center"), _f(0.5, "ellgren", "sock-l"), _f(1.0, "ellgren", "sock-l")]
    d = compute_location_detail(facts, ALL, {"chest": "ellgren", "sock": "ellgren"},
                                {"chest": "chest-center", "sock": "sock-l"})
    assert d["chest"]["detections"] == 1 and d["sock"]["detections"] == 2


def test_excel_detail_sheet_reads_location_detail():
    from openpyxl import load_workbook
    import io

    from app.api.xlsx_export import build_location_workbook

    detail = compute_location_detail([_f(0.0, "klg", "abdomen")], ALL, {"tbs": "klg"}, {"tbs": "shorts-back"})
    rows = [{"locationId": "tbs", "locationName": "Top Back Shorts", "anchorId": "shorts-back", "brandKey": "klg",
             "logo": "KLG", "humanPercentage": 5.0, "aiPercentage": 100.0, "aiAdjusted": 100.0, "visibility": 1.0,
             "onScreenSeconds": 0.5, "humanAiPercentage": None, "notes": ""}]
    analysis = SimpleNamespace(event_name="e", video_name="v", result_json={"analyzedAt": "x"})
    wb = load_workbook(io.BytesIO(build_location_workbook(analysis=analysis, rows=rows, location_detail=detail,
                                                          enabled=ALL, kit="home")))
    ws = wb["AI % Detail"]
    assert ws.cell(row=6, column=1).value == "Top Back Shorts"
    assert ws.cell(row=6, column=5).value == 1          # the KLG detection pose put on the abdomen


def test_same_brand_on_two_locations_with_one_anchor_is_not_double_counted():
    facts = [_f(0.0, "mcp", "back-top"), _f(0.5, "mcp", "back-top"), _f(0.0, "klg", "shorts-back")]
    d = compute_location_detail(facts, ALL, {"top": "mcp", "nape": "mcp", "tbs": "klg"},
                                {"top": "back-top", "nape": "back-top", "tbs": "shorts-back"})
    single = compute_location_detail(facts, ALL, {"top": "mcp", "tbs": "klg"},
                                     {"top": "back-top", "tbs": "shorts-back"})
    assert d["top"]["quality"] + d["nape"]["quality"] == pytest.approx(single["top"]["quality"])
    assert d["top"]["quality"] == pytest.approx(d["nape"]["quality"])


def test_brand_at_several_locations_keeps_its_total_when_pose_misplaces_it():
    """Interleaved frames of ONE appearance (pose flips between anchors / no body)
    must not be re-segmented per subset and counted twice."""
    zones = ["chest-center", None, "sock-l", "abdomen"]
    facts = [_f(0.5 * i, "ellgren", zones[i % 4]) for i in range(20)]       # 10 s continuous
    d = compute_location_detail(facts, ALL, {"chest": "ellgren", "sock": "ellgren"},
                                {"chest": "chest-center", "sock": "sock-l"})
    whole = compute_location_detail(facts, ALL, {"x": "ellgren"}, {"x": "chest-center"})["x"]
    assert d["chest"]["quality"] + d["sock"]["quality"] == pytest.approx(whole["quality"])
    assert d["chest"]["totalDuration"] + d["sock"]["totalDuration"] == pytest.approx(whole["totalDuration"])
    assert whole["totalDuration"] == pytest.approx(10.0)
    assert d["chest"]["detections"] + d["sock"]["detections"] == pytest.approx(20)


def test_breakdown_endpoint_kit_override_no_data_visibility_and_team_flag():
    """_build_breakdown end to end on the test DB: kit-aware brand, per-video override,
    blank cells for an undetected brand, visibility denominator, unfiltered flag."""
    from app.api.routes_analyses import location_breakdown
    from app.db.base import init_db, session_scope
    from app.db.repository import AnalysisRepository, JobRepository, SettingsRepository

    init_db()
    with session_scope() as s:
        result = {"id": "loc-test-1", "eventName": "t", "videoName": "v.mp4", "videoDurationSeconds": 10.0,
                  "logos": [], "teamFilter": {"enabled": False, "error": "boom"}}
        facts = [_f(0.0, "floor_tonic", "chest-center"), _f(0.5, "floor_tonic", "abdomen"),
                 _f(1.0, "klg", "shorts-back"), _f(2.0, "aon", "shorts-leg-l")]
        AnalysisRepository(s).create(result, facts=facts)
        job = JobRepository(s).create(event_name="t", video_name="v.mp4", storage_key="k", audience_size=1,
                                      placement_type="Live Broadcast TV", cpm_base=1.0, kit="away")
        JobRepository(s).mark_done(job.id, "loc-test-1")
        # per-video override: the AON slot shows KLG instead
        SettingsRepository(s).save_overrides("loc-test-1", [{"locationId": "shorts-back-1", "brandKey": "klg"}])
        out = location_breakdown("loc-test-1", None, s)
    rows = {r["locationId"]: r for r in out["rows"]}
    assert out["teamFiltered"] is False
    assert rows["main-sponsor"]["brandKey"] == "floor_tonic"           # away kit
    assert rows["main-sponsor"]["onScreenSeconds"] == pytest.approx(1.0)  # both frames, one off-anchor
    assert rows["main-sponsor"]["visibility"] == pytest.approx(10.0)      # 1.0 s / 10 s video
    assert rows["shorts-back-1"]["brandKey"] == "klg"                  # override, now shares KLG with TBS
    assert rows["sleeve-2"]["aiPercentage"] is None                    # ATM never detected -> blank
    assert sum(r["aiPercentage"] or 0 for r in rows.values()) == pytest.approx(100.0)
