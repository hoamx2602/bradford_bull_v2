"""End-to-end HTTP smoke test: upload -> poll -> fetch result.

Uses a tiny synthetic video (no logos) so it exercises the full job lifecycle
and response contracts without depending on detection content. The logo
detector is stubbed: tests must not load weights from the data root (CLAUDE.md §5).
"""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


class _StubDetector:
    """No logos; stands in for LogoDetector so no checkpoint is loaded."""

    def reset_tracker(self) -> None:
        pass

    def infer(self, frame, t):
        return []

    def detect_boxes(self, frame, t, imgsz=None):
        return []

    def provenance(self) -> dict:
        return {"backend": "stub", "checkpoint": "stub", "sha256": None,
                "confThreshold": 0.2, "classNames": []}


@pytest.fixture(scope="module")
def client():
    from app.models_zoo import registry
    from app.pipeline import detect_track

    mp = pytest.MonkeyPatch()
    mp.setattr(detect_track, "LogoDetector", _StubDetector)
    mp.setattr(registry, "checkpoint_sha256", lambda path: None)  # /health: no data-root read
    with TestClient(create_app()) as c:
        yield c
    mp.undo()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_poll_fetch(client, synthetic_video):
    with synthetic_video.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"video": ("synthetic.mp4", fh, "video/mp4")},
            data={
                "eventName": "Smoke Test",
                "audienceSize": "1000000",
                "placementType": "Live Broadcast TV",
                "cpmBase": "22",
                "currency": "gbp",
                "audienceSource": "BARB 4-screen, test",
                "matchInfo": '{"competition": "Super League", "matchDate": "2026-03-01", "opponent": " Leeds "}',
            },
        )
    assert r.status_code == 201, r.text
    job_id = r.json()["jobId"]
    assert r.json()["status"] == "queued"

    # Poll until the in-process worker finishes (model load + a few frames).
    deadline = time.time() + 120
    status = None
    while time.time() < deadline:
        s = client.get(f"/api/jobs/{job_id}").json()
        status = s["status"]
        assert 0 <= s["progress"] <= 100
        if status in ("done", "error"):
            break
        time.sleep(1.0)

    assert status == "done", f"job ended as {status}: {s.get('error')}"
    analysis_id = s["analysisId"]
    assert analysis_id

    # Detail endpoint returns the full AnalysisResult contract.
    a = client.get(f"/api/analyses/{analysis_id}").json()
    for key in (
        "id", "eventName", "videoName", "videoDurationSeconds", "analyzedAt",
        "metadata", "logos", "bodyZones", "totalEmvUsd",
        "totalQualityExposureSeconds", "avgVisibilityScore",
    ):
        assert key in a, f"missing {key}"
    assert a["eventName"] == "Smoke Test"
    assert isinstance(a["logos"], list)
    assert len(a["bodyZones"]) == 18
    assert a["metadata"]["placementMultiplier"] == 1.0
    assert a["metadata"]["currency"] == "GBP"                       # design/08 W9
    assert a["metadata"]["audienceSource"] == "BARB 4-screen, test"   # design/08 W2
    assert a["matchInfo"] == {"competition": "Super League", "season": "2026", "opponent": "Leeds",
                              "matchDate": "2026-03-01"}             # design/17
    assert a["detector"]["backend"] == "stub"  # orchestrator records provenance
    assert a["screenSummary"]["total"] == 0 and a["screenSummary"]["brands"] == []
    assert {f["code"] for f in a["health"]} >= {"no_detections"}      # design/09: silent failure flagged
    assert a["runManifest"]["sampleFps"] == 2

    # List + CSV export.
    lst = client.get("/api/analyses").json()
    assert any(m["id"] == analysis_id for m in lst)
    csv = client.get(f"/api/analyses/{analysis_id}/export.csv")
    assert csv.status_code == 200
    assert "brand" in csv.text
    assert csv.text.splitlines()[0].endswith("screen_seconds,currency")


def test_failed_team_filter_is_reported_not_silent(client, synthetic_video, monkeypatch):
    """Doc 04 §8.2: a team-filter failure used to leave no trace in the result."""
    from app.config import get_settings
    from app.pipeline.teamid import bootstrap

    def boom(video_path, kit):
        raise RuntimeError("boom")

    monkeypatch.setattr(get_settings(), "team_filter_enabled", True)
    monkeypatch.setattr(bootstrap, "build_refs_from_video", boom)
    with synthetic_video.open("rb") as fh:
        r = client.post("/api/jobs", files={"video": ("synthetic.mp4", fh, "video/mp4")},
                        data={"eventName": "Team fail", "audienceSize": "1000", "placementType": "Live Broadcast TV",
                              "cpmBase": "22"})
    job_id = r.json()["jobId"]
    deadline, s = time.time() + 120, {}
    while time.time() < deadline:
        s = client.get(f"/api/jobs/{job_id}").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(1.0)
    assert s["status"] == "done", s.get("error")
    tf = client.get(f"/api/analyses/{s['analysisId']}").json()["teamFilter"]
    assert tf["enabled"] is False and tf["dropped"] == 0
    assert "boom" in tf["error"]


def test_upload_rejects_unknown_currency_and_negative_audience(client, synthetic_video):
    for extra in ({"currency": "XYZ"}, {"audienceSize": "-1"}, {"cpmBase": "0"}):
        data = {"eventName": "x", "audienceSize": "10", "placementType": "Live Broadcast TV", "cpmBase": "22"}
        data.update(extra)
        with synthetic_video.open("rb") as fh:
            r = client.post("/api/jobs", files={"video": ("synthetic.mp4", fh, "video/mp4")}, data=data)
        assert r.status_code == 422, (extra, r.text)
