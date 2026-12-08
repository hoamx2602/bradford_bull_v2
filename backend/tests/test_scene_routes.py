"""Design/12: scene clip, thumbnail and reel endpoints serve files cut from the kept upload."""
from __future__ import annotations

import subprocess

import pytest
from fastapi.testclient import TestClient

from app.db.base import init_db, session_scope
from app.db.repository import AnalysisRepository, JobRepository
from app.main import create_app
from app.pipeline.av import ffmpeg_exe
from app.storage import get_storage

ffmpeg = ffmpeg_exe()
pytestmark = pytest.mark.skipif(ffmpeg is None, reason="ffmpeg not available")

AID = "scenetest01"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    src = tmp_path_factory.mktemp("v") / "match.mp4"
    subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=duration=8:size=160x90:rate=25",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    init_db()
    with src.open("rb") as fh:
        key = get_storage().save(fh, src.name)
    scenes = {"scenes": [{"id": "scene-0", "start": 1.0, "end": 3.0}, {"id": "scene-1", "start": 5.0, "end": 7.5}],
              "reels": [{"class": "klg", "name": "KLG", "sceneIds": ["scene-0", "scene-1"]}]}
    with session_scope() as s:
        AnalysisRepository(s).create({"id": AID, "eventName": "Test", "videoName": "match.mp4", "scenes": scenes})
        job = JobRepository(s).create(event_name="Test", video_name="match.mp4", storage_key=key,
                                      audience_size=0, placement_type="Live Broadcast TV", cpm_base=1.0)
        JobRepository(s).mark_done(job.id, AID)
    with TestClient(create_app()) as c:
        yield c


def test_scene_clip_thumb_and_reel(client):
    r = client.get(f"/api/analyses/{AID}/scenes/scene-0/clip")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4" and len(r.content) > 0
    r = client.get(f"/api/analyses/{AID}/scenes/scene-1/clip", params={"download": True})
    assert "attachment" in r.headers["content-disposition"]
    assert client.get(f"/api/analyses/{AID}/scenes/scene-0/thumb").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/analyses/{AID}/reels/klg").status_code == 200


def test_unknown_scene_brand_or_analysis_is_404(client):
    assert client.get(f"/api/analyses/{AID}/scenes/scene-9/clip").status_code == 404
    assert client.get(f"/api/analyses/{AID}/reels/aon").status_code == 404
    assert client.get("/api/analyses/nope/scenes/scene-0/clip").status_code == 404
