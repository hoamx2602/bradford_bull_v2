"""design/09 §4.7: golden clips. The real model and the full analytics pass on fixed
clips, compared with a stored snapshot, to catch silent failures that unit tests
cannot see (a model that detects nothing, a wrong checkpoint or class map, a
threshold that drops most detections, scorebug logos counted as kit).

Needs the RF-DETR weights and the verification clips, so it is marked `golden`
and excluded from the default run:
    pytest -m golden                    # compare with tests/golden/snapshots.json
    UPDATE_GOLDEN=1 pytest -m golden    # rewrite the snapshot after an intended change
Settings are pinned in the fixture (incl. the team keep/drop policy, so the result does
not depend on a local backend/.env) and the run manifest is part of the snapshot.
Tolerance: max(1 s, 15 %) per brand and 10 % on the totals, for reported and Screen seconds.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from app.config import DATA_ROOT, get_settings

pytestmark = pytest.mark.golden

CLIP_DIR = DATA_ROOT.parent / "bradford_bulls_deliverables" / "artifacts" / "client_verification_2026-10-28" / "clips"
CLIPS = {"G": "clipG_sthelens_sFgakTDb1e0_191-217", "H": "clipH_doncaster_gb2etlBnsFs_215-241"}
SNAP = Path(__file__).parent / "golden" / "snapshots.json"


@pytest.fixture(scope="module")
def production_like(request):
    """Production analytics settings, minus the slow side videos and pose."""
    s = get_settings()
    mp = pytest.MonkeyPatch()
    for k, v in {"team_filter_enabled": True, "structure_enabled": True, "enable_pose": False,
                 "preview_enabled": False, "enable_bodyseg": False, "teamdet_video_enabled": False,
                 # production policy as of 2026-11-29 (design/04 §8.5), pinned: not read from .env
                 "team_keep_unknown": False, "team_keep_unassigned": False,
                 "team_save_debug_refs": False, "code_version": "golden"}.items():
        mp.setattr(s, k, v)
    yield s
    mp.undo()


def _summary(key: str) -> dict:
    from app.db.base import init_db, session_scope
    from app.db.repository import AnalysisRepository, JobRepository
    from app.pipeline import orchestrator
    from app.storage import get_storage

    video = CLIP_DIR / f"{CLIPS[key]}.mp4"
    if not video.exists():
        pytest.skip(f"golden clip missing: {video}")
    init_db()
    with video.open("rb") as fh:
        storage_key = get_storage().save(fh, video.name)
    with session_scope() as s:
        job = JobRepository(s).create(event_name=f"golden {key}", video_name=video.name, storage_key=storage_key,
                                      audience_size=1000, placement_type="Live Broadcast TV", cpm_base=10.0,
                                      kit="home", audience_source="golden test")
        job_id = job.id
    orchestrator.run_analysis(job_id)
    with session_scope() as s:
        job = JobRepository(s).get(job_id)
        assert job.analysis_id, f"analysis failed: {job.error}"
        r = AnalysisRepository(s).get(job.analysis_id).result_json
    det = r.get("detector") or {}
    return {
        "classNamesHash": hashlib.sha256("|".join(det.get("classNames", [])).encode()).hexdigest()[:12],
        "detectorSha": det.get("sha256"),
        "reported": {lg["class"]: lg["totalExposureSeconds"] for lg in r["logos"]},
        "screen": {b["class"]: b["seconds"] for b in r["screenSummary"]["brands"]},
        "graphics": sorted(g["class"] for g in r.get("broadcastGraphics") or []),
        "redFlags": sorted(f["code"] for f in r.get("health") or [] if f["level"] == "red"),
        "amberFlags": sorted(f["code"] for f in r.get("health") or [] if f["level"] == "amber"),
        "manifest": {k: v for k, v in (r.get("runManifest") or {}).items() if k != "codeVersion"},
    }


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1.0, 0.15 * max(a, b))


@pytest.mark.parametrize("key", sorted(CLIPS))
def test_golden_clip(key, production_like):
    weights = Path(get_settings().resolved_rfdetr_model_path())
    if not weights.exists():
        pytest.skip(f"weights missing: {weights}")
    got = _summary(key)
    snaps = json.loads(SNAP.read_text()) if SNAP.exists() else {}
    assert got["redFlags"] == [], f"red health flags: {got['redFlags']}"
    if os.environ.get("UPDATE_GOLDEN"):
        snaps[key] = got
        SNAP.write_text(json.dumps(snaps, indent=1, sort_keys=True) + "\n")
        pytest.skip("snapshot updated")
    if key not in snaps:
        pytest.fail(f"no golden snapshot for clip {key}: run UPDATE_GOLDEN=1 pytest -m golden")
    want = snaps[key]
    assert got["manifest"] == want["manifest"], "pipeline settings changed: re-snapshot on purpose"
    assert got["classNamesHash"] == want["classNamesHash"], "class map changed"
    assert got["detectorSha"] == want["detectorSha"], "checkpoint changed: re-snapshot on purpose"
    for metric in ("reported", "screen"):
        assert set(got[metric]) == set(want[metric]), f"{metric} brand set changed"
        bad = {b: (got[metric].get(b, 0.0), v) for b, v in want[metric].items() if not _close(got[metric].get(b, 0.0), v)}
        assert not bad, f"{metric} seconds moved (got, want): {bad}"
        g, w = sum(got[metric].values()), sum(want[metric].values())
        assert abs(g - w) <= 0.10 * max(g, w, 1.0), f"total {metric} seconds moved: {g} vs {w}"
    assert got["graphics"] == want["graphics"], "broadcast-graphic brands changed"
    assert got["amberFlags"] == want["amberFlags"], "amber health flags changed"
