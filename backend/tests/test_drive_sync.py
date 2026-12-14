"""tools/drive_sync.py: what leaves the machine, and the database snapshot."""
from __future__ import annotations

import importlib.util
import shutil
import sqlite3

import pytest

from app.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("drive_sync", REPO_ROOT / "tools" / "drive_sync.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)


def _write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _workspace(tmp_path):
    data = tmp_path / "bradford_bulls_data"
    (data / "backend").mkdir(parents=True)
    db = sqlite3.connect(data / "backend" / "app.db")
    db.execute("create table t (v)")
    db.execute("insert into t values (7)")
    db.execute("create table analyses (preview_key, bodyseg_key, teamdet_key)")
    db.execute("insert into analyses values ('overlay.mp4', null, 'teams.mp4')")
    db.execute("create table jobs (storage_key, team_refs_key)")
    db.execute("insert into jobs values ('match.mp4', 'refs.pkl')")
    db.commit()
    db.close()
    return data


def test_snapshot_holds_the_committed_rows(tmp_path):
    data = _workspace(tmp_path)
    writer = sqlite3.connect(data / "backend" / "app.db")
    writer.execute("insert into t values (8)")          # open, not committed
    D.snapshot_db(data / "backend" / "app.db", tmp_path / "copy.db")
    writer.close()
    copy = sqlite3.connect(tmp_path / "copy.db")
    assert copy.execute("select v from t").fetchall() == [(7,)]
    copy.close()


def test_only_existing_folders_are_copied_and_nothing_is_deleted(tmp_path):
    data = _workspace(tmp_path)
    (tmp_path / "bradford_bulls_deliverables").mkdir()
    cmds = D.copy_commands(data, tmp_path, "gdrive:LogoLens", tmp_path / "snap.db", tmp_path / "list.txt")
    assert [c[2] for c in cmds] == ["gdrive:LogoLens/data", "gdrive:LogoLens/data/backend/app.db",
                                    "gdrive:LogoLens/data/backend/uploads", "gdrive:LogoLens/deliverables"]
    assert {c[0] for c in cmds} <= {"copy", "copyto"}


def test_a_folder_that_is_not_the_data_root_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not the data root"):
        D.main(["--data", str(tmp_path)])


@pytest.mark.skipif(shutil.which("rclone") is None, reason="needs rclone")
def test_the_dashboard_videos_go_the_match_uploads_and_secrets_stay(tmp_path, monkeypatch):
    data = _workspace(tmp_path)
    for rel in ("models/w.pt", "media/demo.MP4", "backend/uploads/match.mp4", "backend/uploads/overlay.mp4",
                "backend/uploads/teams.mp4", "backend/uploads/refs.pkl", "backend/uploads/other.pkl",
                "backend/uploads/clips/a1/segment_1.mp4", "backend/.env", "backend/app.db.bak"):
        _write(data / rel)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    dest = tmp_path / "drive"
    assert D.main(["--data", str(data), "--workspace", str(tmp_path), "--remote", str(dest)]) == 0
    got = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert got == ["data/backend/app.db", "data/backend/uploads/clips/a1/segment_1.mp4",
                   "data/backend/uploads/overlay.mp4", "data/backend/uploads/refs.pkl",
                   "data/backend/uploads/teams.mp4", "data/models/w.pt"]
