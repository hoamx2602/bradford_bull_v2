"""Deleting an analysis removes what is its own, and only that."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import Analysis, Job
from app.jobs import cleanup
from app.jobs.segment_queue import SegmentQueue, SegmentTask
from app.storage.local import LocalStorage


@pytest.fixture
def world(tmp_path, monkeypatch):
    store = LocalStorage(tmp_path / "store")
    queue = SegmentQueue(lambda task: True, busy=lambda: True)     # busy: background clips wait
    monkeypatch.setattr(cleanup, "get_storage", lambda: store)
    monkeypatch.setattr(cleanup, "get_segment_queue", lambda: queue)
    engine = create_engine(f"sqlite:///{tmp_path / 'db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session, store, queue, tmp_path
    queue.shutdown()


def _add(session, store, name: str, video_key: str) -> Analysis:
    a = Analysis(id=name, preview_key=f"{name}-preview.mp4", result_json={}, facts_json=[])
    session.add_all([a, Job(id=f"job-{name}", storage_key=video_key, analysis_id=name)])
    session.commit()
    for key in (video_key, a.preview_key, f"clips/{name}/segment_1.mp4"):
        path = store.local_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 10)
    return a


def test_deletes_rows_and_own_files_and_leaves_the_neighbour(world):
    session, store, queue, _ = world
    a, b = _add(session, store, "a", "a.mp4"), _add(session, store, "b", "b.mp4")
    queue.add([SegmentTask("a", store.local_path("a.mp4"), 0, 1, store.local_path("clips/a/segment_2.mp4"))])

    freed, left = cleanup.delete_analysis(session, a)

    assert (freed, left) == (30, [])
    assert not store.local_path("a.mp4").exists() and not store.local_path("clips/a").exists()
    assert session.scalars(select(Analysis.id)).all() == ["b"]
    assert session.scalars(select(Job.id)).all() == ["job-b"]
    assert cleanup.files_of(session, b).size() == 30
    assert queue.status(store.local_path("clips/a/segment_2.mp4")) == "missing"


def test_a_video_used_by_two_analyses_stays_until_the_last_one_goes(world):
    session, store, _, _ = world
    a, b = _add(session, store, "a", "same.mp4"), _add(session, store, "b", "same.mp4")
    cleanup.delete_analysis(session, a)
    assert store.local_path("same.mp4").exists()
    cleanup.delete_analysis(session, b)
    assert not store.local_path("same.mp4").exists()


def test_a_file_outside_the_store_is_never_touched(world):
    session, store, _, tmp_path = world
    original = tmp_path / "match.mp4"
    original.write_bytes(b"the club's own file")
    cleanup.delete_analysis(session, _add_outside(session, str(original)))
    assert original.exists()


def _add_outside(session, key: str) -> Analysis:
    a = Analysis(id="c", result_json={}, facts_json=[])
    session.add_all([a, Job(id="job-c", storage_key=key, analysis_id="c")])
    session.commit()
    return a


def test_refused_while_a_clip_of_it_is_rendering(world):
    session, store, queue, _ = world
    a = _add(session, store, "a", "a.mp4")
    queue._running = store.local_path("clips/a/segment_9.mp4")
    with pytest.raises(cleanup.ClipBusy):
        cleanup.delete_analysis(session, a)
    assert store.local_path("a.mp4").exists() and session.get(Analysis, "a")
