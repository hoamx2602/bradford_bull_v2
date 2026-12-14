"""Deleting one analysis and every file that belongs only to it: the uploaded
video, the preview videos, the stored clips and the reference faces of its upload."""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.db.models import Analysis, Job, VideoLocationOverride
from app.jobs.segments import get_segment_queue
from app.storage import get_storage

log = logging.getLogger("app.jobs")


class ClipBusy(RuntimeError):
    """A clip of this analysis is being rendered, so its video is open."""


@dataclass(frozen=True)
class StoredFiles:
    video: Path | None         # the uploaded video, if still there
    others: list[Path]         # preview videos and picked team references
    clips: Path                # folder of logo clips and thumbnails

    def size(self) -> int:
        files = [*([self.video] if self.video else []), *self.others, *self.clips.rglob("*")]
        return sum(p.stat().st_size for p in files if p.is_file())


def _inside(root: Path, key: str) -> Path | None:
    """The file of a storage key; None when the key points outside the store."""
    path = get_storage().local_path(key)
    return path if path.resolve().is_relative_to(root) else None


def files_of(session: Session, a: Analysis) -> StoredFiles:
    """Files used by this analysis and by no other."""
    jobs = list(session.scalars(select(Job).where(Job.analysis_id == a.id)))
    root = get_storage().local_path(".").resolve()

    def own(key: str | None) -> Path | None:
        if not key:
            return None
        shared = session.scalars(select(Job.id).where(
            or_(Job.storage_key == key, Job.team_refs_key == key),
            or_(Job.analysis_id.is_(None), Job.analysis_id != a.id))).first()
        path = None if shared else _inside(root, key)
        return path if path and path.is_file() else None

    video = next((p for j in jobs if (p := own(j.storage_key))), None)
    keys = [a.preview_key, a.bodyseg_key, a.teamdet_key, *(j.team_refs_key for j in jobs)]
    return StoredFiles(video, [p for k in keys if (p := own(k))], get_storage().local_path(f"clips/{a.id}"))


def delete_analysis(session: Session, a: Analysis) -> tuple[int, list[str]]:
    """Remove the analysis and its files. Returns the bytes freed and the names of
    files that could not be removed (still open, for example in a player)."""
    if not get_segment_queue().drop(a.id):
        raise ClipBusy("A clip of this video is being made. Try again in a minute.")
    files, analysis_id = files_of(session, a), a.id
    before = files.size()

    session.execute(delete(VideoLocationOverride).where(VideoLocationOverride.analysis_id == analysis_id))
    session.execute(delete(Job).where(Job.analysis_id == analysis_id))
    session.delete(a)
    session.commit()

    left: list[str] = []
    for path in [*([files.video] if files.video else []), *files.others]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            log.warning("could not delete %s of analysis %s", path.name, analysis_id, exc_info=True)
            left.append(path.name)
    if files.clips.is_dir():
        shutil.rmtree(files.clips, ignore_errors=True)
        if files.clips.is_dir():
            left.append(f"clips/{analysis_id}")
    return before - files.size(), left
