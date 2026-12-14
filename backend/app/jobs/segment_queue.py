"""Background rendering of logo segments (design/18).

One thread renders one clip at a time: with detection boxes, saved in storage
under `clips/<analysis id>/`. Two priorities: a clip somebody opened goes
first; the rest of a match is filled in behind it, and waits while an analysis is
running so the two do not compete for the GPU.

The queue lives in memory. After a restart the finished clips are still there and
the missing ones are rendered when opened or when the user asks for the rest.
"""
from __future__ import annotations

import heapq
import itertools
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("app.jobs")

OPENED, BACKGROUND = 0, 1


@dataclass(frozen=True)
class SegmentTask:
    analysis_id: str
    src: Path
    start: float
    end: float
    out: Path


class SegmentQueue:
    def __init__(self, render: Callable[[SegmentTask], bool], busy: Callable[[], bool],
                 poll_seconds: float = 2.0):
        self._render = render
        self._busy = busy
        self._poll = poll_seconds
        self._heap: list[tuple[int, int, SegmentTask]] = []
        self._queued: dict[Path, int] = {}        # out -> best priority waiting
        self._running: Path | None = None
        self._failed: set[Path] = set()
        self._order = itertools.count()
        self._cond = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None

    def add(self, tasks: list[SegmentTask], priority: int = BACKGROUND) -> int:
        """Queue clips that are not stored, waiting or running; returns how many were added."""
        added = 0
        with self._cond:
            for task in tasks:
                if task.out == self._running or task.out.exists():
                    continue
                if self._queued.get(task.out, BACKGROUND + 1) <= priority:
                    continue
                added += task.out not in self._queued
                self._failed.discard(task.out)
                self._queued[task.out] = priority
                heapq.heappush(self._heap, (priority, next(self._order), task))
            if self._thread is None and self._heap:
                self._thread = threading.Thread(target=self._loop, name="segments", daemon=True)
                self._thread.start()
            self._cond.notify()
        return added

    def status(self, out: Path) -> str:
        """"stored" | "rendering" | "queued" | "failed" | "missing"."""
        with self._cond:
            if out == self._running:
                return "rendering"
            if out in self._queued:
                return "queued"
            if out in self._failed:
                return "failed"
        return "stored" if out.exists() else "missing"

    def drop(self, analysis_id: str) -> bool:
        """Forget the waiting clips of one analysis; False (and nothing dropped)
        while one of them is being rendered."""
        with self._cond:
            if self._running is not None and self._running.parent.name == analysis_id:
                return False
            for out in [o for o in self._queued if o.parent.name == analysis_id]:
                del self._queued[out]          # its heap entry is skipped by _next
            return True

    def shutdown(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()

    def _next(self) -> SegmentTask | None:
        """Wait for the next clip; None when shutting down."""
        with self._cond:
            while not self._stop:
                if self._heap and (self._heap[0][0] == OPENED or not self._busy()):
                    priority, _, task = heapq.heappop(self._heap)
                    if self._queued.get(task.out) != priority:
                        continue                  # superseded by a higher priority, already done
                    del self._queued[task.out]
                    self._running = task.out
                    return task
                self._cond.wait(self._poll if self._heap else None)
        return None

    def _loop(self) -> None:
        while (task := self._next()) is not None:
            ok = False
            try:
                ok = self._render(task)
            except Exception:
                log.exception("segment %s of %s failed", task.out.name, task.analysis_id)
            with self._cond:
                self._running = None
                if not ok:
                    self._failed.add(task.out)
