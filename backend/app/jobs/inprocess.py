"""In-process task queue — a thread pool that runs the pipeline.

Good enough for single-node dev/demo. For horizontal scale, replace with a
Celery queue (separate worker processes) without touching the pipeline: both
ultimately call `orchestrator.run_analysis`.
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor

from app.config import get_settings
from app.jobs.base import TaskQueue

log = logging.getLogger("app.jobs")


class InProcessQueue(TaskQueue):
    def __init__(self, max_workers: int = 1):
        # YOLO inference holds the GIL only briefly (work happens in native/
        # torch threads), and we keep concurrency low to avoid GPU contention.
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, max_workers), thread_name_prefix="pipeline"
        )
        self._open = 0                       # jobs submitted and not finished
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._open > 0

    def enqueue(self, job_id: str) -> None:
        log.info("enqueue job %s", job_id)
        with self._lock:
            self._open += 1
        self._pool.submit(self._run, job_id).add_done_callback(self._finished)

    def _finished(self, _future) -> None:
        with self._lock:
            self._open -= 1

    @staticmethod
    def _run(job_id: str) -> None:
        # Imported lazily so importing the queue never drags in torch/ultralytics.
        from app.pipeline.orchestrator import run_analysis

        try:
            run_analysis(job_id)
        except Exception:  # pragma: no cover - defensive; orchestrator self-reports
            log.exception("job %s crashed", job_id)
            return
        if get_settings().segment_auto_render:
            from app.jobs.segments import queue_for_job

            try:
                queue_for_job(job_id)       # design/18: no analysis -> nothing to queue
            except Exception:               # the analysis is stored; clips can be made later
                log.exception("job %s: segment clips not queued", job_id)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
