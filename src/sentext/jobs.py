"""Running analyses in the background for the web demo.

One file is analysed at a time, on one worker thread. Everything a job
produces lives in its own temporary folder, and both the folder and the
record of the job are deleted a few minutes after it finishes. Nothing is
kept: no database, no log of what was uploaded.
"""

from __future__ import annotations

import logging
import secrets
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from sentext.pipeline import profile
from sentext.readers import SourceError
from sentext.schema import Config, Progress

log = logging.getLogger(__name__)


class QueueFull(Exception):
    """Too many files are already waiting."""


@dataclass
class Job:
    id: str
    folder: Path
    input_path: Path
    config: Config
    status: str = "queued"  # queued, running, done or failed
    stage: str = "waiting"
    fraction: float = 0.0
    rows: int = 0
    error: str | None = None
    finished_at: float | None = None
    html_path: Path | None = None
    csv_path: Path | None = None
    created_at: float = field(default_factory=time.monotonic)

    def public(self) -> dict[str, object]:
        """What the browser is told. No paths, nothing about the server."""
        return {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "fraction": round(self.fraction, 3),
            "rows": self.rows,
            "error": self.error,
        }


class JobStore:
    def __init__(self, max_waiting: int = 8, keep_seconds: float = 900.0) -> None:
        self.max_waiting = max_waiting
        self.keep_seconds = keep_seconds
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sentext-job")

    def new_folder(self) -> Path:
        return Path(tempfile.mkdtemp(prefix="sentext-"))

    def submit(self, folder: Path, input_path: Path, config: Config) -> Job:
        """Queue a file that has already been saved into ``folder``."""
        self.sweep()
        with self._lock:
            waiting = sum(job.status in ("queued", "running") for job in self._jobs.values())
            if waiting >= self.max_waiting:
                shutil.rmtree(folder, ignore_errors=True)
                raise QueueFull
            # Long and random, so one visitor cannot guess another's job.
            job = Job(secrets.token_urlsafe(16), folder, input_path, config)
            self._jobs[job.id] = job
        self._worker.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Job | None:
        self.sweep()
        with self._lock:
            return self._jobs.get(job_id)

    def _run(self, job: Job) -> None:
        job.status = "running"

        def update(progress: Progress) -> None:
            job.stage, job.fraction, job.rows = (
                progress.stage,
                progress.fraction,
                progress.rows_done,
            )

        try:
            result = profile(
                job.input_path, job.config, out_dir=job.folder / "out", progress=update
            )
            job.html_path, job.csv_path = result.html_path, result.csv_path
            job.status = "done"
        except (SourceError, ValueError) as error:
            # These are about the file (no rows, no such column) and are
            # written for the person who uploaded it.
            job.status, job.error = "failed", str(error)
        except Exception:
            # Anything else is a bug. The details go to the server log, not
            # to the browser.
            log.exception("job %s failed", job.id)
            job.status, job.error = "failed", "The file could not be analysed."
        finally:
            job.finished_at = time.monotonic()
            # The upload is no longer needed once the outputs are written.
            job.input_path.unlink(missing_ok=True)

    def sweep(self) -> None:
        """Delete finished jobs, and their files, once they are old enough."""
        now = time.monotonic()
        with self._lock:
            expired = [
                job
                for job in self._jobs.values()
                if job.finished_at is not None and now - job.finished_at > self.keep_seconds
            ]
            for job in expired:
                del self._jobs[job.id]
        for job in expired:
            shutil.rmtree(job.folder, ignore_errors=True)

    def close(self) -> None:
        self._worker.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            jobs, self._jobs = list(self._jobs.values()), {}
        for job in jobs:
            shutil.rmtree(job.folder, ignore_errors=True)
