"""The demo web app: upload a file, watch it being analysed, read the report.

Needs the ``web`` extra (FastAPI and uvicorn). Start it with ``sentext serve``.

It is a demo, built to be safe to leave on the open internet without
accounts: uploads are capped in size and rows, one file is analysed at a
time, nothing is stored beyond a few minutes, and the report is shown in a
sandbox that cannot run scripts or reach the page around it.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from sentext import __version__
from sentext.jobs import Job, JobStore, QueueFull
from sentext.schema import Config

ASSETS = Path(__file__).parent / "assets"
SAMPLE = ASSETS / "sample.csv"

# The page may load its own script and style and nothing else.
PAGE_POLICY = "; ".join(
    [
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "connect-src 'self'",
        "frame-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
    ]
)
# The report is made from uploaded text. It is escaped, and on top of that the
# browser is told to treat it as a sandbox: no scripts, no forms, no access
# to anything else on this site, whatever it contains.
REPORT_POLICY = "sandbox; default-src 'none'; style-src 'unsafe-inline'"


@dataclass(frozen=True)
class Settings:
    max_upload_bytes: int = 5_000_000
    max_rows: int = 5_000
    max_waiting: int = 8
    keep_seconds: float = 900.0


def _safe_name(name: str | None) -> str:
    """A file name that is safe to create on disk and to show in the report."""
    stem = Path(name or "upload.csv").name
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem)[-80:].lstrip(".") or "upload.csv"
    if not stem.lower().endswith((".csv", ".tsv", ".jsonl", ".ndjson", ".txt")):
        stem += ".csv"
    return stem


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    store = JobStore(settings.max_waiting, settings.keep_seconds)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        store.close()

    # No interactive API pages: they would load scripts from another site.
    app = FastAPI(
        title="sentext", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.state.store = store

    def page(name: str, media_type: str) -> Response:
        headers = {"Content-Security-Policy": PAGE_POLICY, "X-Content-Type-Options": "nosniff"}
        return FileResponse(ASSETS / "web" / name, media_type=media_type, headers=headers)

    @app.get("/")
    def index() -> Response:
        return page("index.html", "text/html; charset=utf-8")

    @app.get("/app.js")
    def script() -> Response:
        return page("app.js", "text/javascript; charset=utf-8")

    @app.get("/app.css")
    def style() -> Response:
        return page("app.css", "text/css; charset=utf-8")

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    def start(
        folder: Path, input_path: Path, text_column: str | None, date_column: str | None
    ) -> JSONResponse:
        config = Config(
            text_column=text_column or None,
            date_column=date_column or None,
            max_rows=settings.max_rows,
        )
        try:
            job = store.submit(folder, input_path, config)
        except QueueFull:
            raise HTTPException(429, "Too many files are waiting. Try again in a minute.") from None
        return JSONResponse(job.public(), status_code=201)

    @app.post("/jobs")
    async def create_job(
        request: Request,
        filename: str | None = None,
        text_column: str | None = None,
        date_column: str | None = None,
    ) -> JSONResponse:
        """The file is the body of the request, as it is on disk."""
        declared = request.headers.get("content-length")
        if (
            declared is not None
            and declared.isdigit()
            and int(declared) > settings.max_upload_bytes
        ):
            raise HTTPException(413, "The file is too large for this demo.")
        folder = store.new_folder()
        input_path = folder / _safe_name(filename)
        received = 0
        try:
            with input_path.open("wb") as handle:
                # The declared length can be missing or wrong, so the bytes
                # are counted as they arrive and the upload is cut off the
                # moment it goes over.
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > settings.max_upload_bytes:
                        raise HTTPException(413, "The file is too large for this demo.")
                    handle.write(chunk)
            if received == 0:
                raise HTTPException(400, "The upload was empty.")
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return start(folder, input_path, text_column, date_column)

    @app.post("/jobs/sample")
    def create_sample_job() -> JSONResponse:
        folder = store.new_folder()
        input_path = folder / SAMPLE.name
        shutil.copy(SAMPLE, input_path)
        return start(folder, input_path, "review", "date")

    def finished(job_id: str) -> Job:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job. Results are deleted after a few minutes.")
        if job.status != "done":
            raise HTTPException(409, "This job has no results yet.")
        return job

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, object]:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job. Results are deleted after a few minutes.")
        return job.public()

    @app.get("/jobs/{job_id}/report")
    def job_report(job_id: str) -> Response:
        job = finished(job_id)
        assert job.html_path is not None
        headers = {"Content-Security-Policy": REPORT_POLICY, "X-Content-Type-Options": "nosniff"}
        return FileResponse(job.html_path, media_type="text/html; charset=utf-8", headers=headers)

    @app.get("/jobs/{job_id}/csv")
    def job_csv(job_id: str) -> Response:
        job = finished(job_id)
        assert job.csv_path is not None
        return FileResponse(job.csv_path, media_type="text/csv", filename=job.csv_path.name)

    return app
