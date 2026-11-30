import csv
import io
import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from sentext.web import SAMPLE, Settings, _safe_name, create_app


@pytest.fixture
def client():
    with TestClient(create_app(Settings(max_upload_bytes=50_000, max_rows=40))) as test_client:
        yield test_client


def wait(client: TestClient, job: dict) -> dict:
    for _ in range(200):
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
        job = client.get(f"/jobs/{job['id']}").json()
    raise AssertionError("job did not finish")


def test_page_and_its_files_are_served_with_a_strict_policy(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "<title>sentext demo</title>" in page.text
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "script-src 'self'" in policy
    assert "unsafe-inline" not in policy
    # Nothing inline to make that policy bite, and nothing from another site.
    assert "<style" not in page.text and "onclick" not in page.text and "http" not in page.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/app.css").status_code == 200
    assert client.get("/healthz").json()["status"] == "ok"


def test_sample_job_runs_to_a_report_and_a_csv(client: TestClient) -> None:
    created = client.post("/jobs/sample")
    assert created.status_code == 201
    job = wait(client, created.json())
    assert job["status"] == "done" and job["fraction"] == 1.0 and job["rows"] == 40
    assert set(job) == {"id", "status", "stage", "fraction", "rows", "error"}

    report = client.get(f"/jobs/{job['id']}/report")
    assert report.status_code == 200 and "<h2>Sentiment</h2>" in report.text
    assert report.headers["content-security-policy"].startswith("sandbox;")

    download = client.get(f"/jobs/{job['id']}/csv")
    assert "attachment" in download.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(download.text)))
    assert len(rows) == 40 and "sx_sentiment" in rows[0]


def test_uploaded_file_is_analysed_and_then_deleted(client: TestClient) -> None:
    body = "comment\n" + "\n".join(f"The battery is great, review {i}" for i in range(12))
    created = client.post("/jobs", params={"filename": "my reviews.csv"}, content=body.encode())
    assert created.status_code == 201
    job = wait(client, created.json())
    assert job["status"] == "done" and job["rows"] == 12
    stored = client.app.state.store.get(job["id"])
    assert not stored.input_path.exists()
    assert "my_reviews.csv" in client.get(f"/jobs/{job['id']}/report").text


def test_upload_limits(client: TestClient) -> None:
    too_big = b"comment\n" + b"x" * 60_000
    assert client.post("/jobs", content=too_big).status_code == 413
    assert client.post("/jobs", content=b"").status_code == 400

    def lying_stream():
        yield b"comment\n"
        for _ in range(8):
            yield b"y" * 10_000

    # No length is declared for a streamed body, so only counting catches it.
    assert client.post("/jobs", content=lying_stream()).status_code == 413


def test_a_bad_column_name_fails_the_job_with_a_plain_message(client: TestClient) -> None:
    created = client.post("/jobs", params={"text_column": "nope"}, content=b"comment\nfine\n")
    job = wait(client, created.json())
    assert job["status"] == "failed" and "no column named 'nope'" in job["error"]
    assert client.get(f"/jobs/{job['id']}/report").status_code == 409


def test_unknown_jobs_and_expiry(client: TestClient) -> None:
    assert client.get("/jobs/not-a-job").status_code == 404
    assert client.get("/jobs/not-a-job/csv").status_code == 404
    job = wait(client, client.post("/jobs/sample").json())
    store = client.app.state.store
    folder = store.get(job["id"]).folder
    assert folder.exists()
    store.keep_seconds = 0.0
    time.sleep(0.01)
    assert client.get(f"/jobs/{job['id']}").status_code == 404
    assert not folder.exists()


def test_queue_is_bounded() -> None:
    with TestClient(create_app(Settings(max_waiting=0))) as limited:
        assert limited.post("/jobs/sample").status_code == 429


def test_html_in_an_upload_cannot_become_markup(client: TestClient) -> None:
    attack = "<script>alert(1)</script>"
    body = "comment\n" + "\n".join(f"{attack} battery {i} is great" for i in range(8))
    job = wait(
        client,
        client.post("/jobs", params={"filename": f"{attack}.csv"}, content=body.encode()).json(),
    )
    report = client.get(f"/jobs/{job['id']}/report").text
    assert "<script" not in report


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("reviews.csv", "reviews.csv"),
        ("../../etc/passwd", "passwd.csv"),
        ("C:\\Users\\me\\data file.JSONL", "C__Users_me_data_file.JSONL"),
        (".hidden", "hidden.csv"),
        ("", "upload.csv"),
        (None, "upload.csv"),
        ("x" * 200 + ".csv", "x" * 76 + ".csv"),
    ],
)
def test_safe_name(given: str | None, expected: str) -> None:
    assert _safe_name(given) == expected


def test_sample_file_is_packaged() -> None:
    assert SAMPLE.exists()
