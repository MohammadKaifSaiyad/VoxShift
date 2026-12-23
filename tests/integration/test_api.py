"""HTTP API (SPEC section 13 subset) against a real database, real FFmpeg and the in-process worker."""

import errno
import socket
import uuid
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from dubber.config import Settings
from dubber.db.models import Job, JobStatus, RemoteBatch, RemoteCopy, utcnow
from dubber.jobs import UploadSink
from dubber.worker import run_worker
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker
from voxshift_api.app import create_app

from media import make_video


@pytest.fixture
def settings(settings: Settings) -> Settings:
    """TestClient sends Host: testserver, so allow it next to the defaults."""
    return settings.model_copy(update={"api_allowed_hosts": [*settings.api_allowed_hosts, "testserver"]})


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


def _form(**over: str) -> dict[str, str]:
    data = {"source_language": "tr", "target_language": "en", "consent_confirmed": "true"}
    data.update(over)
    return data


def _post_file(client: TestClient, path: Path, name: str | None = None, **over: str) -> Any:
    with path.open("rb") as f:
        return client.post(
            "/api/jobs",
            data=_form(**over),
            files={"file": (name or path.name, f, "video/mp4")},
        )


def _post_fields(client: TestClient, **over: str) -> Any:
    """A multipart form with no file chosen, as the browser's FormData sends it."""
    return client.post("/api/jobs", data=_form(**over), files={"file": ("", b"", "application/octet-stream")})


def _uploads(settings: Settings) -> list[Path]:
    d = settings.data_dir / "uploads"
    return list(d.iterdir()) if d.exists() else []


def _set_status(sf: sessionmaker[Session], job_id: str, status: JobStatus) -> None:
    with sf() as s:
        s.execute(update(Job).where(Job.id == job_id).values(status=status.value))
        s.commit()


def test_health(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok"}


def test_create_job_201_then_duplicate_200(client: TestClient, settings: Settings, tmp_path: Path) -> None:
    video = make_video(tmp_path / "v.mp4")
    r1 = _post_file(client, video)
    assert r1.status_code == 201, r1.text
    body = r1.json()
    assert body["status"] == "QUEUED"
    assert body["pipeline"] == ["INGESTING", "EXTRACTING_AUDIO", "RENDERING_VIDEO"]
    assert body["source_language"] == "tr"
    r2 = _post_file(client, video)
    assert r2.status_code == 200
    assert r2.json()["id"] == body["id"]
    assert len(_uploads(settings)) == 1  # the duplicate's staged copy was deleted
    listing = client.get("/api/jobs").json()
    assert [j["id"] for j in listing] == [body["id"]]


def test_consent_required_422(client: TestClient, settings: Settings, tmp_path: Path) -> None:
    r = _post_file(client, make_video(tmp_path / "v.mp4"), consent_confirmed="false")
    assert r.status_code == 422
    assert "consent" in r.json()["detail"].lower()
    assert _uploads(settings) == []


def _fake_resolver(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answer the API's URL check with a public address; never a real DNS lookup."""
    import voxshift_api.app as app_mod

    asked: list[str] = []

    def resolve(host: str, port: int, type: int = socket.SOCK_STREAM) -> list[Any]:
        asked.append(host)
        return [(socket.AF_INET, type, 6, "", ("142.250.1.1", port))]

    real = app_mod.validate_url
    monkeypatch.setattr(app_mod, "validate_url", lambda url, st: real(url, st, resolve))
    return asked


def test_bad_language_and_missing_source_422(
    client: TestClient, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _fake_resolver(monkeypatch)
    r = _post_file(client, make_video(tmp_path / "v.mp4"), target_language="English")
    assert r.status_code == 422
    assert _uploads(settings) == []
    r = _post_fields(client)
    assert (r.status_code, r.json()) == (
        422,
        {"detail": "Provide exactly one of a video file or a source URL."},
    )
    r = _post_fields(client, source_url="https://www.youtube.com/watch?v=abc")
    assert r.status_code == 201, r.text
    assert (r.json()["status"], r.json()["original_filename"]) == (
        "QUEUED",
        "https://www.youtube.com/watch?v=abc",
    )
    assert asked == ["www.youtube.com"]


def test_invalid_url_422_readable(client: TestClient) -> None:
    r = client.post("/api/jobs", data=_form(source_url="ftp://example.com/x"))
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], str) and r.json()["detail"]


def test_both_file_and_url_422(client: TestClient, settings: Settings, tmp_path: Path) -> None:
    r = _post_file(client, make_video(tmp_path / "v.mp4"), source_url="https://www.youtube.com/watch?v=abc")
    assert r.status_code == 422
    assert _uploads(settings) == []


def test_upload_over_limit_413_leaves_no_partial(settings: Settings, tmp_path: Path) -> None:
    tiny = settings.model_copy(update={"max_upload_gb": 1e-6})  # about 1 KiB
    with TestClient(create_app(tiny)) as c:
        small_over = tmp_path / "small.bin"
        small_over.write_bytes(b"x" * 200_000)  # over the limit, under limit + 1 MiB: sink enforces
        r = _post_file(c, small_over)
        assert r.status_code == 413
        assert r.json()["detail"]
        big = tmp_path / "big.bin"
        big.write_bytes(b"x" * (2 * 2**20))  # Content-Length over limit + 1 MiB: rejected up front
        r = _post_file(c, big)
        assert r.status_code == 413
    assert _uploads(tiny) == []
    assert c.get("/api/jobs").json() == []


def test_chunked_upload_without_content_length_over_limit_413(settings: Settings) -> None:
    tiny = settings.model_copy(update={"max_upload_gb": 1e-6})
    boundary = "xBOUNDARYx"

    def body() -> Iterator[bytes]:
        yield (
            f"--{boundary}\r\nContent-Disposition: form-data; name=consent_confirmed\r\n\r\ntrue\r\n"
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.mp4"\r\n'
            "Content-Type: video/mp4\r\n\r\n"
        ).encode()
        for _ in range(50):
            yield b"y" * 65536
        yield f"\r\n--{boundary}--\r\n".encode()

    with TestClient(create_app(tiny)) as c:
        r = c.post(
            "/api/jobs",
            content=body(),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 413
        assert c.get("/api/jobs").json() == []
    assert _uploads(tiny) == []


def test_upload_disk_full_507_removes_partial(
    client: TestClient, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_write = UploadSink.write

    def full(self: UploadSink, chunk: bytes) -> None:
        real_write(self, chunk[: len(chunk) // 2])  # part of the upload reached the disk
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(UploadSink, "write", full)
    r = _post_file(client, make_video(tmp_path / "v.mp4"))
    assert r.status_code == 507
    assert r.json() == {"detail": "The disk is full; free some space and try again."}
    assert _uploads(settings) == []
    assert client.get("/api/jobs").json() == []


def test_oversized_text_field_rejected(client: TestClient, settings: Settings) -> None:
    r = client.post("/api/jobs", data=_form(glossary="g" * 70_000))
    assert r.status_code in (413, 422)
    assert _uploads(settings) == []


def test_unicode_filename_preserved_not_used_as_path(
    client: TestClient, settings: Settings, tmp_path: Path
) -> None:
    video = make_video(tmp_path / "v.mp4")
    r = _post_file(client, video, name="Kudüs Fatihi 1. Bölüm.mp4")
    assert r.status_code == 201
    assert r.json()["original_filename"] == "Kudüs Fatihi 1. Bölüm.mp4"
    r2 = _post_file(client, video, name="../../evil/..\\x.mp4", target_language="de")
    assert r2.status_code == 201
    assert r2.json()["original_filename"] == "x.mp4"
    assert all(p.suffix == ".part" and len(p.stem) == 32 for p in _uploads(settings))
    assert not (settings.data_dir.parent / "evil").exists()


def test_unknown_job_404(client: TestClient) -> None:
    bogus = uuid.uuid4().hex
    for path in ("", "/stages", "/artifacts", "/download", "/download/dubbed"):
        r = client.get(f"/api/jobs/{bogus}{path}")
        assert r.status_code == 404, path
        assert isinstance(r.json()["detail"], str)
    assert client.get(f"/api/jobs/{bogus}").json() == {"detail": "No such job."}
    assert client.post(f"/api/jobs/{bogus}/cancel").status_code == 404
    assert client.post(f"/api/jobs/{bogus}/retry").status_code == 404


def _completed(client: TestClient, settings: Settings, tmp_path: Path) -> str:
    r = _post_file(client, make_video(tmp_path / "v.mp4"), name="clip.mp4")
    assert r.status_code == 201
    run_worker(settings, once=True)
    return str(r.json()["id"])


def test_job_flows_to_completed_with_worker(client: TestClient, settings: Settings, tmp_path: Path) -> None:
    jid = _completed(client, settings, tmp_path)
    job = client.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "COMPLETED", job
    assert job["progress"] == pytest.approx(1.0)
    arts = client.get(f"/api/jobs/{jid}/artifacts").json()
    assert "dubbed" in {a["name"] for a in arts}
    assert all(set(a) == {"name", "kind", "size"} for a in arts)
    stages = client.get(f"/api/jobs/{jid}/stages").json()
    order = ["INGESTING", "EXTRACTING_AUDIO", "RENDERING_VIDEO"]
    assert [s["stage"] for s in stages] == sorted((s["stage"] for s in stages), key=order.index)
    full = client.get(f"/api/jobs/{jid}/download")
    assert full.status_code == 200
    assert "clip_dubbed" in full.headers["content-disposition"]
    assert len(full.content) == next(a["size"] for a in arts if a["name"] == "dubbed")


def test_download_supports_range(client: TestClient, settings: Settings, tmp_path: Path) -> None:
    jid = _completed(client, settings, tmp_path)
    r = client.get(f"/api/jobs/{jid}/download", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206
    assert len(r.content) == 100
    assert r.headers["content-range"].startswith("bytes 0-99/")
    full = client.get(f"/api/jobs/{jid}/download/dubbed")
    assert r.content == full.content[:100]


def test_download_by_name_never_accepts_paths(client: TestClient, settings: Settings, tmp_path: Path) -> None:
    jid = _completed(client, settings, tmp_path)
    for name in ("../voxshift.db", "%2e%2e%2fvoxshift.db", "/etc/passwd", "%2Fetc%2Fpasswd", "nope"):
        r = client.get(f"/api/jobs/{jid}/download/{name}")
        assert r.status_code == 404, name
        assert b"SQLite" not in r.content
    # a non-downloadable artifact is not reachable by name either
    assert client.get(f"/api/jobs/{jid}/download/source_48k").status_code == 404


def test_download_before_completion_404(client: TestClient, tmp_path: Path) -> None:
    jid = _post_file(client, make_video(tmp_path / "v.mp4")).json()["id"]
    r = client.get(f"/api/jobs/{jid}/download")
    assert r.status_code == 404
    assert r.json() == {"detail": "No output yet."}


def test_cancel_and_retry(client: TestClient, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = _post_file(client, make_video(tmp_path / "v.mp4")).json()["id"]
    assert client.post(f"/api/jobs/{jid}/retry").status_code == 409  # queued: nothing to retry
    r = client.post(f"/api/jobs/{jid}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "CANCELLED"
    assert client.post(f"/api/jobs/{jid}/cancel").status_code == 409
    with db() as s:
        s.execute(update(Job).where(Job.id == jid).values(current_stage="INGESTING", progress=0.4))
        s.commit()
    r = client.post(f"/api/jobs/{jid}/retry")
    assert r.status_code == 200
    assert r.json()["status"] == "QUEUED" and r.json()["current_stage"] is None
    assert r.json()["progress"] == 0.0
    _set_status(db, jid, JobStatus.FAILED)
    with db() as s:
        s.execute(update(Job).where(Job.id == jid).values(error_type="Fatal", error_message="boom"))
        s.commit()
    r = client.post(f"/api/jobs/{jid}/retry")
    assert r.status_code == 200
    assert r.json()["error_type"] is None and r.json()["error_message"] is None


def test_cancel_completed_409(client: TestClient, settings: Settings, tmp_path: Path) -> None:
    jid = _completed(client, settings, tmp_path)
    r = client.post(f"/api/jobs/{jid}/cancel")
    assert r.status_code == 409
    assert r.json() == {"detail": "The job cannot be cancelled in its current state."}


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "127.0.0.1.evil.example"])
def test_foreign_host_rejected_400(client: TestClient, settings: Settings, tmp_path: Path, host: str) -> None:
    """DNS rebinding: a page on another site resolves its own name to 127.0.0.1."""
    assert client.get("/api/health", headers={"Host": host}).status_code == 400
    assert client.get("/api/jobs", headers={"Host": host}).status_code == 400
    with make_video(tmp_path / "v.mp4").open("rb") as f:
        r = client.post(
            "/api/jobs", data=_form(), files={"file": ("v.mp4", f, "video/mp4")}, headers={"Host": host}
        )
    assert r.status_code == 400
    assert _uploads(settings) == []


def test_default_allowed_hosts_are_local(settings: Settings) -> None:
    allowed = [h for h in settings.api_allowed_hosts if h != "testserver"]
    assert allowed == ["127.0.0.1", "localhost"]
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8000") as c:
        assert c.get("/api/health").status_code == 200
    with TestClient(create_app(settings), base_url="http://localhost:8000") as c:
        assert c.get("/api/health").status_code == 200


@pytest.mark.parametrize(
    "origin",
    [
        "http://evil.example",
        "null",
        "http://127.0.0.1:9999",
        "https://localhost:5174",
        "http://testserver.evil",
    ],
)
def test_cross_site_post_refused_403(
    client: TestClient, settings: Settings, tmp_path: Path, origin: str
) -> None:
    """A form on another site can POST here without a CORS preflight; refuse it before reading the body."""
    r = _post_file(client, make_video(tmp_path / "v.mp4"))
    assert r.status_code == 201
    jid = r.json()["id"]
    refused = {"detail": "Cross-site request refused."}
    with make_video(tmp_path / "w.mp4", seconds=3.0).open("rb") as f:
        r2 = client.post(
            "/api/jobs", data=_form(), files={"file": ("w.mp4", f, "video/mp4")}, headers={"Origin": origin}
        )
    assert (r2.status_code, r2.json()) == (403, refused)
    r3 = client.post(f"/api/jobs/{jid}/cancel", headers={"Origin": origin})
    assert (r3.status_code, r3.json()) == (403, refused)
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "QUEUED"
    assert len(_uploads(settings)) == 1 and len(client.get("/api/jobs").json()) == 1


@pytest.mark.parametrize(
    "origin",
    ["http://127.0.0.1:8000", "http://localhost:8000", "http://127.0.0.1:5173", "http://localhost:5173"],
)
def test_same_origin_and_dev_server_posts_allowed(client: TestClient, tmp_path: Path, origin: str) -> None:
    with make_video(tmp_path / "v.mp4").open("rb") as f:
        r = client.post(
            "/api/jobs", data=_form(), files={"file": ("v.mp4", f, "video/mp4")}, headers={"Origin": origin}
        )
    assert r.status_code == 201, r.text
    assert client.post(f"/api/jobs/{r.json()['id']}/cancel", headers={"Origin": origin}).status_code == 200


def test_requests_without_origin_and_cross_site_reads_allowed(client: TestClient, tmp_path: Path) -> None:
    r = _post_file(client, make_video(tmp_path / "v.mp4"))  # no Origin: curl, the CLI
    assert r.status_code == 201
    got = client.get("/api/jobs", headers={"Origin": "http://evil.example"})
    assert got.status_code == 200
    assert "access-control-allow-origin" not in got.headers  # reads stay unreadable to other sites


def test_frontend_dist_mounted_after_api(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>hello ui</html>")
    monkeypatch.setenv("FRONTEND_DIST", str(dist))
    with TestClient(create_app(settings)) as c:
        assert "hello ui" in c.get("/").text
        assert c.get("/api/health").json() == {"status": "ok"}


def test_retry_accepts_completed(client: TestClient, settings: Settings, tmp_path: Path) -> None:
    jid = _completed(client, settings, tmp_path)
    r = client.post(f"/api/jobs/{jid}/retry")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "QUEUED" and body["current_stage"] is None and body["progress"] == 0.0
    assert client.post(f"/api/jobs/{jid}/retry").status_code == 409
    assert client.post(f"/api/jobs/{jid}/retry").json() == {
        "detail": "The job cannot be retried in its current state."
    }


def _batch(job_id: str, status: str, **kw: Any) -> RemoteBatch:
    return RemoteBatch(
        job_id=job_id,
        snapshot_hash="0" * 64,
        input_manifest_sha256="0" * 64,
        execution_host="kaggle",
        status=status,
        **kw,
    )


def test_job_out_includes_remote_state(client: TestClient, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = _post_file(client, make_video(tmp_path / "v.mp4")).json()["id"]
    assert client.get(f"/api/jobs/{jid}").json()["remote"] is None
    now = utcnow()
    url_old = "https://www.kaggle.com/datasets/tester/vs-in-old"
    url_a = "https://www.kaggle.com/datasets/tester/vs-in-aaa"
    url_b = "https://www.kaggle.com/code/tester/vs-run-aaa"
    with db() as s:
        old = _batch(
            jid, "FAILED", submitted_at=now - timedelta(hours=2), remote_finished_at=now - timedelta(hours=1)
        )
        new = _batch(
            jid,
            "SUBMITTED",
            submitted_at=now - timedelta(minutes=12),
            queue_metrics={"kernel_state": "queued"},
            transfer_metrics={"session_s": 33.5},
        )
        s.add_all([old, new])
        s.flush()
        s.add_all(
            [
                RemoteCopy(
                    batch_id=old.batch_id,
                    platform="kaggle",
                    remote_object_id="tester/vs-in-old",
                    kind="input_dataset",
                    cleanup_status="PENDING",
                ),
                RemoteCopy(
                    batch_id=new.batch_id,
                    platform="kaggle",
                    remote_object_id="tester/vs-in-aaa",
                    kind="input_dataset",
                    cleanup_status="PENDING",
                ),
                RemoteCopy(
                    batch_id=new.batch_id,
                    platform="kaggle",
                    remote_object_id="tester/vs-run-aaa",
                    kind="notebook",
                    cleanup_status="PENDING",
                ),
                RemoteCopy(
                    batch_id=new.batch_id,
                    platform="kaggle",
                    remote_object_id="tester/vs-run-aaa",
                    kind="output_version",
                    cleanup_status="PENDING",
                ),
                RemoteCopy(
                    batch_id=new.batch_id,
                    platform="kaggle",
                    remote_object_id="tester/gone",
                    kind="output_version",
                    cleanup_status="DELETED",
                ),
            ]
        )
        s.commit()
        new_id = new.batch_id
    remote = client.get(f"/api/jobs/{jid}").json()["remote"]
    assert remote["batch_id"] == new_id and remote["status"] == "SUBMITTED"
    assert 11 * 60 < remote["queued_or_running_s"] < 14 * 60
    assert remote["session_s"] == 33.5
    assert remote["remote_finished_at"] is None
    assert remote["cleanup_pending"] == [url_old]  # the open batch of a queued job is in use (I1)
    with db() as s:
        s.execute(update(Job).where(Job.id == jid).values(status="FAILED"))
        s.commit()
    assert client.get(f"/api/jobs/{jid}").json()["remote"]["cleanup_pending"] == [url_old, url_a, url_b]
    with db() as s:
        b = s.get(RemoteBatch, new_id)
        assert b is not None
        b.status = "IMPORTED"
        s.commit()
    done = client.get(f"/api/jobs/{jid}").json()["remote"]
    assert done["status"] == "IMPORTED" and done["queued_or_running_s"] is None


def test_latest_batch_is_the_newest_even_when_unsubmitted(
    client: TestClient, db: sessionmaker[Session], tmp_path: Path
) -> None:
    from dubber.remote.kaggle_batches import latest_batch

    jid = _post_file(client, make_video(tmp_path / "v.mp4")).json()["id"]
    with db() as s:
        s.add(_batch(jid, "SUBMITTED", submitted_at=utcnow() - timedelta(hours=1)))
        s.flush()
        newer = _batch(jid, "EXPORTED")
        s.add(newer)
        s.commit()
        newer_id = newer.batch_id
    with db() as s:
        got = latest_batch(s, jid)
        assert got is not None and got.batch_id == newer_id
    assert client.get(f"/api/jobs/{jid}").json()["remote"]["status"] == "EXPORTED"


def test_job_out_reports_the_kernel_state_the_stage_records(
    client: TestClient, db: sessionmaker[Session], tmp_path: Path
) -> None:
    """I2: the stage stores KernelState values through `record_poll` (lower case); the API normalises
    them once to upper-case names. "running N min" counts from first_running_at (`running_s`), while
    `queued_or_running_s` still counts from the submit. No invented fixtures: the real record_poll."""
    from dubber.remote import kaggle_batches as kb
    from dubber.remote.kaggle import KernelState

    jid = _post_file(client, make_video(tmp_path / "v.mp4")).json()["id"]
    now = utcnow()
    with db() as s:
        batch = _batch(jid, "SUBMITTED", submitted_at=now - timedelta(minutes=30))
        s.add(batch)
        s.commit()
        bid = batch.batch_id

    def remote() -> dict[str, Any]:
        out: dict[str, Any] = client.get(f"/api/jobs/{jid}").json()["remote"]
        return out

    kb.record_poll(db, bid, KernelState.QUEUED, None, changed=True)
    r = remote()
    assert r["kernel_state"] == "QUEUED" and r["running_s"] is None
    assert 29 * 60 < r["queued_or_running_s"] < 32 * 60
    started = kb.iso(now - timedelta(minutes=4))
    kb.record_poll(db, bid, KernelState.RUNNING, started, changed=True)
    r = remote()
    assert r["kernel_state"] == "RUNNING" and 3 * 60 < r["running_s"] < 6 * 60
    assert 29 * 60 < r["queued_or_running_s"] < 32 * 60
    for state in KernelState:
        kb.record_poll(db, bid, state, started, changed=True)
        assert remote()["kernel_state"] == state.name
    with db() as s:
        b = s.get(RemoteBatch, bid)
        assert b is not None
        b.queue_metrics = {**b.queue_metrics, "kernel_state": "something new"}
        s.commit()
    assert remote()["kernel_state"] == "UNKNOWN"
    with db() as s:
        b = s.get(RemoteBatch, bid)
        assert b is not None
        b.status = "IMPORTED"
        s.commit()
    r = remote()
    assert r["running_s"] is None and r["queued_or_running_s"] is None
