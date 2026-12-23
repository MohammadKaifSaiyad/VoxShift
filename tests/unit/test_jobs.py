import errno
from collections.abc import Iterator
from pathlib import Path

import pytest
from dubber.config import Settings
from dubber.db.models import Job
from dubber.errors import Fatal
from dubber.jobs import (
    JobRequest,
    UploadSink,
    UploadTooLarge,
    create_job,
    normalize_url,
    requeue_for_rerun,
    staged_upload_path,
    stream_to_file,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

MIB = 1024 * 1024


def _src(tmp_path: Path, content: bytes = b"video-bytes") -> Path:
    p = tmp_path / "ep.mp4"
    p.write_bytes(content)
    return p


def test_settings_default_data_dir_is_absolute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert Settings().data_dir.is_absolute()


def test_consent_required(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    req = JobRequest(source_path=_src(tmp_path), consent_confirmed=False)
    with db() as s, pytest.raises(ValueError, match="consent_confirmed must be true"):
        create_job(s, settings, req, source_sha256="a" * 64)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"source_url": "https://example.com/v", "source_path": "PATH"},
        {"source_url": "https://example.com/v", "source_language": "Turkish"},
        {"source_url": "https://example.com/v", "target_language": "e"},
        {"source_path": "MISSING"},
    ],
)
def test_validation_errors(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, kwargs: dict[str, object]
) -> None:
    kw = dict(kwargs)
    if kw.get("source_path") == "PATH":
        kw["source_path"] = _src(tmp_path)
    elif kw.get("source_path") == "MISSING":
        kw["source_path"] = tmp_path / "nope.mp4"
    req = JobRequest(consent_confirmed=True, **kw)  # type: ignore[arg-type]
    with db() as s, pytest.raises(ValueError):
        create_job(s, settings, req, source_sha256="a" * 64)


def test_create_upload_job_fields(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    p = _src(tmp_path)
    req = JobRequest(
        source_path=p, original_filename="Episode 1.mp4", consent_confirmed=True, audio_stream_index=1
    )
    with db() as s:
        job, created = create_job(s, settings, req, source_sha256="b" * 64)
        assert created
        assert job.status == "QUEUED" and job.source_type == "upload"
        assert job.consent_confirmed and job.source_sha256 == "b" * 64
        assert job.original_filename == "Episode 1.mp4"
        assert job.metadata_json["upload_path"] == str(p)
        assert job.config_snapshot["audio_stream_index"] == 1
        assert job.config_snapshot["max_video_minutes"] == settings.max_video_minutes
    assert p.exists()


def test_ec35_duplicate_submission(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    p = _src(tmp_path)
    req = JobRequest(source_path=p, consent_confirmed=True)
    with db() as s:
        a, ca = create_job(s, settings, req, source_sha256="c" * 64)
        b, cb = create_job(s, settings, req, source_sha256="c" * 64)
        assert ca is True and cb is False and a.id == b.id
        assert s.scalar(select(func.count()).select_from(Job)) == 1
    assert p.exists()  # create_job never deletes files


def test_config_change_changes_key(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    p = _src(tmp_path)
    with db() as s:
        a, _ = create_job(
            s, settings, JobRequest(source_path=p, consent_confirmed=True), source_sha256="d" * 64
        )
        b, cb = create_job(
            s,
            settings,
            JobRequest(source_path=p, consent_confirmed=True, pause_after_translation=True),
            source_sha256="d" * 64,
        )
        assert cb and a.id != b.id


def test_concurrent_duplicate_yields_one_job(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    req = JobRequest(source_url="https://youtu.be/abc", consent_confirmed=True)
    s1, s2 = db(), db()
    try:
        j1, c1 = create_job(s1, settings, req, source_sha256=None)
        j2, c2 = create_job(s2, settings, req, source_sha256=None)
        assert j1.id == j2.id
        assert sorted([c1, c2]) == [False, True]
        with db() as s:
            assert s.scalar(select(func.count()).select_from(Job)) == 1
    finally:
        s1.close()
        s2.close()


def test_url_job(db: sessionmaker[Session], settings: Settings) -> None:
    req = JobRequest(source_url="https://youtu.be/abc#t=1", consent_confirmed=True)
    with db() as s:
        job, _ = create_job(s, settings, req, source_sha256=None)
        assert job.source_type == "url" and job.source_url == "https://youtu.be/abc#t=1"
        assert job.original_filename
        assert job.source_sha256 is None


def test_stream_to_file_is_chunked_and_limited(tmp_path: Path) -> None:
    consumed = 0

    def gen() -> Iterator[bytes]:
        nonlocal consumed
        for _ in range(1000):
            consumed += 1
            yield b"x" * MIB

    dest = tmp_path / "up" / "f.part"
    with pytest.raises(UploadTooLarge) as ei:
        stream_to_file(gen(), dest, 3 * MIB)
    assert consumed <= 5
    assert not dest.exists()
    assert isinstance(ei.value, Fatal)
    assert "MAX_UPLOAD_GB" in ei.value.user_message


def test_stream_to_file_ok(tmp_path: Path) -> None:
    import hashlib

    dest = tmp_path / "f.part"
    sha, size = stream_to_file(iter([b"ab", b"cd", b""]), dest, 100)
    assert size == 4 and sha == hashlib.sha256(b"abcd").hexdigest()
    assert dest.read_bytes() == b"abcd"


def test_upload_sink_semantics(tmp_path: Path) -> None:
    dest = tmp_path / "a.part"
    sink = UploadSink(dest, 10)
    with pytest.raises(FileExistsError):
        UploadSink(dest, 10)
    sink.abort()
    sink.abort()
    assert not dest.exists()
    with pytest.raises(RuntimeError), UploadSink(tmp_path / "b.part", 10) as s2:
        s2.write(b"abc")
        raise RuntimeError("boom")
    assert not (tmp_path / "b.part").exists()


def test_upload_sink_abort_removes_partial_when_the_disk_is_full(tmp_path: Path) -> None:
    """On ENOSPC the final flush in close() fails too; the partial must still go."""

    class _FullDisk:
        def __init__(self, real: object) -> None:
            self.real = real

        def close(self) -> None:
            self.real.close()  # type: ignore[attr-defined]
            raise OSError(errno.ENOSPC, "No space left on device")

    dest = tmp_path / "a.part"
    sink = UploadSink(dest, 100)
    sink.write(b"abc")
    sink._f = _FullDisk(sink._f)  # type: ignore[assignment]
    sink.abort()
    assert not dest.exists()


def test_staged_upload_path(settings: Settings) -> None:
    p = staged_upload_path(settings)
    assert p.parent == settings.data_dir / "uploads" and p.suffix == ".part"
    assert p != staged_upload_path(settings)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://www.youtube.com/watch?v=abc&list=PL1&t=5", "https://www.youtube.com/watch?v=abc"),
        ("HTTPS://WWW.YouTube.com/watch?v=abc#t=1", "https://www.youtube.com/watch?v=abc"),
        ("https://youtu.be/abc?t=3", "https://www.youtube.com/watch?v=abc"),
        ("https://m.youtube.com/watch?v=abc&feature=x", "https://www.youtube.com/watch?v=abc"),
        ("https://music.youtube.com/watch?v=abc&list=z", "https://www.youtube.com/watch?v=abc"),
        ("https://youtube.com/watch?v=abc", "https://www.youtube.com/watch?v=abc"),
        ("https://Example.com/v?b=2&a=1#frag", "https://example.com/v?a=1&b=2"),
    ],
)
def test_youtube_url_normalization(raw: str, expected: str) -> None:
    assert normalize_url(raw) == expected


def test_config_snapshot_includes_pipeline(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    req = JobRequest(source_path=_src(tmp_path), consent_confirmed=True)
    other = settings.model_copy(update={"pipeline": "slice"})
    with db() as s:
        a, _ = create_job(s, settings, req, source_sha256="c" * 64)
        b, _ = create_job(s, other, req, source_sha256="c" * 64)
        assert a.config_snapshot["pipeline"] == "passthrough" and b.config_snapshot["pipeline"] == "slice"
        assert a.idempotency_key != b.idempotency_key


@pytest.mark.parametrize("status", ["COMPLETED", "FAILED", "CANCELLED"])
def test_requeue_for_rerun_resets_warnings(db: sessionmaker[Session], status: str) -> None:
    """M2: "Run again" and Retry start with no warnings, so lines from an earlier run (for example
    "no_speech_dubbed" next to a later "2 lines sped up") never pile up or contradict each other."""
    with db() as s:
        job = Job(
            status=status, source_type="upload", original_filename="a.mp4", source_language="tr",
            target_language="en", idempotency_key=f"rerun-{status}",
            warnings=["no_speech_dubbed", "quiet_audio"],
        )  # fmt: skip
        s.add(job)
        s.commit()
        assert requeue_for_rerun(s, job.id)
        s.refresh(job)
        assert (job.status, job.warnings) == ("QUEUED", [])
