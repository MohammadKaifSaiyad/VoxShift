"""ec35: duplicate submission yields the same job; ec51: duration limit; source extension."""

import json
import socket
import sys
from pathlib import Path

import pytest
from dubber.cli import main
from dubber.config import Settings
from dubber.db.models import Artifact, Job, JobStatus
from dubber.errors import Fatal, Retryable
from dubber.ffmpeg import probe
from dubber.jobs import JobRequest, create_job, stream_to_file
from dubber.url_ingest import UrlRejected, download, fetch_metadata, validate_url
from dubber.worker import run_worker
from ingest_helpers import ingest, load, upload_job
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from media import make_video

FAKE = str(Path(__file__).resolve().parents[1] / "mocks" / "fake_ytdlp.py")
YT = "https://www.youtube.com/watch?v=abc"


def _resolver_to(addr: str):  # type: ignore[no-untyped-def]
    def resolve(host, port, type=socket.SOCK_STREAM):  # type: ignore[no-untyped-def]
        family = socket.AF_INET6 if ":" in addr else socket.AF_INET
        return [(family, type, 6, "", (addr, port))]

    return resolve


def _no_net(host, port, type=socket.SOCK_STREAM):  # type: ignore[no-untyped-def]
    raise AssertionError("resolver must not be reached")


def _fake_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"ytdlp_command": [sys.executable, FAKE]})


def test_ec01_invalid_url(settings: Settings) -> None:
    for bad in [
        "not a url",
        "ftp://x.y",
        "",
        "https://",
        "https://user@www.youtube.com/x",
        "https://www.youtube.com:8080/x",
    ]:
        with pytest.raises(UrlRejected) as ei:
            validate_url(bad, settings, _no_net)
        assert ei.value.user_message
    with pytest.raises(UrlRejected, match="http"):
        validate_url("ftp://x.y", settings, _no_net)


def test_ec02_unsupported_url(settings: Settings) -> None:
    for bad in ["https://vimeo.com/1", "http://127.0.0.1/x", "http://[::1]/", "https://evilyoutube.com/x"]:
        with pytest.raises(UrlRejected):
            validate_url(bad, settings, _no_net)
    for addr in [
        "10.0.0.5",
        "100.64.1.1",
        "127.0.0.1",
        "169.254.1.1",
        "fd00::1",
        "::ffff:10.0.0.5",
        "0.0.0.0",
    ]:
        with pytest.raises(UrlRejected, match="not allowed"):
            validate_url(YT, settings, _resolver_to(addr))


def test_validate_url_accepts_youtube(settings: Settings) -> None:
    ok = _resolver_to("142.250.1.1")
    for u in [YT, "https://youtu.be/abc", "http://youtube.com/watch?v=1", "https://m.youtube.com:443/x"]:
        assert validate_url(u, settings, ok) == u


def test_validate_url_dns_failure(settings: Settings) -> None:
    def boom(host, port, type=socket.SOCK_STREAM):  # type: ignore[no-untyped-def]
        raise socket.gaierror("nope")

    with pytest.raises(UrlRejected, match="resolve"):
        validate_url(YT, settings, boom)


def test_ec03_unavailable_video(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FAKE_YTDLP_MODE", "private")
    log = tmp_path / "s" / "stderr.log"
    with pytest.raises(Fatal, match="private or unavailable"):
        fetch_metadata(YT, _fake_settings(settings), stderr_log=log)


def test_ec04_download_failure(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FAKE_YTDLP_MODE", "http503")
    with pytest.raises(Retryable, match="will retry"):
        download(YT, tmp_path / "dl", _fake_settings(settings), stderr_log=tmp_path / "e.log")


def test_stderr_only_in_log(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FAKE_YTDLP_MODE", "private")
    log = tmp_path / "a" / "b" / "stderr.log"
    with pytest.raises(Fatal) as ei:
        fetch_metadata(YT, _fake_settings(settings), stderr_log=log)
    assert "Private video" in log.read_text()
    assert "Private video" not in ei.value.user_message
    assert "fakeid" not in ei.value.user_message


def test_fetch_metadata_ok(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FAKE_YTDLP_MODE", "ok")
    md = fetch_metadata(YT, _fake_settings(settings), stderr_log=tmp_path / "e.log")
    assert (md.id, md.title, md.duration_s, md.extractor) == ("fakeid", "Fake", 10.0, "youtube")


def test_download_ok(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = make_video(tmp_path / "src.mp4", seconds=1.0)
    monkeypatch.setenv("FAKE_YTDLP_MODE", "ok")
    monkeypatch.setenv("FAKE_YTDLP_SOURCE", str(src))
    dest = tmp_path / "dl"
    out = download(YT, dest, _fake_settings(settings), stderr_log=tmp_path / "e.log")
    assert out.is_file() and out.resolve().is_relative_to(dest.resolve())
    assert probe(out, settings).duration_s > 0


def test_download_missing_binary(settings: Settings, tmp_path: Path) -> None:
    s = settings.model_copy(update={"ytdlp_command": [str(tmp_path / "nope-yt-dlp")]})
    with pytest.raises(Fatal, match="not installed"):
        fetch_metadata(YT, s, stderr_log=tmp_path / "e.log")


def test_ec35_same_upload_twice_same_job(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    ids = []
    flags = []
    for i in range(2):
        dest = tmp_path / f"{i}.part"
        sha, _ = stream_to_file(iter([b"same-bytes"]), dest, 1024)
        with db() as s:
            job, created = create_job(
                s, settings, JobRequest(source_path=dest, consent_confirmed=True), source_sha256=sha
            )
            ids.append(job.id)
            flags.append(created)
    assert ids[0] == ids[1] and flags == [True, False]


def test_ec51_duration_limit_upload(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    s = settings.model_copy(update={"max_video_minutes": 0.05})
    jid = upload_job(db, s, make_video(tmp_path / "v.mp4", seconds=4.0))
    assert ingest(db, s, jid) == JobStatus.FAILED
    msg = load(db, jid).error_message or ""
    assert "limit" in msg and "MAX_VIDEO_MINUTES" in msg and "0.05" in msg


def _url_job(db: sessionmaker[Session], settings: Settings) -> str:
    with db() as s:
        job, _ = create_job(
            s, settings, JobRequest(source_url=YT, consent_confirmed=True), source_sha256=None
        )
        return job.id


def _patch_resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    import dubber.stages_impl.ingest as mod

    orig = mod.validate_url
    monkeypatch.setattr(mod, "validate_url", lambda u, st: orig(u, st, _resolver_to("142.250.1.1")))


def test_ec51_duration_limit_url_no_download(
    settings: Settings, db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log = tmp_path / "yt.log"
    monkeypatch.setenv("FAKE_YTDLP_MODE", "long")
    monkeypatch.setenv("FAKE_YTDLP_LOG", str(log))
    _patch_resolver(monkeypatch)
    s = _fake_settings(settings)
    jid = _url_job(db, s)
    assert ingest(db, s, jid) == JobStatus.FAILED
    assert "limit" in (load(db, jid).error_message or "")
    calls = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert calls and all("-o" not in c for c in calls)


def test_url_ingest_downloads_and_hashes(
    settings: Settings, db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = make_video(tmp_path / "src.mp4", seconds=2.0)
    monkeypatch.setenv("FAKE_YTDLP_MODE", "ok")
    monkeypatch.setenv("FAKE_YTDLP_SOURCE", str(src))
    _patch_resolver(monkeypatch)
    s = _fake_settings(settings)
    jid = _url_job(db, s)
    assert ingest(db, s, jid) == JobStatus.COMPLETED
    job = load(db, jid)
    from dubber.hashing import sha256_file

    assert job.source_sha256 == sha256_file(src)
    assert (settings.data_dir / "jobs" / jid / "source" / "source.mp4").is_file()


def test_source_ext_from_container_not_filename(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    media = make_video(tmp_path / "clip.mp4")
    renamed = tmp_path / "clip.txt"
    renamed.write_bytes(media.read_bytes())
    jid = upload_job(db, settings, renamed)
    assert ingest(db, settings, jid) == JobStatus.COMPLETED
    root = settings.data_dir / "jobs" / jid
    assert (root / "source" / "source.mp4").is_file() and (root / "source" / "probe.json").is_file()
    with db() as s:
        arts = {a.name: a for a in s.scalars(select(Artifact).where(Artifact.job_id == jid))}
    assert arts["source"].kind == "source" and not arts["source"].downloadable
    assert arts["probe"].kind == "analysis" and not arts["probe"].downloadable
    assert load(db, jid).source_sha256


def test_rerun_after_staged_upload_deleted(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4"))
    assert ingest(db, settings, jid) == JobStatus.COMPLETED
    staged = Path(str(load(db, jid).metadata_json["upload_path"]))
    assert staged.is_file()  # linked, never moved
    staged.unlink()
    with db() as s:
        job = s.get(type(load(db, jid)), jid)
        assert job is not None
        job.status = JobStatus.QUEUED.value
        s.commit()
    s2 = settings.model_copy(update={"max_video_minutes": 60})
    assert ingest(db, s2, jid) == JobStatus.COMPLETED


def test_missing_upload_fails(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4"))
    Path(str(load(db, jid).metadata_json["upload_path"])).unlink()
    assert ingest(db, settings, jid) == JobStatus.FAILED
    assert load(db, jid).error_message == "The uploaded file is missing; please upload it again."


def test_ec36_job_survives_client_disconnect(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = make_video(tmp_path / "v.mp4")
    with db() as s:
        job, _ = create_job(
            s,
            settings,
            JobRequest(source_path=video, original_filename="v.mp4", consent_confirmed=True),
            source_sha256="0" * 64,
        )
        jid = job.id
    run_worker(settings, once=True)
    with db() as s:
        assert s.get(Job, jid).status == JobStatus.COMPLETED.value  # type: ignore[union-attr]
    assert main(["jobs", "list"]) == 0
    listing = capsys.readouterr().out
    assert jid in listing and "COMPLETED" in listing
    assert main(["jobs", "show", jid]) == 0
    shown = capsys.readouterr().out
    assert "RENDERING_VIDEO" in shown and "dubbed" in shown
