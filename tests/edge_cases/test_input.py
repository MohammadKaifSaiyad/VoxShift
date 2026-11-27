"""ec35: duplicate submission yields the same job."""

import socket
import sys
from pathlib import Path

import pytest
from dubber.config import Settings
from dubber.errors import Fatal, Retryable
from dubber.ffmpeg import probe
from dubber.jobs import JobRequest, create_job, stream_to_file
from dubber.url_ingest import UrlRejected, download, fetch_metadata, validate_url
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
