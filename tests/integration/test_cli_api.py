"""`dubber api` must not silently share its port with another program (e.g. a Docker container on 8000)."""

import socket
from collections.abc import Iterator

import pytest
import uvicorn
from dubber.cli import main
from dubber.config import Settings


def _listener(family: socket.AddressFamily, address: str) -> socket.socket:
    s = socket.socket(family, socket.SOCK_STREAM)
    s.bind((address, 0))
    s.listen()
    return s


@pytest.fixture
def no_uvicorn(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, object]]]:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: calls.append({"args": a, **kw}))
    yield calls


def test_api_refuses_when_port_is_taken(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_uvicorn: list[dict[str, object]],
) -> None:
    with _listener(socket.AF_INET, "127.0.0.1") as other:
        port = other.getsockname()[1]
        monkeypatch.setenv("API_PORT", str(port))
        assert main(["api"]) == 1
    err = capsys.readouterr().err
    assert f"Port {port} is already in use" in err
    assert "API_PORT=" in err
    assert no_uvicorn == []


@pytest.mark.skipif(not socket.has_ipv6, reason="no IPv6")
def test_api_refuses_when_only_ipv6_localhost_is_taken(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_uvicorn: list[dict[str, object]],
) -> None:
    # A wildcard IPv6 listener (as Docker publishes ports) answers on ::1, where "localhost" goes first.
    with _listener(socket.AF_INET6, "::1") as other:
        port = other.getsockname()[1]
        monkeypatch.setenv("API_PORT", str(port))
        assert main(["api"]) == 1
    assert f"Port {port} is already in use" in capsys.readouterr().err
    assert no_uvicorn == []


def test_api_starts_and_prints_the_address_when_port_is_free(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_uvicorn: list[dict[str, object]],
) -> None:
    with _listener(socket.AF_INET, "127.0.0.1") as probe_socket:
        port = probe_socket.getsockname()[1]
    monkeypatch.setenv("API_PORT", str(port))
    assert main(["api"]) == 0
    assert f"http://127.0.0.1:{port}" in capsys.readouterr().out
    assert len(no_uvicorn) == 1
    assert no_uvicorn[0]["host"] == "127.0.0.1"
    assert no_uvicorn[0]["port"] == port
