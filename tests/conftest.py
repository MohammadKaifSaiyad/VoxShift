import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from dubber.config import Settings, get_settings
from sqlalchemy.orm import Session, sessionmaker

_DNS_EVENTS = frozenset(
    {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex", "socket.gethostbyaddr"}
)
_dns_lookups: list[str] = []
_dns_guard_on: list[bool] = [False]


def _audit(event: str, args: tuple[object, ...]) -> None:
    if _dns_guard_on[0] and event in _DNS_EVENTS:
        host = str(args[0]) if args else event
        _dns_lookups.append(host)
        raise RuntimeError(f"Tests must not touch the network (lookup of {host!r} blocked)")


sys.addaudithook(_audit)  # audit hooks cannot be removed; the fixture switches the guard on per test


@pytest.fixture(autouse=True)
def _no_dns_lookups() -> Iterator[None]:
    """Tests must never touch the network: block host-name lookups and fail the test that tried one."""
    start = len(_dns_lookups)
    _dns_guard_on[0] = True
    try:
        yield
    finally:
        _dns_guard_on[0] = False
    hosts = sorted(set(_dns_lookups[start:]))
    assert not hosts, f"the test tried to look up host names (network access): {hosts}"


@pytest.fixture
def settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[Settings]:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    # S28: the shipped default is the slice; tests run pass-through unless marked slice.
    mode = "slice" if request.node.get_closest_marker("slice") else "passthrough"
    monkeypatch.setenv("PIPELINE", mode)
    # Tests never run the real Kaggle CLI (uvx): a fake answers unless a test points elsewhere.
    fake = Path(__file__).resolve().parent / "mocks" / "fake_kaggle.py"
    monkeypatch.setenv("KAGGLE_CLI", json.dumps([sys.executable, str(fake)]))
    monkeypatch.setenv("FAKE_KAGGLE_DIR", str(tmp_path / "fake_kaggle_default"))
    get_settings.cache_clear()
    try:
        yield get_settings()
    finally:
        get_settings.cache_clear()


@pytest.fixture
def db(settings: Settings) -> sessionmaker[Session]:
    from dubber.db.session import open_db

    return open_db(settings)
