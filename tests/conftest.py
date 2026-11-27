from collections.abc import Iterator
from pathlib import Path

import pytest
from dubber.config import Settings, get_settings
from sqlalchemy.orm import Session, sessionmaker


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    try:
        yield get_settings()
    finally:
        get_settings.cache_clear()


@pytest.fixture
def db(settings: Settings) -> sessionmaker[Session]:
    from dubber.db.session import open_db

    return open_db(settings)
