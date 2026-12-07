import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from dubber.config import Settings
from dubber.errors import Fatal
from dubber.remote.kaggle import (
    KaggleClient,
    KaggleNotSetUp,
    KaggleTransient,
    KernelState,
)

FAKE = Path(__file__).resolve().parents[1] / "mocks" / "fake_kaggle.py"
SECRET_STDERR = "Connection reset by peer"


@pytest.fixture
def fake_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "fake"
    d.mkdir()
    monkeypatch.setenv("FAKE_KAGGLE_DIR", str(d))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for var in ("FAKE_KAGGLE_MODE", "FAKE_KAGGLE_RESULT_FACTORY", "FAKE_KAGGLE_USER", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    return d


@pytest.fixture
def client(settings: Settings, fake_dir: Path) -> KaggleClient:
    s = settings.model_copy(update={"kaggle_cli": [sys.executable, str(FAKE)], "kaggle_username": "fakeuser"})
    return KaggleClient(s)


def _calls(fake_dir: Path) -> list[list[str]]:
    p = fake_dir / "calls.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def _kernel_folder(tmp_path: Path, *, private: bool | None = True, dataset: str = "fakeuser/ds1") -> Path:
    f = tmp_path / "kernel"
    f.mkdir(exist_ok=True)
    meta: dict[str, object] = {"id": "fakeuser/k1", "dataset_sources": [dataset]}
    if private is not None:
        meta["is_private"] = private
    (f / "kernel-metadata.json").write_text(json.dumps(meta))
    (f / "run.py").write_text("print('hi')\n")
    return f


def _dataset(client: KaggleClient, tmp_path: Path) -> str:
    folder = tmp_path / "ds"
    folder.mkdir(exist_ok=True)
    (folder / "audio.wav").write_bytes(b"RIFF")
    return client.create_dataset(folder, "ds1", "DS One")


def test_status_maps_states(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_dir: Path
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path), 3600)
    assert ref == "fakeuser/k1"
    states = [client.status(ref) for _ in range(4)]
    assert states == [KernelState.QUEUED, KernelState.RUNNING, KernelState.COMPLETE, KernelState.COMPLETE]


def test_status_error_and_unknown(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_dir: Path
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error")
    _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path), 3600)
    assert client.status(ref) is KernelState.ERROR
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "weird_status")
    ref = client.push_kernel(_kernel_folder(tmp_path), 3600)
    assert client.status(ref) is KernelState.UNKNOWN


def test_push_uses_real_argument_shapes(client: KaggleClient, tmp_path: Path, fake_dir: Path) -> None:
    _dataset(client, tmp_path)
    client.push_kernel(_kernel_folder(tmp_path), 5400)
    push = next(c for c in _calls(fake_dir) if c[:2] == ["kernels", "push"])
    assert "--accelerator" in push and push[push.index("--accelerator") + 1] == "NvidiaTeslaT4"
    assert push[push.index("--timeout") + 1] == "5400"


def test_push_refuses_non_private_folder(client: KaggleClient, tmp_path: Path, fake_dir: Path) -> None:
    for private in (False, None):
        with pytest.raises(Fatal):
            client.push_kernel(_kernel_folder(tmp_path, private=private), 3600)
    assert not any(c[:2] == ["kernels", "push"] for c in _calls(fake_dir))


def test_not_logged_in_is_not_set_up(
    client: KaggleClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "unauthorized")
    with pytest.raises(KaggleNotSetUp) as ei:
        client.status("fakeuser/k1")
    assert "dubber doctor" in ei.value.user_message


def test_transient_on_connection_reset(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_dir: Path
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "flaky")
    _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path), 3600)
    with pytest.raises(KaggleTransient):
        client.status(ref)
    assert client.status(ref) is KernelState.COMPLETE


def test_timeout_is_transient(client: KaggleClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise subprocess.TimeoutExpired(cmd="kaggle", timeout=1)

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(KaggleTransient):
        client.status("fakeuser/k1")


def test_missing_cli_is_not_set_up(settings: Settings, fake_dir: Path) -> None:
    c = KaggleClient(settings.model_copy(update={"kaggle_cli": ["/no/such/kaggle-binary"]}))
    with pytest.raises(KaggleNotSetUp):
        c.status("fakeuser/k1")


def test_delete_returns_false_when_unsupported(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "no_delete")
    ds = _dataset(client, tmp_path)
    assert client.delete_dataset(ds) is False
    assert client.delete_kernel("fakeuser/k1") is False


def test_delete_returns_true_when_supported(client: KaggleClient, tmp_path: Path, fake_dir: Path) -> None:
    ds = _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path), 3600)
    assert client.delete_kernel(ref) is True
    assert client.delete_dataset(ds) is True
    deletes = [c for c in _calls(fake_dir) if c[1] == "delete"]
    assert all("-y" in c for c in deletes) and len(deletes) == 2


def test_dataset_metadata_is_private(client: KaggleClient, tmp_path: Path, fake_dir: Path) -> None:
    ref = _dataset(client, tmp_path)
    assert ref == "fakeuser/ds1"
    meta = json.loads((tmp_path / "ds" / "dataset-metadata.json").read_text())
    assert meta == {
        "title": "DS One",
        "id": "fakeuser/ds1",
        "licenses": [{"name": "unknown"}],
        "isPrivate": True,
    }
    create = next(c for c in _calls(fake_dir) if c[:2] == ["datasets", "create"])
    assert "--public" not in create and "-u" not in create


def test_download_output_uses_factory(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", "tests.mocks.kaggle_result_factory:factory")
    ds = _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path, dataset=ds), 3600)
    dest = tmp_path / "out"
    client.download_output(ref, dest)
    with zipfile.ZipFile(dest / "result.zip") as z:
        assert z.read("seen.txt") == b"audio.wav"


def test_download_output_placeholder_without_factory(client: KaggleClient, tmp_path: Path) -> None:
    ds = _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path, dataset=ds), 3600)
    client.download_output(ref, tmp_path / "out")
    assert zipfile.is_zipfile(tmp_path / "out" / "result.zip")


def test_username_order(settings: Settings, fake_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = settings.model_copy(update={"kaggle_cli": [sys.executable, str(FAKE)], "kaggle_username": None})
    with pytest.raises(KaggleNotSetUp) as ei:
        KaggleClient(base).username()
    assert "KAGGLE_USERNAME" in ei.value.user_message
    monkeypatch.setenv("FAKE_KAGGLE_USER", "cfguser")
    assert KaggleClient(base).username() == "cfguser"
    withname = base.model_copy(update={"kaggle_username": "settingsuser"})
    assert KaggleClient(withname).username() == "settingsuser"


def test_check_reports_token_presence(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = client.check()
    assert res.cli_ok and not res.token_present and res.username == "fakeuser"
    (tmp_path / "home" / ".kaggle").mkdir(parents=True)
    (tmp_path / "home" / ".kaggle" / "access_token").write_text("SECRET")
    assert client.check().token_present
    (tmp_path / "home" / ".kaggle" / "access_token").unlink()
    monkeypatch.setenv("KAGGLE_API_TOKEN", "x")
    assert client.check().token_present


def test_token_never_read(client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kdir = tmp_path / "home" / ".kaggle"
    kdir.mkdir(parents=True)
    for name in ("access_token", "kaggle.json"):
        (kdir / name).write_text("SECRET")

    def refuse(self: Path, *a: object, **k: object) -> None:
        raise AssertionError(f"read {self}")

    real_open = Path.open

    def guarded_open(self: Path, *a: object, **k: object):  # type: ignore[no-untyped-def]
        if self.parent == kdir:
            raise AssertionError(f"open {self}")
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", refuse)
    monkeypatch.setattr(Path, "read_bytes", refuse)
    monkeypatch.setattr(Path, "open", guarded_open)
    assert client.check().token_present is True


def test_cli_output_goes_to_log_not_exception(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error_exit")
    log = tmp_path / "logs" / "kaggle.log"
    with pytest.raises(Fatal) as ei:
        client.status("fakeuser/k1", log_path=log)
    assert "Kaggle command failed: kernels status." == ei.value.user_message
    assert "SECRETLINE" not in ei.value.user_message and "SECRETLINE" not in str(ei.value)
    assert "SECRETLINE" in log.read_text()


def test_session_seconds_is_none(client: KaggleClient) -> None:
    assert client.session_seconds("fakeuser/k1") is None
