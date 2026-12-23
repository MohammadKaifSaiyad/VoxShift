import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import dubber.remote.kaggle as kaggle_mod
import pytest
from dubber.config import Settings
from dubber.errors import Fatal
from dubber.remote.kaggle import (
    KaggleClient,
    KaggleDatasetNotReady,
    KaggleNotFound,
    KaggleNotSetUp,
    KagglePushUnknown,
    KaggleTransient,
    KernelState,
    parse_kernel_state,
)

FAKE = Path(__file__).resolve().parents[1] / "mocks" / "fake_kaggle.py"
SECRET_STDERR = "Connection reset by peer"


@pytest.fixture
def fake_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "fake"
    d.mkdir()
    monkeypatch.setenv("FAKE_KAGGLE_DIR", str(d))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for var in (
        "FAKE_KAGGLE_MODE",
        "FAKE_KAGGLE_RESULT_FACTORY",
        "FAKE_KAGGLE_USER",
        "KAGGLE_API_TOKEN",
        "KAGGLE_CONFIG_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    return d


@pytest.fixture
def client(settings: Settings, fake_dir: Path) -> KaggleClient:
    s = settings.model_copy(update={"kaggle_cli": [sys.executable, str(FAKE)], "kaggle_username": "fakeuser"})
    return KaggleClient(s)


def _calls(fake_dir: Path) -> list[list[str]]:
    p = fake_dir / "calls.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def _kernel_folder(
    tmp_path: Path, *, private: bool | None = True, dataset: str = "fakeuser/dataset-one"
) -> Path:
    f = tmp_path / "kernel"
    f.mkdir(exist_ok=True)
    meta: dict[str, object] = {
        "id": "fakeuser/kernel-one",
        "title": "Kernel One",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "dataset_sources": [dataset],
    }
    if private is not None:
        meta["is_private"] = private
    (f / "kernel-metadata.json").write_text(json.dumps(meta))
    (f / "run.py").write_text("print('hi')\n")
    return f


def _dataset(client: KaggleClient, tmp_path: Path) -> str:
    folder = tmp_path / "ds"
    folder.mkdir(exist_ok=True)
    (folder / "audio.wav").write_bytes(b"RIFF")
    return client.create_dataset(folder, "dataset-one", "Dataset One")


def test_status_maps_states(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_dir: Path
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path), 3600)
    assert ref == "fakeuser/kernel-one"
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
        client.status("fakeuser/kernel-one")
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


def test_missing_cli_is_not_set_up(settings: Settings, fake_dir: Path) -> None:
    c = KaggleClient(settings.model_copy(update={"kaggle_cli": ["/no/such/kaggle-binary"]}))
    with pytest.raises(KaggleNotSetUp):
        c.status("fakeuser/kernel-one")


def test_delete_returns_false_when_unsupported(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "no_delete")
    ds = _dataset(client, tmp_path)
    assert client.delete_dataset(ds) is False
    assert client.delete_kernel("fakeuser/kernel-one") is False


def test_delete_returns_true_when_supported(client: KaggleClient, tmp_path: Path, fake_dir: Path) -> None:
    ds = _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path), 3600)
    assert client.delete_kernel(ref) is True
    assert client.delete_dataset(ds) is True
    deletes = [c for c in _calls(fake_dir) if c[1] == "delete"]
    assert all("-y" in c for c in deletes) and len(deletes) == 2


def test_dataset_metadata_is_private(client: KaggleClient, tmp_path: Path, fake_dir: Path) -> None:
    ref = _dataset(client, tmp_path)
    assert ref == "fakeuser/dataset-one"
    meta = json.loads((tmp_path / "ds" / "dataset-metadata.json").read_text())
    assert meta == {
        "title": "Dataset One",
        "id": "fakeuser/dataset-one",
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
        client.status("fakeuser/kernel-one", log_path=log)
    assert "Kaggle command failed: kernels status." == ei.value.user_message
    assert "SECRETLINE" not in ei.value.user_message and "SECRETLINE" not in str(ei.value)
    assert "SECRETLINE" in log.read_text()


def test_no_session_seconds_stub() -> None:
    """M8: the CLI reports no session duration; GPU time comes from the runner's report (S6), so the
    client has no stub that always answers None."""
    assert not hasattr(KaggleClient, "session_seconds")


# ---- fix round 1 -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "state"),
    [
        ("QUEUED", KernelState.QUEUED),
        ("RUNNING", KernelState.RUNNING),
        ("COMPLETE", KernelState.COMPLETE),
        ("ERROR", KernelState.ERROR),
        ("CANCEL_REQUESTED", KernelState.CANCELLED),
        ("CANCEL_ACKNOWLEDGED", KernelState.CANCELLED),
        ("NEW_SCRIPT", KernelState.QUEUED),
    ],
)
def test_parse_kernel_state_real_names(name: str, state: KernelState) -> None:
    assert parse_kernel_state(f'a/b has status "KernelWorkerStatus.{name}"') is state
    assert parse_kernel_state("garbage") is KernelState.UNKNOWN


def test_usage_error_is_fatal_not_transient(client: KaggleClient) -> None:
    # The push usage line contains "[-t TIMEOUT]"; an argparse exit 2 must not be retried.
    with pytest.raises(Fatal) as ei:
        client._run(["kernels", "push", "-t", "abc"], log_path=None)
    assert not isinstance(ei.value, KaggleTransient | KaggleNotSetUp)


def test_rate_limit_is_transient(client: KaggleClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "rate_limited")
    with pytest.raises(KaggleTransient):
        client.status("fakeuser/kernel-one")


def test_server_error_is_transient(client: KaggleClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "server_error")
    with pytest.raises(KaggleTransient):
        client.status("fakeuser/kernel-one")


def test_hex_slug_does_not_look_like_auth(client: KaggleClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error_exit")
    with pytest.raises(Fatal) as ei:
        client.status("fakeuser/a4013b403c-line-512", log_path=None)
    assert not isinstance(ei.value, KaggleNotSetUp | KaggleTransient)


def test_unauthorized_prints_auth_help_on_stdout(
    client: KaggleClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "unauthorized")
    with pytest.raises(KaggleNotSetUp):
        client.delete_kernel("fakeuser/kernel-one")


def test_fake_rejects_bad_dataset_slug_and_title(client: KaggleClient, tmp_path: Path) -> None:
    folder = tmp_path / "ds"
    folder.mkdir()
    with pytest.raises(Fatal):
        client.create_dataset(folder, "ds1", "Dataset One")
    with pytest.raises(Fatal):
        client.create_dataset(folder, "dataset-one", "T1")


def test_status_of_unknown_kernel_is_fatal_not_found(client: KaggleClient) -> None:
    with pytest.raises(Fatal):
        client.status("fakeuser/never-pushed")


def test_push_not_ready_message_is_fixed(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exc = _push_expecting(client, tmp_path, monkeypatch, "dataset_race", create=True)
    assert exc.user_message == "The Kaggle dataset is not ready yet."  # type: ignore[attr-defined]


def test_push_error_on_stdout_exit_zero_is_fatal(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "push_error")
    ds = _dataset(client, tmp_path)
    with pytest.raises(Fatal) as ei:
        client.push_kernel(_kernel_folder(tmp_path, dataset=ds), 3600)
    assert "bad metadata" not in ei.value.user_message


def test_push_returns_ref_from_url(client: KaggleClient, tmp_path: Path) -> None:
    ds = _dataset(client, tmp_path)
    folder = _kernel_folder(tmp_path, dataset=ds)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    meta["title"] = "Kernel Two"
    meta["id"] = "fakeuser/kernel-two"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta))
    assert client.push_kernel(folder, 3600) == "fakeuser/kernel-two"


def test_wait_dataset_ready_polls_until_ready(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_dir: Path
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_slow")
    ds = _dataset(client, tmp_path)
    client.wait_dataset_ready(ds, timeout_s=30, poll_s=0.01)
    assert sum(1 for c in _calls(fake_dir) if c[:2] == ["datasets", "status"]) == 3


def test_wait_dataset_ready_times_out_as_transient(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_never")
    ds = _dataset(client, tmp_path)
    with pytest.raises(KaggleTransient):
        client.wait_dataset_ready(ds, timeout_s=0.2, poll_s=0.05)


def test_wait_dataset_ready_polls_through_403_while_a_new_dataset_processes(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_dir: Path
) -> None:
    """Real run, 2026-12-22: right after `datasets create` of the 60-minute audio, `datasets status`
    answered 403 Forbidden, and the dataset was ready minutes later. Our own create had just succeeded,
    so this is "not visible yet", like a 404, not rejected credentials."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_forbidden_first")
    ds = _dataset(client, tmp_path)
    client.wait_dataset_ready(ds, timeout_s=30, poll_s=0.01)
    assert sum(1 for c in _calls(fake_dir) if c[:2] == ["datasets", "status"]) == 3


def test_wait_dataset_ready_with_lasting_403_fails_as_not_set_up(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_forbidden")
    ds = _dataset(client, tmp_path)
    started = time.monotonic()
    with pytest.raises(KaggleNotSetUp):
        client.wait_dataset_ready(ds, timeout_s=0.3, poll_s=0.05)
    assert time.monotonic() - started < 15


def test_403_outside_the_readiness_wait_is_still_not_set_up(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_forbidden")
    ds = _dataset(client, tmp_path)
    with pytest.raises(KaggleNotSetUp):
        client.dataset_status(ds)


def test_wait_dataset_ready_fails_at_once_when_credentials_are_rejected(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_dir: Path
) -> None:
    ds = _dataset(client, tmp_path)
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "unauthorized")
    with pytest.raises(KaggleNotSetUp):
        client.wait_dataset_ready(ds, timeout_s=60, poll_s=0.01)
    assert sum(1 for c in _calls(fake_dir) if c[:2] == ["datasets", "status"]) == 1


def test_wait_dataset_ready_fails_at_once_on_a_403_with_an_auth_phrase(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_dir: Path
) -> None:
    """Only a bare 403 is polled through; one that also says authentication is required is a set-up
    failure at once, never "not visible yet"."""
    ds = _dataset(client, tmp_path)
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_forbidden_auth")
    with pytest.raises(KaggleNotSetUp) as ei:
        client.wait_dataset_ready(ds, timeout_s=60, poll_s=0.01)
    assert not isinstance(ei.value, kaggle_mod.KaggleForbidden)
    assert sum(1 for c in _calls(fake_dir) if c[:2] == ["datasets", "status"]) == 1


def test_cli_upgrade_warning_on_stdout_is_ignored(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """kaggle 2.2.5 prints an upgrade warning on stdout before every answer once 2.2.6 exists."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "outdated_warning")
    ds = _dataset(client, tmp_path)
    assert client.dataset_status(ds) == "ready"
    client.wait_dataset_ready(ds, timeout_s=5, poll_s=0.01)
    ref = client.push_kernel(_kernel_folder(tmp_path, dataset=ds), 3600)
    assert ref == "fakeuser/kernel-one"
    assert client.status(ref) != KernelState.UNKNOWN


def test_create_dataset_is_idempotent(client: KaggleClient, tmp_path: Path) -> None:
    first = _dataset(client, tmp_path)
    assert _dataset(client, tmp_path) == first


def test_create_and_push_use_long_timeout(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[float] = []
    real = client._exec

    def spy(args: list[str], *, log_path: Path | None, timeout_s: float, **kw: object):  # type: ignore[no-untyped-def]
        seen.append(timeout_s)
        return real(args, log_path=log_path, timeout_s=timeout_s, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(client, "_exec", spy)
    ds = _dataset(client, tmp_path)
    client.push_kernel(_kernel_folder(tmp_path, dataset=ds), 3600)
    assert seen[-2:] == [1800, 1800]


def test_timeout_kills_process_group_and_is_transient(
    client: KaggleClient, fake_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "hang")
    monkeypatch.setattr(kaggle_mod, "DEFAULT_TIMEOUT_S", 1.0)
    with pytest.raises(KaggleTransient):
        client.status("fakeuser/kernel-one")
    pid = int((fake_dir / "hang.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_push_timeout_is_push_unknown(
    client: KaggleClient, tmp_path: Path, fake_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(client, tmp_path)
    folder = _kernel_folder(tmp_path, dataset=ds)
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "hang")
    monkeypatch.setattr(kaggle_mod, "PUSH_TIMEOUT_S", 1.0)
    with pytest.raises(KagglePushUnknown):
        client.push_kernel(folder, 3600)


def test_push_transient_failure_is_push_unknown(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(client, tmp_path)
    folder = _kernel_folder(tmp_path, dataset=ds)
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "server_error")
    with pytest.raises(KagglePushUnknown):
        client.push_kernel(folder, 3600)


def test_oserror_is_not_set_up_and_check_never_raises(settings: Settings, fake_dir: Path) -> None:
    c = KaggleClient(settings.model_copy(update={"kaggle_cli": ["/etc"], "kaggle_username": None}))
    with pytest.raises(KaggleNotSetUp):
        c.status("a/b")
    res = c.check()
    assert res.cli_ok is False


def test_permission_denied_maps_to_access_message(
    client: KaggleClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "denied")
    with pytest.raises(Fatal) as ei:
        client.status("fakeuser/kernel-one")
    assert not isinstance(ei.value, KaggleNotSetUp)
    assert "denied access" in ei.value.user_message


def test_delete_not_found_is_true(client: KaggleClient) -> None:
    assert client.delete_kernel("fakeuser/never-pushed") is True


def test_check_honours_config_dir_and_credentials_json(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(cfg))
    assert not client.check().token_present
    (cfg / "credentials.json").write_text("x")
    assert client.check().token_present


def test_stdout_error_heuristic_scoped_to_create_and_push(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "status_noise")
    ds = _dataset(client, tmp_path)
    ref = client.push_kernel(_kernel_folder(tmp_path, dataset=ds), 3600)
    # Words like "push error" in status output must not be treated as a failure.
    assert client.status(ref) is KernelState.COMPLETE


# ---- fix round 2 -----------------------------------------------------------------------------


def test_error_exit_echoes_ref_so_word_boundaries_matter(
    client: KaggleClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error_exit")
    log = tmp_path / "k.log"
    with pytest.raises(Fatal) as ei:
        client.status("fakeuser/a4013b403c-line-512", log_path=log)
    assert not isinstance(ei.value, KaggleNotSetUp | KaggleTransient)
    assert "a4013b403c-line-512" in log.read_text()  # the ref really was echoed by the fake


def _push_expecting(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, create: bool
) -> BaseException:
    folder_ds = tmp_path / "ds"
    folder_ds.mkdir(exist_ok=True)
    (folder_ds / "a.wav").write_bytes(b"RIFF")
    ref = "fakeuser/dataset-one"
    if create:
        ref = client.create_dataset(folder_ds, "dataset-one", "Dataset One")
    monkeypatch.setenv("FAKE_KAGGLE_MODE", mode)
    with pytest.raises(BaseException) as ei:
        client.push_kernel(_kernel_folder(tmp_path, dataset=ref), 3600)
    return ei.value


def test_invalid_source_but_dataset_ready_is_not_ready(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exc = _push_expecting(client, tmp_path, monkeypatch, "dataset_race", create=True)
    assert isinstance(exc, KaggleDatasetNotReady)


def test_invalid_source_while_processing_is_not_ready(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exc = _push_expecting(client, tmp_path, monkeypatch, "dataset_never", create=True)
    assert isinstance(exc, KaggleDatasetNotReady)


@pytest.mark.parametrize(("mode", "create"), [("ok", False), ("dataset_failed", True)])
def test_invalid_source_missing_or_failed_is_fatal(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, create: bool
) -> None:
    exc = _push_expecting(client, tmp_path, monkeypatch, mode, create=create)
    assert isinstance(exc, Fatal) and not isinstance(exc, KaggleNotSetUp)
    assert exc.user_message == "The Kaggle dataset for this run is missing or failed."


def test_wait_dataset_ready_keeps_polling_on_404_only(client: KaggleClient) -> None:
    t0 = time.monotonic()
    with pytest.raises(KaggleTransient):
        client.wait_dataset_ready("fakeuser/not-created-yet", timeout_s=0.3, poll_s=0.05)
    assert time.monotonic() - t0 >= 0.25


def test_wait_dataset_ready_propagates_usage_error_at_once(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(client, tmp_path)
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "usage_error")
    t0 = time.monotonic()
    with pytest.raises(Fatal) as ei:
        client.wait_dataset_ready(ds, timeout_s=30, poll_s=5)
    assert not isinstance(ei.value, KaggleNotFound | KaggleTransient)
    assert time.monotonic() - t0 < 4


def test_create_dataset_title_conflict_is_fatal(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "title_conflict")
    folder = tmp_path / "ds"
    folder.mkdir()
    with pytest.raises(Fatal) as ei:
        client.create_dataset(folder, "dataset-one", "Dataset One")
    assert "already exists" in ei.value.user_message


def test_create_dataset_slug_in_use_but_missing_is_fatal(
    client: KaggleClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "slug_phantom")
    folder = tmp_path / "ds"
    folder.mkdir()
    with pytest.raises(Fatal):
        client.create_dataset(folder, "dataset-one", "Dataset One")


class _StuckProc:
    pid = 2**22 + 12345
    timeouts: list[float | None]

    def __init__(self) -> None:
        self.timeouts = []

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        self.timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd="x", timeout=timeout or 0)


def test_kill_group_wait_after_sigkill_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "killpg", lambda *a: None)
    proc = _StuckProc()
    assert kaggle_mod._kill_group(proc) == ("", "")  # type: ignore[arg-type]
    assert proc.timeouts == [kaggle_mod.KILL_GRACE_S, 10.0]


def test_keyboard_interrupt_kills_the_group(
    client: KaggleClient, fake_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "hang")
    real = subprocess.Popen.communicate
    state = {"first": True}

    def interrupting(self: "subprocess.Popen[str]", *a: object, **k: object):  # type: ignore[no-untyped-def]
        if state["first"]:
            state["first"] = False
            time.sleep(0.5)  # let the fake write its pid
            raise KeyboardInterrupt
        return real(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupting)
    with pytest.raises(KeyboardInterrupt):
        client.status("fakeuser/kernel-one")
    pid = int((fake_dir / "hang.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
