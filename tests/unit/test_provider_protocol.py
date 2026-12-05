import os
import sys
from pathlib import Path

import pytest
from dubber.errors import Fatal, LicenseBlockedError, NeedsSmallerConfig, Retryable
from dubber.providers.gate import check_licence
from dubber.providers.protocol import ProviderRequest, read_events, run_provider

MOCK = Path(__file__).resolve().parent.parent / "mocks" / "mock_provider.py"
CMD = [sys.executable, str(MOCK)]


def _req(**config: object) -> ProviderRequest:
    return ProviderRequest(stage="TEST", inputs={}, config=config, model_lock_ids=[], device="cpu")


def test_ok_result_and_events_are_read(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    result = run_provider(CMD, run_dir, _req(mode="ok"), timeout_s=30)
    assert result.status == "ok"
    assert result.outputs == {"out": "out.txt"}
    assert (run_dir / "request.json").exists()
    kinds = [e["kind"] for e in read_events(run_dir)]
    assert kinds == ["start", "env", "done"]


def test_read_events_ignores_truncated_last_line(tmp_path: Path) -> None:
    (tmp_path / "events.ndjson").write_bytes(b'{"kind": "a"}\n{"kind": "b"')
    assert read_events(tmp_path) == [{"kind": "a"}]
    assert read_events(tmp_path / "missing") == []


@pytest.mark.parametrize(
    ("name", "exc"),
    [
        ("Retryable", Retryable),
        ("NeedsSmallerConfig", NeedsSmallerConfig),
        ("Fatal", Fatal),
        ("LicenseBlockedError", LicenseBlockedError),
    ],
)
def test_error_types_map_to_exceptions(tmp_path: Path, name: str, exc: type) -> None:
    with pytest.raises(exc) as info:
        run_provider(CMD, tmp_path, _req(mode="error", error_type=name), timeout_s=30)
    assert type(info.value) is exc
    assert info.value.user_message == "mock failure"


def test_sigkill_maps_to_needs_smaller_config(tmp_path: Path) -> None:
    with pytest.raises(NeedsSmallerConfig):
        run_provider(CMD, tmp_path, _req(mode="sigkill"), timeout_s=30)


def test_missing_result_is_fatal(tmp_path: Path) -> None:
    with pytest.raises(Fatal) as info:
        run_provider([sys.executable, "-c", "pass"], tmp_path, _req(), timeout_s=30)
    assert "stderr" not in info.value.user_message.lower()


def test_timeout_kills_group_and_is_retryable(tmp_path: Path) -> None:
    with pytest.raises(Retryable):
        run_provider(CMD, tmp_path, _req(mode="sleep", sleep_s=60), timeout_s=0.5, kill_grace_s=2.0)
    pgid = int(next(e["pgid"] for e in read_events(tmp_path) if e["kind"] == "start"))  # type: ignore[call-overload]
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)


def test_offline_env_drops_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "secret")
    run_provider(CMD, tmp_path, _req(mode="ok"), timeout_s=30)
    env = next(e for e in read_events(tmp_path) if e["kind"] == "env")
    assert env["hf_token_present"] is False
    assert env["hf_hub_offline"] == "1"


def test_licence_seam_allows_and_warns_once() -> None:
    warnings: list[str] = []
    check_licence(["a", "b"], warnings)
    check_licence(["a"], warnings)
    assert warnings == ["licence_gate_deferred_D-104"]
