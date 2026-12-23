"""Remote runner (run.py, step scripts) and kernel packager (package.py), without ML.

Fake `Models` cover the pipeline logic; fake step scripts run with `sys.executable` cover the
step-subprocess protocol (S12/S13); tmp dirs stand in for /kaggle/input and /kaggle/working.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mt_step
import package
import pytest
import run as runner
import step_common
import tts_step
from dubber.batch import validate_and_stage
from dubber.config import Settings
from dubber.hashing import code_identity_of
from slice_core import Seg
from slice_fixtures import SECRET_SENTENCES, make_batch
from sqlalchemy.orm import Session, sessionmaker

PROVIDER = Path(runner.__file__).resolve().parent
PINS: dict[str, Any] = json.loads((PROVIDER / "pins.json").read_text(encoding="utf-8"))
CONFIG: dict[str, Any] = {  # what the Mac sends: RemoteTtsStage.config_keys; models come from pins.json
    "slice_asr_beam_size": 5,
    "slice_tts_cfg": 0.5,
    "slice_tts_exaggeration": 0.5,
    "slice_tts_seed": 1234,
}
ASR = [
    (0.0, 2.0, "Merhaba arkadaşlar, hoş geldiniz."),
    (2.5, 5.0, "Bugün size güzel bir hikaye anlatacağım."),
    (5.5, 8.0, "Hadi hep birlikte başlayalım."),
]


def _wav(path: Path, seconds: float, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(seconds * sr))


def fake_models(
    asr: list[tuple[float, float, str]] = ASR,
    *,
    mt: Callable[[str], str] | None = None,
    tts_fail: frozenset[int] = frozenset(),
    ratio: float = 1.1,
    calls: list[str] | None = None,
) -> runner.Models:
    seen = calls if calls is not None else []

    def transcribe(wav: Path, cfg: dict[str, Any]) -> list[Seg]:
        seen.append("asr")
        assert wav.is_file()
        return [
            Seg(idx=i, start=s, end=e, text=t, no_speech_prob=0.01, avg_logprob=-0.2, compression_ratio=ratio)
            for i, (s, e, t) in enumerate(asr)
        ]

    def translate(texts: list[str], cfg: dict[str, Any]) -> list[str]:
        seen.append("mt")
        return [mt(t) if mt else "Hello there, my friend." for t in texts]

    def synthesize(items: list[runner.TtsItem], cfg: dict[str, Any]) -> dict[int, float]:
        seen.append("tts")
        out: dict[int, float] = {}
        for it in items:
            if it.idx not in tts_fail:
                _wav(it.out, 0.5)
                out[it.idx] = 0.5
        return out

    return runner.Models(transcribe=transcribe, translate=translate, synthesize=synthesize)


def _segments(zpath: Path, name: str) -> list[dict[str, Any]]:
    with zipfile.ZipFile(zpath) as zf:
        segs: list[dict[str, Any]] = json.loads(zf.read(f"outputs/{name}.json"))["segments"]
        return segs


# --- run() with fake models (brief) ----------------------------------------------------------------


def test_run_with_fake_models_produces_valid_result(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    lines: list[str] = []
    out = tmp_path / "result.zip"
    report = runner.run(bdir, tmp_path / "work", out, fake_models(), lines.append, config=CONFIG)
    staged = validate_and_stage(settings, bdir, out, tmp_path / "stage")
    assert (
        sorted(o.kind for o in staged.outputs)
        == ["report", "transcript", "translations"] + ["tts_segment"] * 3
    )
    assert report["dubbed"] == 3
    assert report["counts"]["tts"] == 3
    assert report["runner_elapsed_s"] >= 0
    assert {"asr_s", "mt_s", "tts_s"} <= set(report)
    assert [s["skip_reason"] for s in _segments(out, "translations")] == [None, None, None]


def test_translation_failure_and_tts_failure_are_kept_original(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    out = tmp_path / "result.zip"

    def mt(text: str) -> str:
        return "Güzel bir gün" if "hikaye" in text else "Hello there, my friend."  # Turkish letters: invalid

    report = runner.run(
        bdir, tmp_path / "work", out, fake_models(mt=mt, tts_fail=frozenset({2})), lambda _m: None
    )
    tl = _segments(out, "translations")
    assert [s["skip_reason"] for s in tl] == [None, "translation_failed", "tts_failed"]
    assert tl[1]["text"] is None
    assert tl[2]["text"] == "Hello there, my friend."
    assert report["dubbed"] == 1
    staged = validate_and_stage(settings, bdir, out, tmp_path / "stage")
    assert sum(o.kind == "tts_segment" for o in staged.outputs) == 1


def test_no_text_in_log(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    lines: list[str] = []
    asr = [(0.0, 2.0, SECRET_SENTENCES[0]), (2.5, 4.5, SECRET_SENTENCES[0])]
    runner.run(
        bdir,
        tmp_path / "work",
        tmp_path / "result.zip",
        fake_models(asr, mt=lambda _t: SECRET_SENTENCES[1]),
        lines.append,
    )
    captured = capfd.readouterr()
    assert lines
    for sentence in SECRET_SENTENCES:
        assert sentence not in "\n".join(lines)
        assert sentence not in captured.out + captured.err
    assert _segments(tmp_path / "result.zip", "transcription")[0]["text"] == SECRET_SENTENCES[0]


def test_all_filtered_yields_empty_dub(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    out = tmp_path / "result.zip"
    calls: list[str] = []
    report = runner.run(bdir, tmp_path / "work", out, fake_models(ratio=3.0, calls=calls), lambda _m: None)
    assert report["dubbed"] == 0
    assert report["counts"]["tts"] == 0
    assert calls == ["asr"]  # nothing to translate or synthesize
    assert {s["skip_reason"] for s in _segments(out, "translations")} == {"hallucination"}
    staged = validate_and_stage(settings, bdir, out, tmp_path / "stage")
    assert not [o for o in staged.outputs if o.kind == "tts_segment"]


def test_runner_elapsed_s_counts_from_t0(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    report = runner.run(
        bdir,
        tmp_path / "work",
        tmp_path / "result.zip",
        fake_models(),
        lambda _m: None,
        t0=time.time() - 100.0,
        extra={"install_s": 12.5},
    )
    assert report["runner_elapsed_s"] >= 100.0
    assert report["install_s"] == 12.5


# --- step-subprocess protocol (S12/S13), fake steps on sys.executable ------------------------------

_FAKE_HEAD = """import sys, wave
from pathlib import Path
from step_common import error_fields, read_json, step_main, write_json
"""

FAKE_STEPS = {
    "asr_step.py": _FAKE_HEAD
    + """
def main(work):
    cfg = read_json(work / "asr_in.json")
    plan = read_json(work / "fake_plan.json")
    print("chatty library line:", plan["leak"])
    print("chatty stderr line:", plan["leak"], file=sys.stderr)
    if plan.get("asr_raise"):
        raise ValueError(plan["leak"])
    if plan.get("asr_exit"):
        import os
        os._exit(plan["asr_exit"])
    if plan.get("asr_sleep"):
        import os, subprocess, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        (work / "asr.pids").write_text(f"{os.getpid()} {child.pid}")
        time.sleep(plan["asr_sleep"])
    assert Path(cfg["wav"]).is_file() and len(cfg["revision"]) == 40 and cfg["beam_size"] == 5
    write_json(work / "asr_segments.json", {"segments": plan["asr"]})

if __name__ == "__main__":
    step_main("asr", main)
""",
    "mt_step.py": _FAKE_HEAD
    + """
def main(work):
    cfg = read_json(work / "mt_in.json")
    plan = read_json(work / "fake_plan.json")
    print("chatty library line:", plan["leak"])
    assert cfg["batch_size"] == 16 and cfg["max_length"] == 512 and len(cfg["revision"]) == 40
    if plan.get("mt_raise"):
        raise RuntimeError(plan["leak"])
    fail = set(plan.get("mt_fail", []))
    texts = ["" if i in fail else plan["mt"] for i in range(len(cfg["texts"]))]
    errors = [
        {"first": i, "count": 1, "error_type": "RuntimeError", "frames": ["mt_step.py:7:main"]}
        for i in sorted(fail)
    ]
    write_json(work / "mt_out.json", {"texts": texts, "errors": errors})

if __name__ == "__main__":
    step_main("mt", main)
""",
    "tts_step.py": _FAKE_HEAD
    + """
def main(work):
    cfg = read_json(work / "tts_in.json")
    plan = read_json(work / "fake_plan.json")
    assert cfg["seed"] == 1234 and cfg["cfg_weight"] == 0.5 and cfg["exaggeration"] == 0.5
    items = []
    for n, it in enumerate(cfg["items"]):
        print("chatty library line:", it["text"])
        if n == plan.get("tts_raise_after"):
            raise RuntimeError(it["text"])
        if it["idx"] in plan.get("tts_fail", []):
            try:
                raise RuntimeError(it["text"])
            except RuntimeError as exc:
                items.append({"idx": it["idx"], **error_fields(exc)})
            continue
        with wave.open(it["out"], "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\\x00\\x00" * 12000)
        items.append({"idx": it["idx"], "gen_dur": 0.5})
    write_json(work / "tts_out.json", {"items": items})

if __name__ == "__main__":
    step_main("tts", main)
""",
}


def _fake_step_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PROVIDER / "step_common.py", root / "step_common.py")
    for name, src in FAKE_STEPS.items():
        (root / name).write_text(src, encoding="utf-8")
    return root


def _plan(work: Path, **kw: Any) -> None:
    plan: dict[str, Any] = {
        "leak": SECRET_SENTENCES[0],
        "asr": [
            {
                "start": s,
                "end": e,
                "text": SECRET_SENTENCES[0],
                "no_speech_prob": 0.01,
                "avg_logprob": -0.2,
                "compression_ratio": 1.1,
            }
            for s, e, _t in ASR
        ],
        "mt": SECRET_SENTENCES[1],
    }
    plan.update(kw)
    work.mkdir(parents=True, exist_ok=True)
    (work / "fake_plan.json").write_text(json.dumps(plan), encoding="utf-8")


def _envs() -> dict[str, runner.Env]:
    return {"asr": runner.Env(python=sys.executable), "tts": runner.Env(python=sys.executable)}


def _real_models(tmp_path: Path, work: Path, lines: list[str]) -> runner.Models:
    return runner.real_models(
        PINS, CONFIG, envs=_envs(), step_dir=_fake_step_dir(tmp_path / "steps"), work=work, log=lines.append
    )


def _assert_no_text(lines: list[str], capfd: pytest.CaptureFixture[str]) -> None:
    captured = capfd.readouterr()
    for sentence in SECRET_SENTENCES:
        assert sentence not in "\n".join(lines)
        assert sentence not in captured.out + captured.err


def test_step_protocol_round_trip_keeps_step_output_in_log_files(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    work = tmp_path / "work"
    _plan(work)
    lines: list[str] = []
    out = tmp_path / "result.zip"
    report = runner.run(bdir, work, out, _real_models(tmp_path, work, lines), lines.append, config=CONFIG)
    assert report["dubbed"] == 3
    staged = validate_and_stage(settings, bdir, out, tmp_path / "stage")
    assert sum(o.kind == "tts_segment" for o in staged.outputs) == 3
    assert _segments(out, "translations")[0]["text"] == SECRET_SENTENCES[1]
    _assert_no_text(lines, capfd)
    # the steps' own chatter went to the step logs under work/logs, not to the kernel stdout
    assert SECRET_SENTENCES[0] in (work / "logs" / "asr.log").read_text(encoding="utf-8")
    assert SECRET_SENTENCES[1] in (work / "logs" / "tts.log").read_text(encoding="utf-8")


def test_step_item_error_maps_to_tts_failed(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    work = tmp_path / "work"
    _plan(work, tts_fail=[1])
    lines: list[str] = []
    out = tmp_path / "result.zip"
    report = runner.run(bdir, work, out, _real_models(tmp_path, work, lines), lines.append, config=CONFIG)
    assert [s["skip_reason"] for s in _segments(out, "translations")] == [None, "tts_failed", None]
    assert report["dubbed"] == 2
    failed = [line for line in lines if "RuntimeError" in line]
    assert failed and "tts_step.py:" in failed[0] and ":main" in failed[0]
    _assert_no_text(lines, capfd)


def test_step_error_writes_error_json_and_fails_run(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    work = tmp_path / "work"
    _plan(work, mt_raise=True)
    lines: list[str] = []
    with pytest.raises(runner.StepFailed) as info:
        runner.run(
            bdir,
            work,
            tmp_path / "result.zip",
            _real_models(tmp_path, work, lines),
            lines.append,
            config=CONFIG,
        )
    assert info.value.step == "mt"
    assert info.value.exc_type == "RuntimeError"
    raw = (work / "error.json").read_text(encoding="utf-8")
    err = json.loads(raw)
    assert set(err) == {"step", "exc_type", "frames"}
    assert err["step"] == "mt" and err["exc_type"] == "RuntimeError"
    assert any(re.fullmatch(r"mt_step\.py:\d+:main", f) for f in err["frames"])
    for sentence in SECRET_SENTENCES:
        assert sentence not in raw
    assert any("mt" in line and "RuntimeError" in line for line in lines)
    assert not (tmp_path / "result.zip").exists()
    _assert_no_text(lines, capfd)


@pytest.mark.parametrize("step", ["asr_step.py", "mt_step.py", "tts_step.py"])
def test_real_step_scripts_import_no_ml_at_module_level(tmp_path: Path, step: str) -> None:
    """The real steps load ML only inside main(): on the Mac (no ML, D-90) they fail with a clean record."""
    lines: list[str] = []
    with pytest.raises(runner.StepFailed) as info:
        runner.run_step(PROVIDER / step, sys.executable, tmp_path, env=None, timeout_s=120, log=lines.append)
    err = json.loads((tmp_path / "error.json").read_text(encoding="utf-8"))
    assert err["exc_type"] == info.value.exc_type == "ModuleNotFoundError"
    assert any(f.startswith(f"{step}:") for f in err["frames"])


def test_asr_step_gets_the_venv_cuda_libraries(tmp_path: Path) -> None:
    site = tmp_path / "vs_venv_asr" / "lib" / "python3.11" / "site-packages" / "nvidia"
    for pkg in ("cublas", "cudnn"):
        (site / pkg / "lib").mkdir(parents=True)
    (site / "README").mkdir()
    assert runner._nvidia_lib_dirs(str(tmp_path / "vs_venv_asr" / "bin" / "python")) == [
        str(site / "cublas" / "lib"),
        str(site / "cudnn" / "lib"),
    ]


def test_trim_bounds_pads_and_clips() -> None:
    # 10 frames of 100 samples: speech in frames 3..5, pad 50 samples
    peaks = [0.0, 0.001, 0.0, 0.5, 0.9, 0.4, 0.0, 0.0, 0.002, 0.0]
    assert tts_step.trim_bounds(peaks, frame=100, n_samples=1000, pad=50) == (250, 650)
    assert tts_step.trim_bounds([0.9, 0.0], frame=100, n_samples=230, pad=500) == (0, 230)
    assert tts_step.trim_bounds([0.0, 0.0], frame=100, n_samples=200, pad=10) == (0, 0)


# --- main(): /kaggle/input and /kaggle/working simulated with tmp dirs ------------------------------


def _paths(tmp_path: Path) -> runner.Paths:
    return runner.Paths(
        input_root=tmp_path / "kaggle" / "input",
        working=tmp_path / "kaggle" / "working",
        work=tmp_path / "vs_work",
        venvs=tmp_path / "venvs",
        cache=tmp_path / "cache",
        src=tmp_path / "vs_src",
    )


def _attach(bdir: Path, paths: runner.Paths, slug: str = "voxshift-abcdef123456") -> Path:
    ds = paths.input_root / slug
    ds.mkdir(parents=True)
    for name in ("request.json", "input-manifest.json", "input.zip"):
        shutil.copyfile(bdir / name, ds / name)
    return ds


def _src(paths: runner.Paths, config: dict[str, Any] | None = None) -> None:
    _fake_step_dir(paths.src)
    shutil.copyfile(PROVIDER / "pins.json", paths.src / "pins.json")
    shutil.copyfile(package.BLACKLIST_PATH, paths.src / runner.BLACKLIST_NAME)
    (paths.src / runner.CONFIG_NAME).write_text(json.dumps(config or CONFIG), encoding="utf-8")


def test_broken_input_fails_before_any_install(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    paths = _paths(tmp_path)
    _src(paths)
    ds = _attach(bdir, paths)
    raw = (ds / "input.zip").read_bytes()
    (ds / "input.zip").write_bytes(raw[:-40] + bytes(40))  # damaged
    installs: list[Any] = []
    lines: list[str] = []
    code = runner.main(paths=paths, install=lambda *a, **k: installs.append(a), log=lines.append)
    assert code == 1
    assert installs == []
    assert any(line.startswith("Input verification failed") for line in lines)
    assert not paths.working.exists() or not any(paths.working.iterdir())


def _attach_as_kaggle_does(bdir: Path, paths: runner.Paths) -> Path:
    """Kaggle's real mount (first real run, 2026-12-22): input.zip unpacked into input/, no zip kept."""
    ds = _attach(bdir, paths)
    with zipfile.ZipFile(ds / "input.zip") as z:
        z.extractall(ds / "input")
    (ds / "input.zip").unlink()
    return ds


def test_main_runs_on_kaggles_unpacked_dataset_layout(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    paths = _paths(tmp_path)
    _src(paths)
    _attach_as_kaggle_does(bdir, paths)
    _plan(paths.work)
    lines: list[str] = []
    code = runner.main(
        paths=paths, install=lambda *a, **k: _envs(), log=lines.append, runner_identity="f" * 64
    )
    assert code == 0, lines
    assert sorted(p.name for p in paths.working.iterdir()) == ["result.zip"]
    validate_and_stage(settings, bdir, paths.working / "result.zip", tmp_path / "stage")
    _assert_no_text(lines, capfd)


def test_failed_input_verification_logs_the_dataset_layout(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    paths = _paths(tmp_path)
    _src(paths)
    ds = _attach_as_kaggle_does(bdir, paths)
    (ds / "input" / "inputs" / "source_16k_mono").rename(ds / "input" / "inputs" / "moved")
    installs: list[Any] = []
    lines: list[str] = []
    assert runner.main(paths=paths, install=lambda *a, **k: installs.append(a), log=lines.append) == 1
    assert installs == []
    assert any(line.startswith("Input verification failed") for line in lines)
    layout = [line for line in lines if line.startswith("dataset layout:")]
    assert len(layout) == 1
    assert "input/inputs/moved (" in layout[0] and "request.json (" in layout[0]


def test_missing_dataset_fails_before_any_install(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    _src(paths)
    paths.input_root.mkdir(parents=True)
    installs: list[Any] = []
    lines: list[str] = []
    assert runner.main(paths=paths, install=lambda *a, **k: installs.append(a), log=lines.append) == 1
    assert installs == []
    assert lines and "dataset" in lines[-1]


def test_find_dataset_accepts_nested_mount_and_rejects_two(tmp_path: Path) -> None:
    root = tmp_path / "input"
    nested = root / "datasets" / "someone" / "voxshift-abcdef123456"
    nested.mkdir(parents=True)
    (nested / "request.json").write_text("{}")
    assert runner.find_dataset(root) == nested
    other = root / "voxshift-other-dataset"
    other.mkdir()
    (other / "request.json").write_text("{}")
    assert runner.find_dataset(root) == other  # the shallowest level wins
    second = root / "voxshift-second-dataset"
    second.mkdir()
    (second / "request.json").write_text("{}")
    with pytest.raises(ValueError, match="dataset"):
        runner.find_dataset(root)


def test_main_leaves_only_result_zip_in_working(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    paths = _paths(tmp_path)
    _src(paths)
    _attach(bdir, paths)
    paths.working.mkdir(parents=True)
    _plan(paths.work)
    calls: list[str] = []

    def install(
        pins: dict[str, Any], p: runner.Paths, log: Callable[[str], None], **_kw: Any
    ) -> dict[str, runner.Env]:
        assert pins == PINS and p == paths
        assert (paths.work / "in" / "source_16k_mono.wav").is_file()  # verified before install (S8)
        calls.append("install")
        return _envs()

    lines: list[str] = []
    t0 = time.time() - 50.0
    assert runner.main(t0, paths=paths, install=install, log=lines.append, runner_identity="f" * 64) == 0
    assert calls == ["install"]
    assert sorted(p.name for p in paths.working.iterdir()) == ["result.zip"]
    staged = validate_and_stage(settings, bdir, paths.working / "result.zip", tmp_path / "stage")
    report_path = next(o.path for o in staged.outputs if o.kind == "report")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["runner_elapsed_s"] >= 50.0
    assert {"install_s", "asr_s", "mt_s", "tts_s"} <= set(report)
    assert report["models"] == PINS["models"]
    assert report["packages"] == PINS["packages"]
    assert report["runner_code_identity"] == "f" * 64
    assert report["dubbed"] == 3
    _assert_no_text(lines, capfd)


def test_install_envs_uses_pins_and_stays_out_of_working(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    seen: list[tuple[list[str], dict[str, str]]] = []
    requirements: list[str] = []
    timeouts: list[float] = []

    def execute(
        argv: list[str], *, env: dict[str, str], log_file: Path, timeout_s: float, capture: bool = False
    ) -> str:
        seen.append((argv, env))
        timeouts.append(timeout_s)
        assert paths.working not in log_file.parents
        if "--target" in argv:  # the pinned uv wheel lands its binary in <target>/bin
            req = Path(argv[argv.index("-r") + 1])
            assert paths.working not in req.parents
            requirements.append(req.read_text(encoding="utf-8"))
            uv = Path(argv[argv.index("--target") + 1]) / "bin" / "uv"
            uv.parent.mkdir(parents=True, exist_ok=True)
            uv.write_text("")
        return "faster-whisper==1.2.1\nctranslate2==4.9.1\n" if capture else ""

    deadline = time.time() + 600.0
    envs = runner.install_envs(PINS, paths, lambda _m: None, execute=execute, deadline=deadline)
    assert set(envs) == {"asr", "tts"}
    assert envs["asr"].python == str(paths.venvs / "vs_venv_asr" / "bin" / "python")
    assert envs["asr"].packages == {"faster-whisper": "1.2.1", "ctranslate2": "4.9.1"}
    argvs = [a for a, _e in seen]
    bootstrap = argvs[0]
    assert bootstrap[:4] == [sys.executable, "-m", "pip", "install"]
    assert {"--require-hashes", "--no-deps"} <= set(bootstrap)
    assert bootstrap[bootstrap.index("--only-binary") + 1] == ":all:"
    assert requirements == [f"uv=={PINS['uv']} --hash=sha256:{PINS['uv_wheel']['sha256']}\n"]
    installs = [a for a in argvs if a[1:3] == ["pip", "install"]]
    assert len(installs) == 2
    for argv in installs:
        assert argv[argv.index("--exclude-newer") + 1] == PINS["exclude_newer"]
        assert "setuptools<81" in argv
    assert "faster-whisper==1.2.1" in installs[0] and "chatterbox-tts==0.1.7" in installs[1]
    assert "sacremoses==0.2.0" in installs[1]
    assert [a[1] for a in argvs].count("venv") == 2
    for argv, env in seen:
        for value in [*argv, env.get("UV_CACHE_DIR", ""), env.get("UV_PYTHON_INSTALL_DIR", "")]:
            assert str(paths.working) not in value
    assert timeouts and all(0 < t <= 600.0 for t in timeouts)  # bounded by the run deadline


def test_install_envs_stops_at_the_deadline(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def execute(argv: list[str], **_kw: Any) -> str:
        calls.append(argv)
        return ""

    with pytest.raises(runner.DeadlineReached, match="Run deadline reached"):
        runner.install_envs(
            PINS, _paths(tmp_path), lambda _m: None, execute=execute, deadline=time.time() - 1
        )
    assert calls == []


@pytest.mark.parametrize("timed_out", [True, False])
def test_install_failure_or_timeout_logs_the_install_logs_tail(tmp_path: Path, timed_out: bool) -> None:
    """M7: an install command that times out leaves a diagnosis in the runner log like a failed one does:
    the tail of its install log (package names and versions only: no transcript exists yet), the last 20
    lines on a timeout. The per-command limit itself is unchanged (the owner's call, S33)."""
    assert runner.INSTALL_TIMEOUT_S == 1800.0
    log_file = tmp_path / "logs" / "install_tts.log"
    end = "time.sleep(30)" if timed_out else "sys.exit(3)"
    lines_out = "for i in range(50): print(f'pkg-{i}==1.0', file=sys.stderr, flush=True)"
    script = f"import sys, time\n{lines_out}\n{end}"
    lines: list[str] = []
    with pytest.raises(runner.RunnerError, match="timed out" if timed_out else "exit code 3"):
        runner._execute(
            [sys.executable, "-c", script],
            env=dict(os.environ),
            log_file=log_file,
            timeout_s=2.0 if timed_out else 30.0,
            log=lines.append,
        )
    shown = 20 if timed_out else 40
    assert lines == [f"  | pkg-{i}==1.0" for i in range(50 - shown, 50)]


def test_pins_are_pinned_and_old_enough() -> None:
    cutoff = time.strptime(PINS["exclude_newer"], "%Y-%m-%d")
    assert time.mktime(cutoff) <= time.time() - 14 * 86400
    assert PINS["packages"]["chatterbox-tts"] == "0.1.7"
    assert PINS["packages"]["setuptools"] == "<81"
    assert PINS["packages"]["sacremoses"] == "0.2.0" and "sacremoses" in PINS["families"]["tts"]
    assert re.fullmatch(r"[0-9a-f]{64}", PINS["uv_wheel"]["sha256"])
    wheel = f"uv-{PINS['uv']}-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    assert PINS["uv_wheel"]["filename"] == wheel
    for family, names in PINS["families"].items():
        assert family in ("asr", "tts")
        assert "setuptools" in names
        assert all(name in PINS["packages"] for name in names)
    assert {k: v["repo"] for k, v in PINS["models"].items()} == {
        "asr": "Systran/faster-whisper-large-v3",
        "mt": "Helsinki-NLP/opus-mt-tr-en",
        "tts": "ResembleAI/chatterbox",
    }
    for model in PINS["models"].values():
        assert re.fullmatch(r"[0-9a-f]{40}", model["revision"])


# --- package.py -----------------------------------------------------------------------------------


def _build(tmp_path: Path, **kw: Any) -> Path:
    args: dict[str, Any] = {
        "dataset_ref": "someone/voxshift-abcdef123456",
        "kernel_slug": "voxshift-run-abcdef123456",
        "username": "someone",
        "config": CONFIG,
    }
    args.update(kw)
    return package.build_kernel(tmp_path / "kernel", **args)


def test_kernel_bundle_is_private_and_self_contained(tmp_path: Path) -> None:
    folder = _build(tmp_path)
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/voxshift-run-abcdef123456"
    assert re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-") == "voxshift-run-abcdef123456"
    assert len(meta["title"]) >= 5
    assert meta["code_file"] == "run_slice.py"
    assert meta["language"] == "python" and meta["kernel_type"] == "script"
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["dataset_sources"] == ["someone/voxshift-abcdef123456"]
    assert sorted(p.name for p in folder.iterdir()) == ["kernel-metadata.json", "run_slice.py"]
    raw = (folder / "run_slice.py").read_bytes()
    assert len(raw) < 1_000_000
    code = raw.decode("utf-8")
    compile(code, "run_slice.py", "exec")
    assert not re.search(r"^\s*(import|from)\s+dubber\b", code, re.MULTILINE)
    assert "T0 = time.time()" in code.splitlines()[0]  # runner_elapsed_s counts from the first line (S6)
    ns: dict[str, Any] = {"__name__": "vs_bundle_test"}
    exec(compile(code, "run_slice.py", "exec"), ns)
    src = ns["materialize"](tmp_path / "src")
    for name in package.BUNDLED:
        assert (src / name).read_bytes() == (PROVIDER / name).read_bytes(), name
    assert (src / runner.BLACKLIST_NAME).read_bytes() == package.BLACKLIST_PATH.read_bytes()
    assert json.loads((src / runner.CONFIG_NAME).read_text(encoding="utf-8")) == CONFIG
    assert ns["RUNNER_CODE_IDENTITY"] == package.runner_code_identity()


def test_bundle_entry_fails_fast_without_dataset(tmp_path: Path) -> None:
    """The generated entry code itself: materialize, import run, verify inputs before any install (S8)."""
    folder = _build(tmp_path)
    env = {
        "PATH": "/usr/bin:/bin",
        "VS_SRC_DIR": str(tmp_path / "vs_src"),
        "VS_INPUT_ROOT": str(tmp_path / "input"),
        "VS_WORKING": str(tmp_path / "working"),
        "VS_WORK_DIR": str(tmp_path / "vs_work"),
        "VS_CACHE_DIR": str(tmp_path / "cache"),
        "VS_VENV_DIR": str(tmp_path / "venvs"),
    }
    (tmp_path / "input").mkdir()
    proc = subprocess.run(
        [sys.executable, str(folder / "run_slice.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode != 0
    assert proc.stdout.startswith("[vs] No single VoxShift dataset")
    assert "RuntimeError: The VoxShift runner failed" in proc.stderr
    assert (tmp_path / "vs_src" / "run.py").read_bytes() == (PROVIDER / "run.py").read_bytes()
    assert not (tmp_path / "cache").exists() and not (tmp_path / "venvs").exists()  # nothing installed
    assert not (tmp_path / "working").exists()


@pytest.mark.parametrize(
    "kw",
    [
        {"kernel_slug": "Bad_Slug"},
        {"kernel_slug": "abc"},
        {"kernel_slug": "voxshift--double"},
        {"username": "some one"},
        {"dataset_ref": "no-owner"},
        {"config": {k: v for k, v in CONFIG.items() if k != "slice_tts_seed"}},
        # I4: a model is never named in the config, not even the pinned one (pins.json only)
        {"config": {**CONFIG, "slice_mt_model": PINS["models"]["mt"]["repo"]}},
        {"config": {**CONFIG, "slice_asr_model": "large-v3"}},
        {"config": {**CONFIG, "slice_tts_model": PINS["models"]["tts"]["repo"]}},
        {"config": {**CONFIG, "slice_tts_cfg": float("nan")}},
        {"config": {**CONFIG, "deadline_s": 0}},
        {"config": {**CONFIG, "deadline_s": float("inf")}},
        {"config": {**CONFIG, "deadline_s": "3480"}},
    ],
)
def test_build_kernel_rejects_bad_arguments(tmp_path: Path, kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _build(tmp_path, **kw)


def test_runner_identity_matches_dubber_formula() -> None:
    assert package.runner_code_identity() == code_identity_of(
        package.runner_files(), package.IDENTITY_VERSION
    )
    names = {p.name for p in package.runner_files()}
    assert {"slice_core.py", "run.py", "step_common.py", "asr_step.py", "mt_step.py", "tts_step.py"} <= names
    assert {"pins.json", "hallucination_blacklist.tr.txt"} <= names


def test_runner_identity_changes_with_core(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prov = tmp_path / "providers" / "kaggle_slice"
    prov.mkdir(parents=True)
    for p in package.runner_files():
        if p.parent == PROVIDER:
            shutil.copyfile(p, prov / p.name)
    blacklist = tmp_path / "config" / "hallucination_blacklist.tr.txt"
    blacklist.parent.mkdir()
    shutil.copyfile(package.BLACKLIST_PATH, blacklist)
    monkeypatch.setattr(package, "PROVIDER_DIR", prov)
    monkeypatch.setattr(package, "BLACKLIST_PATH", blacklist)
    base = package.runner_code_identity()
    assert base == package.runner_code_identity()
    seen = {base}
    for path in (prov / "slice_core.py", prov / "tts_step.py", prov / "pins.json", blacklist):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        changed = package.runner_code_identity()
        assert changed not in seen, path.name
        seen.add(changed)
        path.write_bytes(original)
    assert package.runner_code_identity() == base


# --- follow-up: run deadline, all-failed steps, crash paths ---------------------------------------


def _wait_gone(pid: int, timeout_s: float = 10.0) -> None:
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError(f"process {pid} is still alive")


def test_deadline_kills_a_running_step_and_fails_fast(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    paths = _paths(tmp_path)
    _src(paths, {**CONFIG, "deadline_s": 3})
    _attach(bdir, paths)
    paths.working.mkdir(parents=True)
    _plan(paths.work, asr_sleep=60)
    lines: list[str] = []
    start = time.time()
    code = runner.main(start, paths=paths, install=lambda *a, **k: _envs(), log=lines.append)
    assert code == 1
    assert time.time() - start < 30
    assert list(paths.working.iterdir()) == []
    assert any("Run deadline reached" in line for line in lines)
    for pid in (int(p) for p in (paths.work / "asr.pids").read_text().split()):
        _wait_gone(pid)  # the step and its own child die with its process group
    _assert_no_text(lines, capfd)


def test_no_time_left_fails_before_starting_a_step(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _plan(work)
    wav = tmp_path / "a.wav"
    _wav(wav, 0.1)
    models = runner.real_models(
        PINS,
        CONFIG,
        envs=_envs(),
        step_dir=_fake_step_dir(tmp_path / "steps"),
        work=work,
        log=lambda _m: None,
        deadline=time.time() - 1,
    )
    with pytest.raises(runner.DeadlineReached, match="Run deadline reached"):
        models.transcribe(wav, {})
    assert not (work / "logs" / "asr.log").exists()


def test_main_with_no_time_left_writes_nothing(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    paths = _paths(tmp_path)
    _src(paths, {**CONFIG, "deadline_s": 5})
    _attach(bdir, paths)
    _plan(paths.work)
    lines: list[str] = []
    assert runner.main(time.time() - 60, paths=paths, install=lambda *a, **k: _envs(), log=lines.append) == 1
    assert not paths.working.exists() or not any(paths.working.iterdir())
    assert any(line.startswith("runner failed: Run deadline reached") for line in lines)
    assert not (paths.work / "logs" / "asr.log").exists()


def test_deadline_defaults_to_an_hour(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    paths = _paths(tmp_path)
    _src(paths)  # CONFIG has no deadline_s
    _attach(bdir, paths)
    seen: dict[str, Any] = {}

    def install(*_a: Any, deadline: float, **_kw: Any) -> dict[str, runner.Env]:
        seen["install"] = deadline
        return _envs()

    def factory(_pins: dict[str, Any], _config: dict[str, Any], **kw: Any) -> runner.Models:
        seen["models"] = kw["deadline"]
        return fake_models()

    t0 = time.time()
    assert runner.main(t0, paths=paths, install=install, models_factory=factory, log=lambda _m: None) == 0
    assert seen == {"install": pytest.approx(t0 + 3600), "models": pytest.approx(t0 + 3600)}


def test_translate_batches_partial_and_all_failed() -> None:
    def run_batch(chunk: list[str]) -> list[str]:
        if any("bad" in t for t in chunk):
            raise RuntimeError(chunk[0])
        return [t.upper() for t in chunk]

    cleanups: list[int] = []
    out, errors = mt_step.translate_batches(["a", "b", "bad", "c"], 2, run_batch, lambda: cleanups.append(1))
    assert out == ["A", "B", "", ""]
    assert [(e["first"], e["count"], e["error_type"]) for e in errors] == [(2, 2, "RuntimeError")]
    assert "bad" not in json.dumps(errors) and cleanups == [1]
    with pytest.raises(step_common.ItemsFailed) as info:
        mt_step.translate_batches(["bad1", "bad2", "bad3"], 2, run_batch)
    assert info.value.record["error_type"] == "RuntimeError"
    assert any(f.startswith("test_slice_run.py:") for f in info.value.record["frames"])
    assert mt_step.translate_batches([], 2, run_batch) == ([], [])


def test_synthesize_items_partial_and_all_failed() -> None:
    def synth(item: dict[str, Any]) -> float:
        if item["text"] == "bad":
            raise RuntimeError(item["text"])
        return 0.5

    rows = tts_step.synthesize_items([{"idx": 0, "text": "ok"}, {"idx": 3, "text": "bad"}], synth)
    assert rows[0] == {"idx": 0, "gen_dur": 0.5}
    assert rows[1]["idx"] == 3 and rows[1]["error_type"] == "RuntimeError"
    assert "bad" not in json.dumps(rows)
    with pytest.raises(step_common.ItemsFailed) as info:
        tts_step.synthesize_items([{"idx": 1, "text": "bad"}, {"idx": 2, "text": "bad"}], synth)
    assert info.value.record["error_type"] == "RuntimeError"
    assert tts_step.synthesize_items([], synth) == []


def test_run_fails_when_every_mt_batch_failed(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    work = tmp_path / "work"
    _plan(work, mt_fail=[0, 1, 2])
    lines: list[str] = []
    out = tmp_path / "result.zip"
    with pytest.raises(runner.RunnerError, match="translated no line"):
        runner.run(bdir, work, out, _real_models(tmp_path, work, lines), lines.append, config=CONFIG)
    assert not out.exists()  # no zero-dub result to import and reuse
    assert lines.count("mt batch failed: RuntimeError at mt_step.py:7:main") == 3
    _assert_no_text(lines, capfd)


def test_run_fails_when_every_tts_item_failed(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    out = tmp_path / "result.zip"
    calls: list[str] = []
    models = fake_models(tts_fail=frozenset({0, 1, 2}), calls=calls)
    with pytest.raises(runner.RunnerError, match="synthesized no segment"):
        runner.run(bdir, tmp_path / "work", out, models, lambda _m: None)
    assert calls == ["asr", "mt", "tts"] and not out.exists()


def test_step_main_turns_all_items_failed_into_error_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def main(_work: Path) -> None:
        try:
            raise RuntimeError(SECRET_SENTENCES[1])
        except RuntimeError as exc:
            record = step_common.error_fields(exc)
        raise step_common.ItemsFailed(record)

    monkeypatch.setattr(sys, "argv", ["tts_step.py", str(tmp_path)])
    with pytest.raises(SystemExit) as info:
        step_common.step_main("tts", main)
    assert info.value.code == 1
    raw = (tmp_path / "error.json").read_text(encoding="utf-8")
    err = json.loads(raw)
    assert set(err) == {"step", "exc_type", "frames"}
    assert err["step"] == "tts" and err["exc_type"] == "RuntimeError"
    assert any(re.fullmatch(r"test_slice_run\.py:\d+:main", f) for f in err["frames"])
    assert SECRET_SENTENCES[1] not in raw


def test_build_kernel_embeds_the_deadline(tmp_path: Path) -> None:
    folder = _build(tmp_path, config={**CONFIG, "deadline_s": 3480})
    ns: dict[str, Any] = {"__name__": "vs_bundle_test"}
    exec(compile((folder / "run_slice.py").read_text(encoding="utf-8"), "run_slice.py", "exec"), ns)
    src = ns["materialize"](tmp_path / "src")
    assert json.loads((src / runner.CONFIG_NAME).read_text(encoding="utf-8"))["deadline_s"] == 3480


def test_main_with_a_step_crashing_mid_run_writes_nothing(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    paths = _paths(tmp_path)
    _src(paths)
    _attach(bdir, paths)
    paths.working.mkdir(parents=True)
    _plan(paths.work, tts_raise_after=1)
    lines: list[str] = []
    assert runner.main(paths=paths, install=lambda *a, **k: _envs(), log=lines.append) == 1
    assert list(paths.working.iterdir()) == []
    failed = [line for line in lines if line.startswith("step tts failed:")]
    assert len(failed) == 1
    assert re.fullmatch(
        r"step tts failed: RuntimeError at tts_step\.py:\d+:main < step_common\.py:\d+:step_main", failed[0]
    )
    _assert_no_text(lines, capfd)


def test_step_exit_without_error_record(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _plan(work, asr_exit=3)
    wav = tmp_path / "a.wav"
    _wav(wav, 0.1)
    lines: list[str] = []
    with pytest.raises(runner.StepFailed) as info:
        _real_models(tmp_path, work, lines).transcribe(wav, {})
    assert info.value.step == "asr" and info.value.exc_type == "exit code 3"
    assert "step asr crashed with exit code 3 and no error record" in lines


def test_mt_batch_errors_are_logged_and_kept_original(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    work = tmp_path / "work"
    _plan(work, mt_fail=[1])
    lines: list[str] = []
    out = tmp_path / "result.zip"
    report = runner.run(bdir, work, out, _real_models(tmp_path, work, lines), lines.append, config=CONFIG)
    assert [s["skip_reason"] for s in _segments(out, "translations")] == [None, "translation_failed", None]
    assert report["dubbed"] == 2
    assert "mt batch failed: RuntimeError at mt_step.py:7:main" in lines
    _assert_no_text(lines, capfd)
