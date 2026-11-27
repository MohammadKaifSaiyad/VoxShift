# Phase 1 Skeleton and Minimal UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A runnable local app where a video uploaded in the browser (or via the CLI) becomes a pass-through MP4 with two audio tracks, built on the SPEC's real architecture so later phases add the ML stages without rewrites.

**Architecture:** A uv workspace with the `dubber` core package (config, SQLite/SQLAlchemy data model with Alembic migrations, stage engine, FFmpeg wrapper, provider protocol, remote batch export/import, worker, CLI) and a FastAPI app that only reads/writes the database and files. The worker runs the Phase 1 pipeline `INGESTING → EXTRACTING_AUDIO → RENDERING_VIDEO`; the React UI talks only to the API. No ML runs anywhere in this phase.

**Tech Stack:** Python 3.11, uv workspace, SQLAlchemy 2 + Alembic, Pydantic 2 + pydantic-settings, FastAPI + Uvicorn, FFmpeg/ffprobe (user-installed), yt-dlp as a subprocess, pytest, ruff, mypy; React + Vite + TypeScript, Vitest + Testing Library.

**Spec:** `docs/SPEC.md` (§0, §1.2–1.3, §6.1–6.7, §7, §8.0–8.2, §11, §13, §14, §15 rows 1–6/35/36/42/49–51, §16.1, §17 Phase 1, §18.3) and `docs/DECISIONS.md` D-104.

## Global Constraints

- API binds `127.0.0.1:8000`; no authentication; never runs stages (§6.1, §13).
- API and worker never import torch, MLX or any ML library; numpy and soundfile are allowed (§0.5).
- SQLite via SQLAlchemy in WAL mode with schema migrations; the database is the authority for editable state (§6.1, §7).
- Stage names exactly as §8.0, in that order: `INGESTING, EXTRACTING_AUDIO, SEPARATING_AUDIO, DETECTING_SPEECH, TRANSCRIBING, ALIGNING_WORDS, DIARIZING, BUILDING_SEGMENTS, BUILDING_SPEAKER_PROFILES, CAST_REVIEW, EXTRACTING_REFERENCES, AUDITIONING_VOICES, REGISTERING_VOICES, TRANSLATING, TRANSLATION_REVIEW, GENERATING_TTS, FIT_AND_PLACE, MIXING_AUDIO, RENDERING_VIDEO, VALIDATING`.
- Status values exactly as §7.1.
- `MAX_VIDEO_MINUTES=120`; `QUIET_LUFS=-40`; `MP4_COPY_CODECS = h264, hevc, av1, vp9`; native `aac` encoder at 192 kb/s; `-movflags +faststart` for MP4; HEVC in MP4 uses `-tag:v hvc1` (§6.5, §8.2, §11).
- Job directory layout and file names as §6.6; `<h>` = first 12 hex characters of the producing `input_hash`.
- Mocks and fake executables live only under `tests/` (§0.3).
- Never log transcript/translation text or secrets; FFmpeg/yt-dlp stderr goes to `stderr.log` files, and user-facing errors are fixed readable messages (§0.9).
- Default test command `uv run pytest -m "not models and not long"`; lint `uv run ruff check .`; type-check `uv run mypy core/dubber/src apps/api/src`. Each must pass before every commit (§0.6). The existing stdlib spike tests stay out of this suite (`--ignore=tests/spikes`) and keep running with `python3 -m unittest discover -s tests/spikes`.
- D-104: licence lock files and gate enforcement are deferred; the gate exists as a seam that allows everything and records a warning. D-84/D-85/D-90 stand: no ML, no model downloads, no Kaggle upload in this phase.
- Approving this plan approves installing the non-ML packages above via `uv sync` and `npm install` into the project only.

## Review Focus

1. A multi-GB upload (the 771 MB chunk or the 2.6 GB episode) must stream to disk in chunks while hashing, never be buffered in memory, and an over-limit upload must return 413 with the partial file removed. → Task 7 and Task 14 tests.
2. Non-ASCII filenames with spaces (`Kudüs Fatihi 1. Bölüm.mp4`) must never become storage paths; they are kept only as `original_filename` for display. → Task 14 test.
3. Seeking in the browser player needs HTTP Range on the download endpoint (206 with `Content-Range`). → Task 14 test.
4. A worker killed mid-stage (Ctrl-C, laptop sleep) must not leave a job `RUNNING` forever: on worker start, stale jobs are requeued and verified stages reused. → Task 6 test.
5. A double-clicked submit (two simultaneous identical submissions) must yield one job, not an integrity error. → Task 7 test.

---

## File Structure

```
pyproject.toml                         uv workspace root; dev deps; pytest/ruff/mypy config
core/dubber/pyproject.toml             package `dubber`; console script `dubber`
core/dubber/src/dubber/
  config.py        Settings (pydantic-settings) and get_settings()
  stages.py        Stage enum (§8.0), PIPELINE_PHASE1, STAGE_WEIGHTS
  errors.py        Retryable, NeedsSmallerConfig, Fatal, LicenseBlockedError
  hashing.py       sha256_file, canonical_json, input_hash, short
  storage.py       JobPaths (§6.6), publish()
  checkpoints.py   ItemCheckpoint (per-item results within an attempt)
  ffmpeg.py        probe(), run_ffmpeg(), integrated_lufs(), require_ffmpeg()
  doctor.py        local checks;  remote_doctor.py  stdlib-only execution-host preflight
  db/              models.py, session.py, migrations/ (Alembic env + 0001_initial)
  providers/       protocol.py (request/events/result, run_provider), gate.py (licence seam)
  engine/          base.py (StageImpl, StageContext, StageOutput), runner.py, manifest.py
  stages_impl/     ingest.py, extract_audio.py, render.py
  jobs.py          JobRequest, stream_to_file, create_job, normalize_url
  url_ingest.py    validate_url, fetch_metadata, download, ytdlp_version_age_days
  batch/           manifest.py, export.py, importer.py (§6.7)
  pipeline.py      build_stage_registry()
  worker.py        claim_next_job, run_worker
  cli.py, __main__.py
apps/api/pyproject.toml, apps/api/src/voxshift_api/{app.py, schemas.py}
apps/frontend/     Vite + React + TS: src/{api.ts, stages.ts, App.tsx, pages/*.tsx}
tests/             conftest.py, media.py, mocks/, unit/, integration/, edge_cases/
```

`data/` (default `DATA_DIR`), `apps/frontend/node_modules/` and `apps/frontend/dist/` are git-ignored.

---

### Task 1: Workspace, settings and stage list

**Files:**
- Create: `pyproject.toml`, `core/dubber/pyproject.toml`, `core/dubber/src/dubber/{__init__.py,config.py,stages.py}`, `apps/api/pyproject.toml`, `apps/api/src/voxshift_api/__init__.py`, `tests/conftest.py`, `tests/unit/test_config.py`
- Modify: `.gitignore` (add `data/`, `apps/frontend/node_modules/`, `apps/frontend/dist/`)

**Interfaces:**
- Produces: `Settings` fields `data_dir: Path = Path("data")`, `max_video_minutes: float = 120`, `max_upload_gb: float = 10`, `disk_reserve_gb: float = 5`, `keep_intermediates: bool = True`, `quiet_lufs: float = -40.0`, `asr_norm_lufs: float = -23.0`, `mp4_copy_codecs: list[str] = ["h264","hevc","av1","vp9"]`, `url_extractors: list[str] = ["youtube"]`, `api_host: str = "127.0.0.1"`, `api_port: int = 8000`, `ffmpeg_bin: str = "ffmpeg"`, `ffprobe_bin: str = "ffprobe"`, `ytdlp_command: list[str] = ["yt-dlp"]`, `ytdlp_timeout_s: float = 900`, `stage_max_attempts: int = 3`, `retry_base_s: float = 2.0`, `worker_poll_s: float = 1.0`, `lease_timeout_s: float = 60`, plus batch limits `batch_max_bytes: int = 4 GiB`, `batch_max_uncompressed_bytes: int = 8 GiB`, `batch_max_entries: int = 10000`. Env names are the upper-case field names (`DATA_DIR`, `MAX_VIDEO_MINUTES`, …). `get_settings() -> Settings` is `lru_cache`d.
- Produces: `class Stage(StrEnum)` with the 20 §8.0 members; `PIPELINE_PHASE1: tuple[Stage, ...] = (INGESTING, EXTRACTING_AUDIO, RENDERING_VIDEO)`; `STAGE_WEIGHTS: dict[Stage, float]` covering all 20.
- Produces: `tests/conftest.py` fixture `settings(tmp_path, monkeypatch) -> Settings` pointing `DATA_DIR` at `tmp_path/"data"` and clearing the cache.

- [ ] **Step 1: Write the failing tests**

```python
def test_stage_names_and_order():
    assert [s.value for s in Stage] == ["INGESTING", "EXTRACTING_AUDIO", "SEPARATING_AUDIO",
        "DETECTING_SPEECH", "TRANSCRIBING", "ALIGNING_WORDS", "DIARIZING", "BUILDING_SEGMENTS",
        "BUILDING_SPEAKER_PROFILES", "CAST_REVIEW", "EXTRACTING_REFERENCES", "AUDITIONING_VOICES",
        "REGISTERING_VOICES", "TRANSLATING", "TRANSLATION_REVIEW", "GENERATING_TTS", "FIT_AND_PLACE",
        "MIXING_AUDIO", "RENDERING_VIDEO", "VALIDATING"]
    assert PIPELINE_PHASE1 == (Stage.INGESTING, Stage.EXTRACTING_AUDIO, Stage.RENDERING_VIDEO)
    assert set(STAGE_WEIGHTS) == set(Stage)

def test_settings_defaults(settings):
    assert (settings.max_video_minutes, settings.quiet_lufs, settings.api_host) == (120, -40.0, "127.0.0.1")
    assert settings.mp4_copy_codecs == ["h264", "hevc", "av1", "vp9"]

def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("MAX_VIDEO_MINUTES", "5"); get_settings.cache_clear()
    assert get_settings().max_video_minutes == 5
```

- [ ] **Step 2:** `uv sync` then `uv run pytest tests/unit/test_config.py -v` → FAIL (import errors).
- [ ] **Step 3:** Write the workspace and package files. Root `pyproject.toml`: `[tool.uv.workspace] members = ["core/dubber", "apps/api"]`; dev group `pytest`, `httpx`, `ruff`, `mypy`; `[tool.pytest.ini_options] addopts = "--ignore=tests/spikes"`, markers `models` and `long`, `testpaths = ["tests"]`; ruff line length 110; mypy `python_version = "3.11"`, `disallow_untyped_defs = true` for `dubber` and `voxshift_api`. `requires-python = ">=3.11,<3.12"`.
- [ ] **Step 4:** `uv run pytest tests/unit/test_config.py -v` → PASS; `uv run ruff check .`; `uv run mypy core/dubber/src apps/api/src` → clean.
- [ ] **Step 5:** Commit `Phase 1: workspace, settings and stage list`.

### Task 2: Database schema, WAL and migrations

**Files:**
- Create: `core/dubber/src/dubber/db/{__init__.py,models.py,session.py}`, `core/dubber/src/dubber/db/migrations/{env.py,script.py.mako,versions/0001_initial.py}`, `tests/unit/test_db.py`

**Interfaces:**
- Produces: enums `JobStatus`, `StageRunStatus`, `DubStatus`, `SkipReason` with exactly the §7.1 values; ORM models `Job, StageRun, RemoteBatch, RemoteCopy, Artifact, Segment, SpeakerProfile, SpeakerOverride, SegmentOverride, Voice, Metric` with the §7.2 fields (JSON fields as `sqlalchemy.JSON`; `Job.metadata` is mapped as attribute `metadata_json`, column name `metadata`). IDs are 32-char hex UUID strings. Constraints: `Job.idempotency_key` unique; `(Artifact.job_id, Artifact.name)` unique; `(StageRun.job_id, StageRun.stage, StageRun.attempt)` unique.
- Produces: `make_engine(db_path: Path) -> Engine` (on connect: `PRAGMA journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout=5000`); `migrate(engine: Engine) -> None` (Alembic `upgrade head`, script location inside the package); `session_factory(engine) -> sessionmaker[Session]`; `open_db(settings) -> sessionmaker[Session]` (creates `data_dir`, `<data_dir>/voxshift.db`, migrates).
- Produces: `conftest.py` fixture `db(settings) -> sessionmaker[Session]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_migration_creates_all_tables(db):
    names = set(inspect(db.kw["bind"]).get_table_names()) - {"alembic_version"}
    assert names == {"jobs", "stage_runs", "remote_batches", "remote_copies", "artifacts", "segments",
                     "speaker_profiles", "speaker_overrides", "segment_overrides", "voices", "metrics"}

def test_wal_mode(db):
    with db() as s: assert s.execute(text("PRAGMA journal_mode")).scalar() == "wal"

def test_status_enums_match_spec():
    assert [e.value for e in JobStatus] == ["QUEUED", "RUNNING", "PAUSED", "COMPLETED", "FAILED", "CANCELLED"]
    assert [e.value for e in StageRunStatus] == ["PENDING", "RUNNING", "SUCCEEDED", "REUSED", "SKIPPED", "FAILED", "CANCELLED"]
```

plus `test_idempotency_key_unique` and `test_artifact_name_unique_per_job` (second insert raises `IntegrityError`).

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement models, session helpers and `0001_initial` (hand-written to match the models; `migrate` must be the only schema creator, never `create_all`).
- [ ] **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: data model, WAL and migrations`.

### Task 3: Hashing, job storage layout and item checkpoints

**Files:**
- Create: `core/dubber/src/dubber/{hashing.py,storage.py,checkpoints.py}`, `tests/unit/{test_hashing.py,test_storage.py}`

**Interfaces:**
- Produces: `sha256_file(path: Path) -> str` (1 MiB reads); `canonical_json(value: object) -> bytes` (sorted keys, compact separators, UTF-8, `allow_nan=False`); `input_hash(stage: str, stage_version: int, inputs: Mapping[str, str], config: Mapping[str, object], code_identity: str, db_state: Mapping[str, object]) -> str`; `short(h: str) -> str` (first 12 hex chars); `code_identity() -> str` (sha256 over the sorted relative paths and bytes of `dubber`'s `.py` files plus the package version).
- Produces: `JobPaths(data_dir: Path, job_id: str)` with `root`, `source_dir`, `audio_dir`, `output_dir`, `runs_dir`, `batches_dir`, `manifest_path` per §6.6, `attempt_dir(stage: Stage, attempt: int) -> Path`, `tmp_dir(stage, attempt) -> Path` (= attempt dir `/tmp`); `publish(src: Path, dest: Path) -> None` (`os.replace`, same filesystem; raises `FileExistsError` if `dest` exists).
- Produces: `ItemCheckpoint(run_dir: Path)` with `record(item_id: str, payload: dict[str, object]) -> None` (append one JSON line to `items.ndjson`, flush + fsync) and `completed() -> dict[str, dict[str, object]]` (ignores a truncated final line).

- [ ] **Step 1: Write the failing tests** — `test_input_hash_is_order_independent` (same mappings in different insertion order → equal), `test_input_hash_changes_with_each_part` (changing any one of stage version, an input sha, a config value, code identity or db state changes it), `test_short_is_12_hex`, `test_paths_follow_spec_layout` (`attempt_dir(Stage.INGESTING, 2) == root/"runs/INGESTING/2"`), `test_publish_refuses_overwrite`, `test_checkpoint_ignores_truncated_last_line`.
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: hashing, storage layout and checkpoints`.

### Task 4: FFmpeg wrapper, doctor and test media

**Files:**
- Create: `core/dubber/src/dubber/{errors.py,ffmpeg.py,doctor.py,remote_doctor.py}`, `tests/media.py`, `tests/mocks/fake_ytdlp.py`, `tests/unit/test_ffmpeg.py`, `tests/edge_cases/test_environment.py`

**Interfaces:**
- Produces (`errors.py`): `class DubberError(Exception)` with `user_message: str`; subclasses `Retryable`, `NeedsSmallerConfig`, `Fatal`, `LicenseBlockedError(Fatal)`.
- Produces: `StreamInfo(index, codec_type, codec_name, channels: int|None, channel_layout: str|None, sample_rate: int|None, language: str|None, default: bool, start_time: float)`, `ProbeResult(format_name: str, duration_s: float, streams: list[StreamInfo])` (Pydantic); `probe(path: Path, settings) -> ProbeResult`; `run_ffmpeg(args: list[str], settings, stderr_log: Path) -> None` (prefixes `-hide_banner -nostdin -n`, writes stderr to `stderr_log`, raises `FFmpegError(Fatal)` whose `user_message` is fixed text plus the log path, never the stderr itself); `integrated_lufs(path: Path, settings) -> float` (ebur128 summary `I:`); `require_ffmpeg(settings) -> None` raises `Fatal("FFmpeg/ffprobe not found: install FFmpeg and run `dubber doctor`.")`.
- Produces: `Check(name: str, ok: bool, required: bool, detail: str)`; `run_doctor(settings) -> list[Check]` — required: `ffmpeg`, `ffprobe`, `aac encoder`, `data dir writable`, `free disk ≥ DISK_RESERVE_GB`, `database migrated`; optional (ok=False only warns): `yt-dlp` (version; "older than 60 days" when stale), `deno`.
- Produces: `remote_doctor.remote_preflight() -> dict[str, object]` (stdlib only: Python version, `nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader`, free bytes of `/tmp` and `/kaggle/working` when present, `CUDA_VISIBLE_DEVICES`); `python -m dubber.remote_doctor` prints it as JSON.
- Produces (`tests/media.py`): `make_video(path, *, seconds=4.0, vcodec="libx264", audio: Literal["stereo","5.1","none"]="stereo", tracks: list[tuple[str, bool]] = [("tur", True)], audio_offset_s=0.0, volume_db=0.0, tone_channel: str|None=None) -> Path` using lavfi `testsrc2` and `sine`; session-scoped cache. `tests/mocks/fake_ytdlp.py` is a script driven by env vars (`FAKE_YTDLP_MODE=ok|private|http503|long`, `FAKE_YTDLP_VERSION`) that writes calls to `FAKE_YTDLP_LOG`.

- [ ] **Step 1: Write the failing tests** — `test_probe_reads_streams` (4 s stereo fixture → one h264 video, one aac audio, duration ≈ 4.0 ± 0.1); `test_ffmpeg_error_is_readable_and_logs_stderr` (bad input → `FFmpegError`, `stderr_log` non-empty, `user_message` excludes stderr text); `test_ec42_ffmpeg_missing` (`ffmpeg_bin="/nonexistent/ffmpeg"` → doctor `ffmpeg` check `ok=False, required=True` and `require_ffmpeg` raises `Fatal` mentioning FFmpeg); `test_doctor_flags_stale_ytdlp` (fake version `2025.10.14` → yt-dlp check `ok=False, required=False`, detail contains "older than 60 days"); `test_remote_preflight_shape` (subprocess and disk patched; keys present; no exception without `nvidia-smi`).
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: FFmpeg wrapper, doctor and test media`.

### Task 5: Provider protocol and licence seam

**Files:**
- Create: `core/dubber/src/dubber/providers/{__init__.py,protocol.py,gate.py}`, `tests/mocks/mock_provider.py`, `tests/unit/test_provider_protocol.py`

**Interfaces:**
- Consumes: errors from Task 4.
- Produces: `ProviderRequest(schema_version: Literal[1]=1, stage: str, inputs: dict[str, str], config: dict[str, object], model_lock_ids: list[str], device: str)`; `ProviderResult(schema_version: Literal[1]=1, status: Literal["ok","error"], error_type: Literal["Retryable","NeedsSmallerConfig","Fatal","LicenseBlockedError"]|None=None, error_message: str|None=None, outputs: dict[str, str]={})`; `read_events(run_dir: Path) -> list[dict[str, object]]` (NDJSON; truncated final line ignored).
- Produces: `offline_env(base: Mapping[str, str]) -> dict[str, str]` (copies only `PATH, HOME, LANG, LC_ALL, TMPDIR`; sets `HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, HF_DATASETS_OFFLINE=1, HF_HUB_DISABLE_TELEMETRY=1, PYTHONNOUSERSITE=1`); `run_provider(command: list[str], run_dir: Path, request: ProviderRequest, *, timeout_s: float, extra_env: Mapping[str, str]|None=None) -> ProviderResult` — writes `request.json`, runs in a new process group with `offline_env`, stderr to `stderr.log`; maps `error_type` to the typed exception; exit by SIGKILL → `NeedsSmallerConfig`; timeout → SIGTERM the group, SIGKILL after 10 s, raise `Retryable`; missing/invalid `result.json` → `Fatal`.
- Produces: `check_licence(model_ids: Sequence[str], warnings: list[str]) -> None` — under D-104 allows all and appends `"licence_gate_deferred_D-104"` once.

- [ ] **Step 1: Write the failing tests** — `test_ok_result_and_events_are_read`; `test_error_types_map_to_exceptions` (parametrized over the four types); `test_sigkill_maps_to_needs_smaller_config`; `test_timeout_kills_group_and_is_retryable` (mock sleeps; `timeout_s=0.5`); `test_offline_env_drops_tokens` (`HF_TOKEN` in parent env → absent in child; `HF_HUB_OFFLINE == "1"`); `test_licence_seam_allows_and_warns_once`.
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: provider protocol and deferred licence seam`.

### Task 6: Stage engine

**Files:**
- Create: `core/dubber/src/dubber/engine/{__init__.py,base.py,runner.py,manifest.py}`, `tests/unit/test_engine.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces: `StageOutput(name: str, kind: str, tmp_path: Path, final_rel: str, downloadable: bool = False)` where `final_rel` may contain `{h}` (e.g. `"audio/source_48k.{h}.wav"`); `StageContext(session: Session, job: Job, paths: JobPaths, settings: Settings, attempt: int, tmp_dir: Path, warnings: list[str])`; `class StageImpl(Protocol)`: `stage: Stage`, `version: int`, `config_keys: tuple[str, ...]`, `inputs(ctx) -> dict[str, str]` (artifact name → sha256), `db_state(ctx) -> dict[str, object]`, `run(ctx) -> list[StageOutput]`.
- Produces: `run_job(sf: sessionmaker[Session], job_id: str, settings: Settings, *, worker_id: str, stages: Mapping[Stage, StageImpl], pipeline: Sequence[Stage] = PIPELINE_PHASE1, sleep: Callable[[float], None] = time.sleep) -> JobStatus`. Per stage: stop if `job.status == CANCELLED`; compute `input_hash`; if a `SUCCEEDED` StageRun has the same hash and every artifact it produced still matches its recorded sha256 → add a `REUSED` StageRun; otherwise run attempts up to `stage_max_attempts` (`Retryable` → sleep `retry_base_s * 2**(n-1)`; `Fatal` or exhausted → job `FAILED` with `error_type` class name and `error_message = user_message`); publish each output from `tmp_path` to `paths.root / final_rel.format(h=short(input_hash))`, upsert the `Artifact` row by `(job_id, name)`, set `StageRun` `SUCCEEDED`; update `current_stage`, `progress` (weighted over `pipeline`), heartbeat; write `manifest.json`; end with `COMPLETED`.
- Produces: `export_manifest(session, job_id, paths) -> None` (artifact rows sorted by name: name, kind, path relative to job root, size, sha256); `requeue_stale_jobs(session, settings, now: datetime) -> list[str]` (RUNNING jobs whose latest StageRun heartbeat is older than `lease_timeout_s` → that StageRun `FAILED` with `error_type="Interrupted"`, job `QUEUED`).

- [ ] **Step 1: Write the failing tests** (fake stages defined in the test file) — `test_stage_runs_and_registers_artifacts`; `test_same_input_hash_is_reused` (second `run_job` records `REUSED`, fake stage not called); `test_changed_artifact_forces_rerun` (edit a published file → stage runs again, edge case 43 behaviour); `test_retryable_backs_off_then_succeeds` (sleeps recorded `[2.0, 4.0]`); `test_fatal_fails_job_with_readable_message`; `test_cancel_between_stages` (job set `CANCELLED` by stage 1 → stage 2 never runs, final status `CANCELLED`); `test_never_overwrites_published_files`; `test_stale_running_job_is_requeued` (Review Focus 4); `test_manifest_matches_artifact_rows`.
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: stage engine`.

### Task 7: Job creation and upload streaming

**Files:**
- Create: `core/dubber/src/dubber/jobs.py`, `tests/unit/test_jobs.py`, `tests/edge_cases/test_input.py` (ec35)

**Interfaces:**
- Produces: `JobRequest(source_path: Path|None=None, source_url: str|None=None, original_filename: str|None=None, source_language: str="tr", target_language: str="en", consent_confirmed: bool, pause_after_translation: bool=False, audio_stream_index: int|None=None, glossary: list[str]=[])`; `class UploadTooLarge(Fatal)`; `stream_to_file(chunks: Iterable[bytes], dest: Path, max_bytes: int) -> tuple[str, int]` (writes `dest` incrementally, returns sha256 and size; on overflow deletes `dest` and raises); `normalize_url(url: str) -> str` (lower-case scheme/host, drop fragment, for YouTube keep only `v`); `create_job(session, settings, req: JobRequest, *, source_sha256: str|None) -> tuple[Job, bool]` — `ValueError("consent_confirmed must be true")` when false; exactly one of path/url; language codes match `^[a-z]{2,3}$`; `idempotency_key = sha256(canonical_json({"source": source_sha256 or normalize_url(url), "src": …, "tgt": …, "config": config_snapshot_hash}))`; on `IntegrityError` roll back and return the existing job with `created=False`. Uploads are staged at `<data_dir>/uploads/<uuid>.part`; the path is kept in `Job.metadata_json["upload_path"]`.

- [ ] **Step 1: Write the failing tests** — `test_ec35_duplicate_submission` (same file twice → same job id, second `created is False`); `test_concurrent_duplicate_yields_one_job` (two sessions, both commit → one row; Review Focus 5); `test_consent_required`; `test_stream_to_file_is_chunked_and_limited` (generator of 1 MiB chunks consumed lazily; over the limit → `UploadTooLarge` and no file left; Review Focus 1); `test_youtube_url_normalization` (`&list=…`, `#t=1` dropped).
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: job creation and upload streaming`.

### Task 8: URL validation and yt-dlp ingest

**Files:**
- Create: `core/dubber/src/dubber/url_ingest.py`; Modify: `tests/edge_cases/test_input.py` (ec01–ec04)

**Interfaces:**
- Produces: `class UrlRejected(Fatal)`; `validate_url(url: str, settings, resolver: Callable[..., list] = socket.getaddrinfo) -> str` — `http(s)` only; host required; host must match the extractor allowlist (`youtube` → `youtube.com`, `*.youtube.com`, `youtu.be`); every resolved address must not be private, loopback, link-local, multicast, reserved, unspecified, CGNAT `100.64.0.0/10` or unique-local `fc00::/7`. `UrlMetadata(id: str, title: str, duration_s: float, extractor: str)`; `fetch_metadata(url, settings) -> UrlMetadata` (`ytdlp_command + ["--dump-single-json", "--no-playlist", "--no-warnings", url]`, timeout); `download(url, dest_dir: Path, settings) -> Path` (same format preference as `scripts/download_video.py`: `bv*[vcodec^=avc1][ext=mp4]+ba[acodec^=mp4a][ext=m4a]/b[vcodec^=avc1][ext=mp4]/bv*[ext=mp4]+ba[ext=m4a]/b`, `--merge-output-format mp4`, `--no-playlist`); errors: stderr matching private/unavailable/removed → `Fatal("The video is private or unavailable.")`; HTTP 5xx, timeouts, connection resets → `Retryable("Download failed; will retry.")`; other non-zero exits → `Fatal("Download failed.")`. Raw stderr only to the stage `stderr.log`. `ytdlp_version_age_days(settings) -> tuple[str, int]|None`.

- [ ] **Step 1: Write the failing tests** — `test_ec01_invalid_url` (`"not a url"`, `"ftp://x.y"` → `UrlRejected` with a readable message); `test_ec02_unsupported_url` (`https://vimeo.com/1`, `http://127.0.0.1/x`, `http://[::1]/`, a YouTube host resolving to `10.0.0.5` and to `100.64.1.1` via a fake resolver → `UrlRejected`); `test_ec03_unavailable_video` (fake yt-dlp `private` → `Fatal` "private or unavailable"); `test_ec04_download_failure` (fake yt-dlp `http503` → `Retryable`).
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: URL validation and yt-dlp ingest`.

### Task 9: INGESTING stage

**Files:**
- Create: `core/dubber/src/dubber/stages_impl/{__init__.py,ingest.py}`; Modify: `tests/edge_cases/test_input.py` (ec51), Create: `tests/edge_cases/test_audio_quality.py` (ec05), `tests/edge_cases/test_content.py` (ec50 selection)

**Interfaces:**
- Consumes: Tasks 4, 6, 7, 8.
- Produces: `IngestStage` (`stage=INGESTING`, `version=1`, `config_keys=("max_video_minutes",)`). Source = staged upload (moved) or URL (metadata duration check **before** download, then download into `tmp_dir`). Probe; duration > limit → `Fatal(f"The video is {m:.1f} min; the limit is {limit:g} min (MAX_VIDEO_MINUTES).")`; no audio → `Fatal("The video has no audio stream.")`. Outputs `source` → `source/source.<ext>` where `ext` comes from the probed container (`mov,mp4,…` → `mp4`; `matroska,webm` → `mkv`; else first name), never from the filename, and `probe` → `source/probe.json`. Sets `job.source_sha256`, `job.audio_stream_index`, `job.metadata_json["audio_track_reason"]`.
- Produces: `select_audio_track(probe: ProbeResult, source_language: str, override: int|None) -> tuple[int, str]` — override if valid (`"override"`); else first stream whose language is in `{"tr": {"tr","tur"}, "en": {"en","eng"}}[source_language]` (`"language"`); else the default-disposition stream (`"default"`); else first (`"first"`).

- [ ] **Step 1: Write the failing tests** — `test_ec51_duration_limit` (upload: `max_video_minutes=0.05` with a 4 s fixture → `FAILED`, message contains "limit"; URL: fake yt-dlp `long` (7,500 s) → `Fatal` and no download call in `FAKE_YTDLP_LOG`); `test_ec05_no_audio_stream`; `test_ec50_track_selection` (tracks `[("eng", True), ("tur", False)]` → tur/`"language"`; override 1 → `"override"`; no tag match → default); `test_source_ext_from_container_not_filename` (mp4 uploaded as `clip.txt` → `source/source.mp4`).
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: INGESTING stage`.

### Task 10: EXTRACTING_AUDIO stage

**Files:**
- Create: `core/dubber/src/dubber/stages_impl/extract_audio.py`; Modify: `tests/edge_cases/test_content.py` (ec49, ec50 downmix), `tests/edge_cases/test_audio_quality.py` (ec06)

**Interfaces:**
- Produces: `ExtractAudioStage` (`version=1`, `config_keys=("quiet_lufs","asr_norm_lufs")`); outputs `audio/source_48k.{h}.wav` (`pcm_f32le`, stereo, 48 kHz), `audio/source_16k_mono.{h}.wav` (`pcm_s16le`, mono, 16 kHz), and only when `source_lufs < quiet_lufs` also `audio/source_16k_mono_asr.{h}.wav` (loudnorm to `asr_norm_lufs`) plus warning `"quiet_audio"`; `Metric(name="source_lufs", unit="LUFS")`; `job.audio_offset_s` and `job.metadata_json["source_channel_layout"]`.
- Produces: `offset_filter(offset_s: float) -> str|None` (`offset = audio start_time − first video start_time`; positive → `adelay` padding, negative → `atrim` + `asetpts`, 0 → None); `downmix_filter(layout: str|None, channels: int) -> str|None` — `None` for ≤ 2 channels; for 5.1 (`BL/BR` or side `SL/SR`): `pan=stereo|FL=FL+0.7071*FC+0.7071*<BL|SL>|FR=FR+0.7071*FC+0.7071*<BR|SR>` (LFE dropped, §8.2 ITU-R BS.775); other layouts → `Fatal("Unsupported channel layout: …")`.

- [ ] **Step 1: Write the failing tests** — `test_ec49_audio_start_offset` (fixture with +0.5 s audio offset → `audio_offset_s` 0.5 ± 0.03 and `source_48k` duration within 0.05 s of video duration); `test_ec50_downmix_51_itu` (tone only in FC → L and R RMS each 3.0 ± 0.5 dB below the FC tone level; tone only in LFE → both channels below −60 dBFS); `test_ec06_quiet_audio` (−55 dB tone → warning and ASR copy exist; −20 dB tone → neither); `test_output_formats` (48 kHz stereo float32; 16 kHz mono s16).
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: EXTRACTING_AUDIO stage`.

### Task 11: Pass-through RENDERING_VIDEO stage

**Files:**
- Create: `core/dubber/src/dubber/stages_impl/render.py`, `tests/integration/test_render_passthrough.py`

**Interfaces:**
- Produces: `RenderStage` (`version=1`, `config_keys=("mp4_copy_codecs",)`); `choose_container(video_codec: str, settings) -> Literal["mp4","mkv"]`. Output `output/dubbed.{h}.mp4|mkv` (`kind` `video_mp4|video_mkv`, `downloadable=True`): video stream-copied (`-tag:v hvc1` for HEVC in MP4); track 0 = `source_48k` encoded `aac` 192 kb/s, default disposition, `language=eng` (ISO 639-2 of target), `title="Pass-through (not dubbed)"`; track 1 = selected original stream copied (`language=tur`, `title="Original"`, not default); global `comment="Pass-through (Phase 1, not dubbed)"`; `-movflags +faststart` for MP4. FFmpeg failure → `FFmpegError` with a readable message.

- [ ] **Step 1: Write the failing tests** — `test_passthrough_has_copied_video_and_two_audio_tracks` (probe: same video codec, one video stream, two audio streams, only track 0 default, languages `eng`/`tur`, titles as above, audio/video durations within 0.5 s); `test_vp8_source_renders_mkv` (`vcodec="libvpx"` → `.mkv`, kind `video_mkv`).
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: pass-through render`.

### Task 12: Worker and CLI

**Files:**
- Create: `core/dubber/src/dubber/{pipeline.py,worker.py,cli.py,__main__.py}`, `tests/integration/test_cli_run.py`; Modify: `tests/edge_cases/test_input.py` (ec36), `core/dubber/pyproject.toml` (`[project.scripts] dubber = "dubber.cli:main"`)

**Interfaces:**
- Produces: `build_stage_registry() -> dict[Stage, StageImpl]` (the three Phase 1 stages); `claim_next_job(session, worker_id: str) -> str|None` (oldest `QUEUED`, claimed with a conditional `UPDATE … WHERE status='QUEUED'`); `run_worker(settings, *, once: bool = False, stop: threading.Event|None = None) -> None` (calls `require_ffmpeg`, then `requeue_stale_jobs`, then loops claim → `run_job`, sleeping `worker_poll_s` when idle).
- Produces: `main(argv: list[str]|None = None) -> int` with subcommands `run --input FILE | --url URL [--src tr] [--tgt en] --confirm-consent [--audio-stream-index N]` (creates the job and runs it in-process; prints the output path; exit 0 on `COMPLETED`, 1 otherwise, 2 for usage errors), `worker [--once]`, `jobs list`, `jobs show ID`, `doctor [--remote]`, `api` (Uvicorn on `api_host:api_port`). `batch …` is added in Task 13.

- [ ] **Step 1: Write the failing tests** — `test_cli_run_produces_passthrough` (fixture → exit 0; printed path exists; two audio tracks); `test_cli_run_requires_consent` (exit 2, message mentions consent); `test_ec36_job_survives_client_disconnect` (job created via `create_job`, no client attached; `run_worker(once=True)` → `COMPLETED`; `jobs list` shows it); `test_worker_refuses_without_ffmpeg`.
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: worker and CLI`.

### Task 13: Remote batch export and import (§6.7)

**Files:**
- Create: `core/dubber/src/dubber/batch/{__init__.py,manifest.py,export.py,importer.py}`, `tests/mocks/echo_executor.py`, `tests/integration/test_batch_roundtrip.py`; Modify: `core/dubber/src/dubber/cli.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 6.
- Produces: `snapshot_hash(session, job_id: str, stage: Stage) -> str` (canonical hash of the job's languages, `config_snapshot`, `pause_after_translation`, and all `SpeakerOverride`/`SegmentOverride` rows ordered by `seq`); `export_batch(sf, settings, job_id, stage: Stage, inputs: list[str]) -> RemoteBatch` writing `batches/<batch_id>/request.json` (`schema_version`, `job_id`, `batch_id`, `stage`, `attempt` = next attempt number, `stage_version`, `input_hash`, `snapshot_hash`, `code_identity`, `config`, `inputs: [{name, rel_path: "inputs/<name>", bytes, sha256}]`), `input-manifest.json` and `input.zip`; `RemoteBatch.status = "EXPORTED"`; `record_remote_run(sf, job_id, batch_id, platform: str, run_id: str, version: int) -> None` (`status="SUBMITTED"`, `RemoteCopy` rows with `cleanup_status="pending"`).
- Produces: `class ImportRejected(Fatal)` with `code` in `{"batch_unknown","batch_cancelled","bundle_too_large","unsafe_entry","duplicate_entry","undeclared_entry","missing_entry","hash_mismatch","identity_mismatch","stale_snapshot","conflicting_reimport"}`; `ImportOutcome(status: Literal["imported","already_imported"], artifacts: list[str])`; `import_result(sf, settings, job_id, batch_id, result_zip: Path) -> ImportOutcome`. Checks, all before publishing anything: batch exists and is not `CANCELLED`/`SUPERSEDED`; zip size ≤ `batch_max_bytes`; entry names relative POSIX, no `..`, no absolute/backslash/NUL, no duplicates (also case-insensitive), no symlinks (`external_attr` S_IFLNK); total uncompressed ≤ `batch_max_uncompressed_bytes` and count ≤ `batch_max_entries`; `result-manifest.json` declares exactly every other entry with bytes and sha256 (verified while extracting to a staging dir); `result.json` echoes `job_id, batch_id, attempt, schema_version, input_hash, snapshot_hash, code_identity`; the current `snapshot_hash` still equals the exported one. Publish: move staged files into `runs/<stage>/<attempt>/out/`, then one transaction adds the `StageRun` (`SUCCEEDED`), `Artifact` rows and `RemoteBatch.status="IMPORTED"`, `result_manifest_sha256`, `imported_at`; on DB failure remove the published directory. Same `result_manifest_sha256` again → `already_imported`; a different one → `conflicting_reimport`.
- Produces (tests only): `echo_executor.make_result(batch_dir: Path, out_zip: Path, *, mutate: str|None = None) -> Path` (valid result echoing each input as `outputs/echo_<name>`; `mutate` produces each rejection case).
- CLI: `batch export --job ID --stage STAGE --input NAME…`, `batch remote-run --job ID --batch BID --platform kaggle --run-id … --version N`, `batch import --job ID --batch BID --result FILE.zip`, `batch status --job ID`.

- [ ] **Step 1: Write the failing tests** — `test_roundtrip_imports_and_registers_artifacts`; `test_reimport_is_idempotent`; and one test per rejection code, each asserting the code **and** that no `StageRun`/`Artifact` row and no `runs/` files were added: traversal/absolute/backslash entries, symlink entry, duplicate entry, undeclared and missing entries, size or hash mismatch, oversized bundle and decompression bomb, each echoed identity field, `test_rejects_stale_snapshot_after_local_edit` (insert a `SegmentOverride` after export), cancelled batch, conflicting re-import; `test_cli_batch_commands`.
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: remote batch export and import`.

### Task 14: HTTP API

**Files:**
- Create: `apps/api/src/voxshift_api/{app.py,schemas.py}`, `tests/integration/test_api.py`; Modify: `apps/api/pyproject.toml` (fastapi, uvicorn, python-multipart, dubber)

**Interfaces:**
- Consumes: `open_db`, `create_job`, `stream_to_file`, `validate_url`, `require_ffmpeg`, ORM models.
- Produces: `create_app(settings: Settings|None = None) -> FastAPI` (startup: `require_ffmpeg`, `open_db`). Routes (§13 subset): `POST /api/jobs` (multipart `file` **or** form `source_url`; form `source_language`, `target_language`, `consent_confirmed`, `pause_after_translation`, `audio_stream_index`; 201 new / 200 duplicate; 422 readable for missing consent, bad languages, `UrlRejected`; 413 over `max_upload_gb`); `GET /api/jobs`; `GET /api/jobs/{id}`; `GET /api/jobs/{id}/stages`; `GET /api/jobs/{id}/artifacts` (downloadable only); `GET /api/jobs/{id}/download`; `GET /api/jobs/{id}/download/{artifact_name}` (name lookup only; 404 otherwise); `POST /api/jobs/{id}/cancel`; `POST /api/jobs/{id}/retry` (failed/cancelled → `QUEUED`; reuse happens through `input_hash`); `GET /api/health`. Response models in `schemas.py`: `JobSummary(id, status, current_stage, progress, original_filename, created_at)`, `JobOut(JobSummary + source_language, target_language, error_type, error_message, warnings, pipeline: list[str])`, `StageRunOut(stage, attempt, status, started_at, finished_at, error_message)`, `ArtifactOut(name, kind, size)`. When `apps/frontend/dist` exists it is mounted at `/` (`html=True`) after the API routes. Downloads use `FileResponse` (Range supported).

- [ ] **Step 1: Write the failing tests** — `test_create_job_201_then_duplicate_200`; `test_consent_required_422`; `test_invalid_url_422_readable`; `test_upload_over_limit_413_leaves_no_partial` (Review Focus 1); `test_unicode_filename_preserved_not_used_as_path` (`Kudüs Fatihi 1. Bölüm.mp4`; Review Focus 2); `test_download_by_name_never_accepts_paths` (`../voxshift.db`, `%2e%2e%2fvoxshift.db`, `/etc/passwd` → 404); `test_download_supports_range` (header `Range: bytes=0-99` → 206, `Content-Range`, 100 bytes; Review Focus 3); `test_job_flows_to_completed_with_worker` (POST, `run_worker(once=True)`, GET shows `COMPLETED`, artifacts include the video); `test_cancel_and_retry`.
- [ ] **Step 2:** Run → FAIL.  **Step 3:** Implement.  **Step 4:** Run → PASS; ruff; mypy.
- [ ] **Step 5:** Commit `Phase 1: HTTP API`.

### Task 15: Minimal web UI

**Files:**
- Create: `apps/frontend/{package.json,vite.config.ts,tsconfig.json,index.html}`, `apps/frontend/src/{main.tsx,App.tsx,api.ts,stages.ts,styles.css}`, `apps/frontend/src/pages/{NewJob.tsx,JobList.tsx,JobPage.tsx}`, `apps/frontend/src/__tests__/{stages.test.tsx,newjob.test.tsx,jobpage.test.tsx}`

**Interfaces:**
- Consumes: Task 14 routes and response shapes.
- Produces: `api.ts` — types `JobSummary`, `JobOut`, `StageRunOut`, `ArtifactOut` mirroring `schemas.py`; `listJobs()`, `getJob(id)`, `getStages(id)`, `getArtifacts(id)`, `createJob(form: FormData)`, `cancelJob(id)`, `retryJob(id)`. `stages.ts` — `STAGES` (the 20 §8.0 names, in order) and `DEMO_PIPELINE` (the three Phase 1 stages). Hash routes `#/` (job list), `#/new`, `#/jobs/:id`; no router dependency. Vite dev server proxies `/api` to `http://127.0.0.1:8000`.
- Screens (§14 subset): New job — file input (primary) or URL, source/target language selects (default `tr`/`en`), consent checkbox, "pause after translation" toggle; submit disabled until consent is checked and a file or URL is given. Job list — status, current stage, progress; reachable after closing the browser. Job page — status, current stage, progress bar, all 20 stages listed with the three demo stages active and the rest shown as "not built yet", error message and warnings, `<video controls>` on `/api/jobs/{id}/download` when completed, downloads list. Polls every 2 s until the job is `COMPLETED`, `FAILED` or `CANCELLED` (§13).

- [ ] **Step 1: Write the failing tests** — `stages.test.tsx` (20 names in order; exactly three active); `newjob.test.tsx` (submit disabled without consent; enabled with consent and a file; sends `consent_confirmed=true`); `jobpage.test.tsx` (fake timers and mocked fetch: polls while `RUNNING`, stops once `COMPLETED`, then shows the player and downloads).
- [ ] **Step 2:** `npm --prefix apps/frontend install`, then `npm --prefix apps/frontend test -- --run` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `npm --prefix apps/frontend test -- --run` → PASS; `npm --prefix apps/frontend run build` (tsc + vite) → succeeds.
- [ ] **Step 5:** Commit `Phase 1: minimal web UI`.

### Task 16: Phase 1 acceptance on the real clip

**Files:**
- Create: `tests/integration/test_long_passthrough.py` (marker `long`), `README.md` (how to run); Modify: `docs/spikes.md`, `docs/superpowers/plans/2026-10-07-phase-0-completion.md` (status line)

- [ ] **Step 1: Write the test** — `test_passthrough_on_5_minute_clip` (`pytest.mark.long`; skips when `media/o1b-cTUM_ig_5m.mp4` is absent; CLI run → `COMPLETED`; output video codec h264 and duration equal to the source within 0.1 s; two audio tracks; H4 within 0.5 s).
- [ ] **Step 2:** Run the full gates: `uv run pytest -m "not models and not long"`, `uv run pytest -m long`, `uv run ruff check .`, `uv run mypy core/dubber/src apps/api/src`, `python3 -m unittest discover -s tests/spikes`, frontend test and build. All pass.
- [ ] **Step 3:** Manual run: `uv run dubber worker` and `uv run dubber api` in two terminals, open `http://127.0.0.1:8000`, upload `media/o1b-cTUM_ig_60m.mp4` with consent checked, watch the stages, play the result and switch tracks in a player that supports it (QuickTime/VLC). Record timings and the output size in `docs/spikes.md`.
- [ ] **Step 4:** Write `README.md` (prerequisites: FFmpeg, uv, Node; optional yt-dlp + Deno; the two run commands; where outputs live; the D-104 note that this is a personal demo with licence work deferred).
- [ ] **Step 5:** Commit `Phase 1: acceptance on the real clip, README`.
