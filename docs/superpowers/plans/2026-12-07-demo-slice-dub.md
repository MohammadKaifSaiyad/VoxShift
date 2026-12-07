# Demo Slice: Rough End-to-End English Dub Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A video uploaded in the browser comes out as an MP4 whose default track is a rough English dub. One private Kaggle run transcribes, translates and synthesizes; the Mac places, mixes and renders.

**Architecture:**
- The remote work is an ordinary engine stage, `GENERATING_TTS`. Its `run` exports the Phase 1 batch, creates a private Kaggle dataset (audio only), pushes a private script kernel, polls it, downloads and validates `result.zip`, and returns the files as `StageOutput`s. The engine's heartbeat, publish, artifact rows and input-hash reuse therefore all apply.
- The remote runner is its own package, `providers/kaggle_slice`. It never imports `dubber`, and its pure logic is stdlib-only and tested on the Mac.
- `FIT_AND_PLACE` and `MIXING_AUDIO` are local numpy/FFmpeg stages, and `RENDERING_VIDEO` puts the mix on track 0.

**Tech Stack:**
- Existing: Python 3.11, uv workspace, SQLAlchemy, FastAPI, React/Vite.
- New on the Mac: numpy, and the Kaggle CLI through `uvx`.
- On Kaggle only: faster-whisper, transformers with opus-mt, chatterbox-tts.

**Spec:** `docs/superpowers/specs/2026-12-05-demo-slice-dub-design.md` (the design). Also `docs/SPEC.md` §6.2, §6.4, §6.6, §6.7, §8.5, §9 and §10, read only where a task cites them, and `docs/DECISIONS.md` D-104 to D-108.

## Global Constraints

- Branch `demo-slice-dub` in the main checkout. The media in `media/` is git-ignored and must never be staged. Never touch `downloadVideo.py` or `scripts/download_video.py`.
- D-90: no ML on the Mac. `dubber` and `voxshift_api` never import torch, transformers, faster-whisper, chatterbox or ctranslate2. numpy is allowed.
- `providers/kaggle_slice` never imports `dubber`. `slice_core.py` is stdlib-only.
- D-106: only the `source_16k_mono` artifact is uploaded, never video and never `source_48k`. Datasets and kernels are private (`is_private: true`). Each remote copy is deleted after a successful import, or recorded as pending cleanup when the CLI cannot delete it.
- D-107: the GPU budget defaults to `kaggle_gpu_budget_hours = 10`. Refuse a submission that could exceed it, with a readable message.
- D-108:
  - The remote install is `uv pip install --exclude-newer <cutoff>`, with the cutoff at least 14 days before the run, plus pinned top-level versions and `setuptools<81`.
  - Models are pinned by Hugging Face revision.
  - No gated models and no secrets.
  - The Kaggle CLI version is pinned, and that release must be at least 14 days old.
- D-84: TTS uses Chatterbox's built-in default voice only, with no reference audio.
- CLAUDE.md rule 8: transcript and translation text are never logged or printed, in worker logs, Kaggle kernel stdout, `stderr.log`, API error messages or the CLI. Text lives only in artifact files and `Segment` rows.
- Engine contract (R17): a stage never flushes or commits `ctx.session` during `run`. Batch bookkeeping (`RemoteBatch`/`RemoteCopy`) uses its own short sessions from the engine's sessionmaker.
- Stage names are as SPEC §8.0. `PIPELINE_SLICE = (INGESTING, EXTRACTING_AUDIO, GENERATING_TTS, FIT_AND_PLACE, MIXING_AUDIO, RENDERING_VIDEO)`.
- File names follow §6.6, with `<h>` the first 12 hex characters of the stage input hash:
  - `transcription/transcription.<h>.json`
  - `translation/translations.<h>.json`
  - `tts/segment_<idx6>.<h>.wav`
  - `mix/dialogue.<h>.wav`
  - `mix/mixed.<h>.wav`
  - `output/report.<h>.json`
- Gates before every commit:
  - `uv run pytest -m "not models and not long"`
  - `uv run ruff check .`
  - `uv run mypy core/dubber/src apps/api/src`
  - `python3 -m unittest discover -s tests/spikes` (484 OK)
  - `npm --prefix apps/frontend test -- --run` when the frontend changes
- Tests never touch the network. `tests/conftest.py` already blocks DNS. The real Kaggle run happens only in Task 11.

## Review Focus

1. **A worker restart or a retried attempt while a Kaggle run is queued or running** must adopt the open batch and never push a second kernel. → Task 6 test.
2. **A network drop or a failed CLI call while polling or downloading** must be retried inside the wait loop and must not fail the job or resubmit. → Task 6 test.
3. **Transcript and translation text** must never appear in logs, kernel stdout, `stderr.log` or API errors. → Task 5 and Task 6 tests that scan output for known fixture sentences.
4. **A 60-minute job** must not hold the whole timeline in RAM. Fit and mix process the audio in chunks, and the result must equal unchunked processing. → Task 7 and Task 8 tests.
5. **A video with no dubbable speech** (music only, or every segment filtered) must still finish with a valid MP4: original audio on both tracks and the warning `no_speech_dubbed`. → Task 6, Task 7 and Task 8 tests.

---

## File Structure

```
core/dubber/src/dubber/
  config.py            + pipeline, kaggle_* and slice_* settings
  stages.py            + PIPELINE_SLICE, active_pipeline(settings)
  hashing.py           + code_identity_of(paths, version)
  engine/base.py       + optional StageImpl.code_identity() hook (doc)
  engine/runner.py     uses the hook; default stays hashing.code_identity()
  jobs.py              config_snapshot adds "pipeline"
  batch/manifest.py    BatchStatus.FAILED
  batch/export.py      export_batch(..., input_hash=, attempt=)
  batch/importer.py    validate_and_stage() split out; import_result unchanged behaviour
  remote/__init__.py, remote/kaggle.py     KaggleClient (CLI wrapper)
  stages_impl/remote_tts.py                GENERATING_TTS (remote batch stage)
  stages_impl/fit_place.py                 FIT_AND_PLACE
  stages_impl/mix.py                       MIXING_AUDIO
  stages_impl/render.py                    slice mode (track 0 = mixed)
  audio_np.py          numpy WAV read/write helpers (memmap, chunked)
  pipeline.py          build_stage_registry(settings)
  worker.py, cli.py    use active_pipeline(); doctor/batch status additions; run --again
providers/kaggle_slice/
  pyproject.toml (stdlib only, for tests), slice_core.py, run.py, package.py, pins.json
config/hallucination_blacklist.tr.txt
apps/api/src/voxshift_api/{app.py,schemas.py}   JobOut.remote, pipeline, retry accepts COMPLETED
apps/frontend/src/{api.ts,stages.ts,pages/JobPage.tsx}
tests/mocks/fake_kaggle.py, tests/slice_fixtures.py
tests/unit/..., tests/integration/..., tests/providers/test_slice_core.py, test_slice_run.py
```

---

### Task 1: Slice settings, pipeline selection and per-stage code identity

**Files:**
- Modify: `core/dubber/src/dubber/{config.py,stages.py,hashing.py,jobs.py,engine/base.py,engine/runner.py,worker.py,cli.py}`, `apps/api/src/voxshift_api/app.py` (pipeline only)
- Test: `tests/unit/test_config.py`, `tests/unit/test_engine.py`, `tests/unit/test_jobs.py`

**Interfaces:**
- **Produces, Settings fields** (env names are the upper-case field names):
  - `pipeline: Literal["slice","passthrough"] = "slice"`
  - `kaggle_cli: list[str] = ["uvx","--python","3.12","--from","kaggle==<PIN>","kaggle"]`. PIN is the newest kaggle release at least 14 days old; check it with `npm`-style registry dates or `uvx pip index`, and record it in the report.
  - `kaggle_username: str | None = None`
  - `kaggle_poll_s: float = 30.0`
  - `kaggle_gpu_budget_hours: float = 10.0`
  - `kaggle_timeout_floor_s: float = 1800`
  - `kaggle_timeout_per_audio_s: float = 3.0`
  - `kaggle_timeout_cap_s: float = 43200`
  - `slice_asr_model: str = "large-v3"`
  - `slice_asr_beam_size: int = 5`
  - `slice_mt_model: str = "Helsinki-NLP/opus-mt-tr-en"`
  - `slice_tts_cfg: float = 0.5`
  - `slice_tts_exaggeration: float = 0.5`
  - `slice_tts_seed: int = 1234`
  - `slice_tempo_cap: float = 1.25`
  - `slice_tempo_cap_short: float = 1.5`
  - `slice_short_line_s: float = 1.0`
  - `slice_slot_stretch: float = 1.25`
  - `slice_fade_s: float = 0.15`
  - `slice_duck_db: float = -14.0`
  - `slice_ramp_s: float = 0.05`
  - `slice_dub_gain_clamp_db: float = 12.0`
  - `slice_chunk_s: float = 60.0`
- **Produces:** `PIPELINE_SLICE` (as in Global Constraints); `active_pipeline(settings) -> tuple[Stage, ...]` (`slice` → `PIPELINE_SLICE`, `passthrough` → `PIPELINE_PHASE1`).
- **Produces:** `hashing.code_identity_of(paths: Sequence[Path], version: str) -> str`. Its input is the sorted relative names and bytes of the given files plus `version`, the same scheme as `code_identity()`.
- **Produces:** the engine reads `getattr(impl, "code_identity", None)`. When present, `impl.code_identity()` replaces `hashing.code_identity()` in that stage's `input_hash`. Document this in `StageImpl`'s docstring.
- **Produces:** `config_snapshot` gains `"pipeline": settings.pipeline`.
- **Produces:** the worker, `dubber run` and the API's `JobOut.pipeline` use `active_pipeline(settings)`.

- [ ] **Step 1: Write the failing tests.**
  - `test_slice_settings_defaults`: `pipeline == "slice"`, `kaggle_gpu_budget_hours == 10.0`, `slice_duck_db == -14.0`, `slice_tempo_cap == 1.25`.
  - `test_active_pipeline`: both modes.
  - `test_stage_code_identity_hook_replaces_package_identity`: a fake stage with `code_identity()` returning `"x"` gets the same input hash before and after `hashing.code_identity` is monkeypatched to change. A stage without the hook gets a new hash.
  - `test_config_snapshot_includes_pipeline`: a passthrough job and a slice job for the same file get different idempotency keys.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Pass the pipeline to `run_job` everywhere it is called: `worker.py:106`, `cli.py:160`, and `app.py`'s `JobOut.pipeline`.
- [ ] **Step 4:** Run → PASS. The existing Phase 1 tests must still pass. Where a test asserts Phase 1 output or pipeline, set `PIPELINE=passthrough` for it through the `settings` fixture or an explicit env, and list every test you changed in the report.
- [ ] **Step 5:** Gates. Commit `Slice: settings, pipeline selection, per-stage code identity`.

### Task 2: Batch export with the engine's identity; importer validate-and-stage split

**Files:**
- Modify: `core/dubber/src/dubber/batch/{manifest.py,export.py,importer.py}`
- Test: `tests/integration/test_batch_roundtrip.py`

**Interfaces:**
- **Produces:**
  - `BatchStatus.FAILED = "FAILED"`. `OPEN_STATUSES` is unchanged.
  - `export_batch(sf, settings, job_id, stage, inputs, *, stage_version=1, input_hash: str | None = None, attempt: int | None = None) -> RemoteBatch`. When given, these values replace the computed ones in `request.json`. Everything else is unchanged.
- **Produces:**
  - `@dataclass(frozen=True) class StagedOutput: name: str; kind: str; path: Path` (`path` is the extracted file).
  - `@dataclass(frozen=True) class StagedResult: outputs: list[StagedOutput]; manifest_sha256: str; result: dict[str, Any]`.
  - `validate_and_stage(settings: Settings, batch_dir: Path, result_zip: Path, staging_dir: Path) -> StagedResult`. It runs every bundle check `_import` runs (size, central directory, entries, manifest, hashes, identity echo against `batch_dir/request.json`, outputs under `outputs/`), extracts into `staging_dir`, writes nothing to the DB, and raises `ImportRejected(code)`. It does **not** check the DB snapshot; the caller does that.
  - `import_result` keeps its behaviour and calls `validate_and_stage` internally.

- [ ] **Step 1: Write the failing tests.**
  - `test_export_uses_given_identity`: `request.json["input_hash"] == "ab"*32` and `["attempt"] == 7` when passed.
  - `test_validate_and_stage_writes_no_rows`: an echo result validates; StageRun, Artifact and RemoteBatch counts are unchanged and staged files exist.
  - `test_validate_and_stage_rejects_like_import`: parametrize over three existing mutations (`traversal`, `hash_mismatch`, `identity_job_id`) and assert the same codes.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement by extracting from `_import` without duplicating logic. **Step 4:** All 58 existing batch tests and the new ones PASS.
- [ ] **Step 5:** Gates. Commit `Slice: export with engine identity; importer validate-and-stage split`.

### Task 3: Kaggle CLI wrapper and fake Kaggle

**Files:**
- Create: `core/dubber/src/dubber/remote/{__init__.py,kaggle.py}`, `tests/mocks/fake_kaggle.py`, `tests/unit/test_kaggle_client.py`
- Modify: `docs/spikes.md` (capability probe entry)

**Interfaces:**
- **Produces in `remote/kaggle.py`:**
  - `class KernelState(StrEnum)`: `QUEUED, RUNNING, COMPLETE, ERROR, CANCELLED, UNKNOWN`.
  - `class KaggleNotSetUp(Fatal)` with the message "Kaggle is not set up: <reason>. Run `dubber doctor`."
  - `class KaggleTransient(Retryable)`.
  - `@dataclass class KaggleCheck: cli_ok: bool; token_present: bool; username: str | None; detail: str`.
- **Produces, `class KaggleClient(settings: Settings)`**, where every call runs `settings.kaggle_cli + args` with a timeout:
  - `check() -> KaggleCheck`. The token counts as present when `~/.kaggle/access_token` or `~/.kaggle/kaggle.json` exists or `KAGGLE_API_TOKEN` is set; the code never reads the token's contents.
  - `username() -> str`: from the setting, else parsed from `kaggle config view`, else `KaggleNotSetUp`.
  - `create_dataset(folder: Path, slug: str, title: str) -> str`: returns `"user/slug"`. Write `dataset-metadata.json` with `"isPrivate": true`.
  - `delete_dataset(ref: str) -> bool`: False when the CLI has no delete command.
  - `push_kernel(folder: Path, timeout_s: int) -> str`: returns `"user/slug"`. Uses `--accelerator NvidiaTeslaT4 --timeout <s>`.
  - `status(ref: str) -> KernelState`.
  - `download_output(ref: str, dest: Path) -> None`.
  - `delete_kernel(ref: str) -> bool`.
  - `session_seconds(ref: str) -> float | None`: from the CLI if it reports it, else None.
- **Error mapping:**
  - CLI binary missing, or "401"/"403"/"unauthorized"/"credentials" in stderr → `KaggleNotSetUp`.
  - Timeouts, connection or DNS errors, or HTTP 5xx → `KaggleTransient`.
  - Anything else non-zero → `Fatal("Kaggle command failed: <subcommand>.")`.
  - Raw stdout and stderr go to a caller-supplied log path only.
- **Produces, `tests/mocks/fake_kaggle.py`:** an executable script, invoked as `[sys.executable, path]` in `kaggle_cli`, driven by `FAKE_KAGGLE_DIR` (state) and `FAKE_KAGGLE_MODE`:
  - Modes: `ok`, `queued_then_complete`, `error`, `flaky` (the first status call exits 1 with "Connection reset"), `no_delete` (delete commands are unknown).
  - It logs argv to `FAKE_KAGGLE_DIR/calls.jsonl`.
  - `kernels output` writes `result.zip` produced by `tests/slice_fixtures.make_slice_result(dataset_dir, out_zip, *, segments=…)`. Defined in Task 4, it builds a valid result from the dataset's `request.json` using sine WAVs made by FFmpeg.

- [ ] **Step 0 (probe):** Run `uvx --python 3.12 --from kaggle==<PIN> kaggle datasets --help` and `kaggle kernels --help` (network to PyPI is fine). Record in `docs/spikes.md` whether `datasets delete`, `kernels delete`, `kernels status`, `kernels output` and `config view` exist and what flags they take. Build the wrapper on what exists.
- [ ] **Step 1: Write the failing tests** (with the fake):
  - `test_status_maps_states`
  - `test_not_logged_in_is_not_set_up` (fake mode emits 401 → `KaggleNotSetUp`)
  - `test_transient_on_connection_reset`
  - `test_delete_returns_false_when_unsupported`
  - `test_dataset_metadata_is_private`
  - `test_token_never_read` (monkeypatch `Path.read_text` and `Path.read_bytes` for the token path to raise; `check()` still works)
  - `test_cli_output_goes_to_log_not_exception` (the error message excludes the fake's stderr text)
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Gates. Commit `Slice: Kaggle CLI wrapper and fake`.

### Task 4: Remote runner core (stdlib) and the slice result fixture

**Files:**
- Create: `providers/kaggle_slice/{pyproject.toml,slice_core.py}`, `config/hallucination_blacklist.tr.txt`, `tests/providers/test_slice_core.py`, `tests/slice_fixtures.py`
- Modify: root `pyproject.toml` (pytest testpaths already cover `tests/`; add `providers/kaggle_slice` to `pythonpath` for tests; ruff and mypy include `providers/kaggle_slice`)

**Interfaces:**
- **Produces, `slice_core.py` (stdlib only):**
  - `@dataclass class Seg: idx: int; start: float; end: float; text: str; no_speech_prob: float; avg_logprob: float; compression_ratio: float; flags: list[str]; skip_reason: str | None = None; tgt: str | None = None; tts_file: str | None = None; gen_dur: float | None = None`.
  - `turkish_casefold(s: str) -> str`: `İ→i`, `I→ı`, then `.lower()`, strip punctuation, collapse spaces.
  - `load_blacklist(text: str) -> set[str]`.
  - `filter_segments(segs: list[Seg], blacklist: set[str]) -> list[Seg]`. It sets `skip_reason="hallucination"` when `no_speech_prob > 0.6 and avg_logprob < -1.0`, or `compression_ratio > 2.4`, or the casefolded text is in the blacklist, or a 3-gram repeats 3 or more times.
  - `merge_segments(segs, *, max_gap=0.3, max_len=10.0, min_dur=0.6, min_words=2) -> list[Seg]`. It merges kept neighbours. Kept segments shorter than `min_dur` or with fewer than `min_words` words get `skip_reason="too_short"`. Indices are renumbered from 0.
  - `valid_translation(src: str, tgt: str) -> bool`. False when the target is empty, equal to the source after casefold, contains any of `çğıöşüÇĞİÖŞÜ`, starts with a bullet, or contains "translation:" / "here is".
  - `verify_inputs(dataset_dir: Path) -> tuple[dict, Path]`. It checks `input-manifest.json` sha256s against `input.zip` members and returns the request and the extracted 16 kHz WAV path. A mismatch raises `ValueError` with a fixed message.
  - `write_result(work: Path, request: dict, segs: list[Seg], report: dict, out_zip: Path) -> None`. It writes:
    - `outputs/transcription.json` and `outputs/translations.json`, containing segment text;
    - `outputs/tts/segment_<idx6>.wav`;
    - `outputs/report.json`, with no text: counts, timings, model ids and versions;
    - `result.json`, which echoes `IDENTITY_FIELDS` from `request` and lists `outputs: [{name, kind, rel_path}]` with names `transcription` (kind `transcript`), `translations` (`translations`), `tts_<idx6>` (`tts_segment`) and `report` (`report`);
    - `result-manifest.json`.
    It zips them with ZIP_STORED.
- **Produces, `tests/slice_fixtures.py`:** `make_slice_result(dataset_dir: Path, out_zip: Path, *, segments: list[tuple[float, float, str, str]] | None = None, tts_dur: float | None = None) -> Path`. Each tuple is (start, end, tr, en); there are three default segments, and FFmpeg-generated 24 kHz mono sine WAVs stand in for speech. It uses `slice_core.write_result`, so the fake and the real runner share one result writer.
- **Test-only constant:** `SECRET_SENTENCES = ("Bu cümle asla loglanmamalı.", "This sentence must never be logged.")`. It is used by the leak scans in Tasks 5, 6 and 11.

- [ ] **Step 1: Write the failing tests.**
  - `test_turkish_casefold` (`"İSTANBUL Işık"` → `"istanbul ışık"`)
  - `test_filter_flags_each_rule` (one case per rule, plus a clean segment kept)
  - `test_blacklist_matches_after_casefold`
  - `test_merge_and_too_short`
  - `test_valid_translation` (each rejection rule, plus one accept)
  - `test_verify_inputs_detects_tamper`
  - `test_write_result_imports_cleanly`: `make_slice_result` on a real `export_batch` folder, then `validate_and_stage` succeeds, with 1 transcription, 1 translations, 3 tts and 1 report output.
  - `test_report_has_no_text`: no `SECRET_SENTENCES` in `report.json`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. Seed the blacklist with common Whisper Turkish credit phrases, e.g. "altyazı m.k.", "abone olmayı unutmayın", "izlediğiniz için teşekkürler". **Step 4:** PASS. **Step 5:** Gates. Commit `Slice: remote runner core and result fixture`.

### Task 5: Remote runner entry point and packager

**Files:**
- Create: `providers/kaggle_slice/{run.py,package.py,pins.json}`, `tests/providers/test_slice_run.py`

**Interfaces:**
- **Produces, `pins.json`:**
  ```json
  {
    "exclude_newer": "<YYYY-MM-DD, >=14 days before today>",
    "packages": {"faster-whisper": "...", "transformers": "...", "sentencepiece": "...", "chatterbox-tts": "0.1.7", "setuptools": "<81"},
    "models": {"asr": {"repo": "Systran/faster-whisper-large-v3", "revision": "..."}, "mt": {"repo": "Helsinki-NLP/opus-mt-tr-en", "revision": "..."}, "tts": {"repo": "ResembleAI/chatterbox", "revision": "..."}}
  }
  ```
  Look up versions and commit SHAs from PyPI and Hugging Face metadata (no model download) and choose the newest that are at least 14 days old.
- **Produces, `run.py`:**
  - `@dataclass class Models: transcribe: Callable[[Path, dict], list[Seg]]; translate: Callable[[list[str], dict], list[str]]; synthesize: Callable[[str, Path, dict], float]`.
  - `def run(dataset_dir: Path, work: Path, out_zip: Path, models: Models, log: Callable[[str], None]) -> dict`. The steps are verify_inputs → transcribe → filter → merge → translate (validate; a failure gives `skip_reason="translation_failed"`) → synthesize (an exception gives `skip_reason="tts_failed"`) → write_result. It returns the report.
  - `def real_models(pins: dict, config: dict) -> Models`. Imports happen inside this function, and it runs only on Kaggle. Settings: faster-whisper with the pinned model, `device="cuda"`, `compute_type="float16"`, `language="tr"`, `beam_size` from config, `temperature=0.0`, `condition_on_previous_text=False`, `vad_filter=True`; MarianMT in batches of 16; `ChatterboxMultilingualTTS.from_pretrained(device="cuda")`, `generate(text, language_id="en", cfg_weight=cfg, exaggeration=exag)` with `torch.manual_seed(seed)`; trim silence to 0.1 s padding; write 24 kHz PCM16.
  - `def main() -> int`. Kaggle entry: `uv venv` plus `uv pip install --exclude-newer <pins> <packages>`, then re-exec inside the venv, find `/kaggle/input/*/request.json`, call `run`, and write `/kaggle/working/result.zip`. `log` prints only counts, durations, stage names and model ids.
- **Produces, `package.py`:**
  - `build_kernel(out_dir: Path, *, dataset_ref: str, kernel_slug: str, username: str, config: dict) -> Path`. It writes `out_dir/run_slice.py`, a single file embedding `slice_core.py`, `run.py`, `pins.json`, the blacklist and `config`, plus `kernel-metadata.json` with `"is_private": true`, `"enable_gpu": true`, `"enable_internet": true`, `"dataset_sources": [dataset_ref]`, `"kernel_type": "script"` and `"language": "python"`.
  - `runner_code_identity() -> str`: `code_identity_of` over `slice_core.py`, `run.py`, `pins.json` and the blacklist.

- [ ] **Step 1: Write the failing tests** (fake `Models`, no ML):
  - `test_run_with_fake_models_produces_valid_result`: the result goes through `validate_and_stage` from Task 2.
  - `test_translation_failure_and_tts_failure_are_kept_original`.
  - `test_no_text_in_log`: the fake ASR returns `SECRET_SENTENCES[0]` and the fake MT returns `SECRET_SENTENCES[1]`; neither appears in the captured `log` lines.
  - `test_all_filtered_yields_empty_dub`: the result has 0 tts outputs and `report["dubbed"] == 0`.
  - `test_kernel_bundle_is_private_and_self_contained`: the metadata flags are as above; `run_slice.py` compiles (`compile()`); it contains no `import dubber`; its size is under 1 MB.
  - `test_runner_identity_changes_with_core`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Gates. Commit `Slice: remote runner and kernel packager`.

### Task 6: GENERATING_TTS remote batch stage

**Files:**
- Create: `core/dubber/src/dubber/stages_impl/remote_tts.py`, `tests/integration/test_remote_tts.py`
- Modify: `core/dubber/src/dubber/engine/{base.py,runner.py}` (the `stage_input_hash` helper and the optional `after_success` hook), `tests/unit/test_engine.py`

**Interfaces:**
- **Consumes:** Tasks 1–5.
- **Produces:** `RemoteTtsStage` with `stage = GENERATING_TTS`, `version = 1`, and `config_keys` = the `slice_asr_*`, `slice_mt_model` and `slice_tts_*` settings. Its `inputs` is `{"source_16k_mono": sha}`; its `db_state` is `{source_language, target_language}`; its `code_identity()` returns `code_identity_of([remote_tts.py]) + runner_code_identity()` combined; and it has an `estimate_bytes` hook (audio duration × 48,000 B/s).
- **Algorithm in `run(ctx)`:**
  1. Compute `ih` with the engine's formula (expose `runner.stage_input_hash(impl, ctx) -> str` from the engine for this).
  2. **Adopt:** in a short session, find a RemoteBatch of this job whose `request.json` has stage `GENERATING_TTS` and `input_hash == ih`, with status EXPORTED or SUBMITTED. If one exists, reuse it.
  3. **Otherwise export:**
     - Check the budget: `used + timeout ≤ budget`. Used time is the sum of session seconds of FINISHED or IMPORTED batches, plus the timeout of each SUBMITTED batch. If the check fails, raise `Fatal("Kaggle GPU budget (<b> h, D-107) would be exceeded: <used> h used. Ask the owner before raising KAGGLE_GPU_BUDGET_HOURS.")`.
     - `export_batch(..., input_hash=ih, attempt=ctx.attempt)`, with inputs `["source_16k_mono"]` only.
     - `create_dataset(batch_dir, slug=f"voxshift-{batch_id[:12]}")`.
     - `build_kernel` into `batch_dir/kernel/`.
     - `push_kernel(timeout = min(cap, floor + per_audio × duration))`.
     - Record `record_remote_run(platform="kaggle", run_id=kernel_ref, version=…)`, plus a RemoteCopy row of kind `input_dataset` for the dataset.
     - Store the dataset ref in `setup_metrics`.
  4. **Wait:**
     - Every `kaggle_poll_s`, read `status`. On `KaggleTransient`, back off (30, 60, 120, … up to 300 s) and keep waiting. Only stop after 24 h without a successful status.
     - Each loop, read the job status in a short session. If it is not RUNNING, mark the batch CANCELLED and raise `Fatal("Cancelled while waiting for Kaggle.")`. The engine already treats a non-RUNNING job correctly.
     - Store `queue_metrics = {"kernel_state": state, "updated_at": iso}` so the API can show it.
     - ERROR → batch FAILED, download the log output into `stderr.log` if available, and raise `Fatal("The Kaggle run failed; see <stderr.log>.")`.
  5. **Fetch:**
     - `download_output` into `ctx.tmp_dir/"remote"` (transient errors are retried as in step 4).
     - `validate_and_stage(settings, batch_dir, result_zip, ctx.tmp_dir/"staged")`.
     - Check the current snapshot hash against `request.json` in a short session; a mismatch gives batch SUPERSEDED and `Fatal`.
  6. **Outputs:** `transcription` → `transcription/transcription.{h}.json`; `translations` → `translation/translations.{h}.json`; each `tts_<idx6>` → `tts/segment_<idx6>.{h}.wav` (kind `tts_segment`); `report` → `output/report.{h}.json` (kind `report`).
  7. **Segments:**
     - Buffered `ctx.session` deletes of the job's existing `Segment` rows, then adds from `translations.json`: `idx`, `src_start`, `src_end`, `src_text`, `tgt_text`, `dub_status` (`SYNTHESIZED` or `KEPT_ORIGINAL` + `skip_reason`), `tts_path` (the final rel path), `gen_dur`, and `flags`.
     - If nothing was dubbed, add the warning `no_speech_dubbed`.
     - Never flush.
  8. **After success (engine commit), cleanup:**
     - Register a post-commit callback, or do the cleanup at the start of the next stage's run.
     - Decide: add an optional engine hook `after_success(ctx) -> None`, called after the success commit with a fresh short session. Errors in it are logged by type only and never fail the job.
     - The hook deletes the kernel and dataset. RemoteCopy rows become `DELETED`, or stay `PENDING` with `retention_note` holding the Kaggle URL. The batch becomes `IMPORTED` with `imported_at`, `result_manifest_sha256` and `stage_run_id`.
     - Session seconds go into `transfer_metrics["session_s"]`.

- [ ] **Step 1: Write the failing tests** (fake Kaggle; `KAGGLE_CLI` points at the fake; `kaggle_poll_s=0.01`):
  - `test_remote_stage_success_imports_segments_and_cleans_up`: COMPLETED pipeline up to `GENERATING_TTS`. There are 3 SYNTHESIZED segments; artifacts exist under §6.6 names; `calls.jsonl` has exactly one `kernels push`, one `datasets delete` and one `kernels delete`; batch IMPORTED.
  - `test_only_16k_audio_uploaded` (D-106): the dataset folder contains only `request.json`, `input-manifest.json` and `input.zip`, and `input.zip` holds only `inputs/source_16k_mono`.
  - `test_adopts_open_batch_after_restart` (Review Focus 1): the first worker is stopped mid-wait (`abandon_job`); `run_worker(once=True)` afterwards finishes with **one** `kernels push` in total.
  - `test_transient_errors_do_not_fail_or_resubmit` (Review Focus 2): fake mode `flaky`, then COMPLETED with one push.
  - `test_kernel_error_fails_job_readably`: batch FAILED, the job's `error_message` mentions the log, and a later retry pushes again.
  - `test_cancel_while_waiting`.
  - `test_budget_refuses_submission`: with `kaggle_gpu_budget_hours=0.0001`, the job fails with the D-107 message and no push.
  - `test_rerun_after_local_code_change_reuses_remote`: monkeypatch `hashing.code_identity` after the first COMPLETED run; Retry gives a `GENERATING_TTS` StageRun REUSED and no second push.
  - `test_no_delete_support_leaves_pending_cleanup`: fake mode `no_delete`, RemoteCopy PENDING with URLs.
  - `test_no_text_in_worker_logs` (Review Focus 3): fixture segments use `SECRET_SENTENCES`; `caplog`, `stderr.log` and the API error fields contain neither sentence.
  - `test_no_speech_dubbed_warning` (Review Focus 5).
- [ ] **Step 2:** FAIL. **Step 3:** Implement, including the engine's `stage_input_hash` and `after_success` hooks with unit tests in `tests/unit/test_engine.py`. **Step 4:** PASS. **Step 5:** Gates. Commit `Slice: GENERATING_TTS remote batch stage`.

### Task 7: FIT_AND_PLACE (numpy)

**Files:**
- Create: `core/dubber/src/dubber/audio_np.py`, `core/dubber/src/dubber/stages_impl/fit_place.py`, `tests/unit/test_fit_place.py`
- Modify: `core/dubber/pyproject.toml` (add numpy, a release at least 14 days old)

**Interfaces:**
- **Produces, `audio_np.py`:**
  - `read_wav_f32(path: Path, sr: int, settings: Settings) -> np.ndarray`: FFmpeg (`settings.ffmpeg_bin`) decodes to raw f32 mono at `sr`; for short clips only.
  - `open_wav_memmap(path: Path, frames: int, channels: int, sr: int) -> np.memmap`: writes a float32 WAV header and returns a writable memmap of the data region.
  - `wav_frames(path) -> tuple[int, int, int]`: frames, channels, sr.
- **Produces:**
  - `@dataclass class Placement: idx: int; start: float; tempo: float; out_dur: float; truncated: bool`.
  - `plan_fit(segs: list[tuple[int, float, float, float]], audio_dur: float, s: Settings) -> list[Placement]`. Each tuple is (idx, start, end, clip_dur). The rule:
    - `available = min(next_start − start, slot_stretch × (end − start))`, with `next_start` the next segment's start, or `audio_dur` for the last.
    - `ratio = clip_dur / available`.
    - `ratio ≤ 1` → tempo 1.
    - Otherwise `cap = tempo_cap_short if (end − start) < short_line_s else tempo_cap`, and `tempo = min(ratio, cap)`.
    - `out_dur = clip_dur / tempo`. If `out_dur > available`, set `truncated=True` and `out_dur = available`.
- **Produces:** `FitPlaceStage` (`FIT_AND_PLACE`, `version=1`, `config_keys` = `slice_tempo_cap*`, `slice_short_line_s`, `slice_slot_stretch`, `slice_fade_s`). Its inputs are the `tts_*` artifacts plus `source_48k`, and its `db_state` is the SYNTHESIZED segments' (idx, start, end, gen_dur). For each placement it runs FFmpeg with `atempo` when the tempo is above 1, resampled to 48 kHz mono f32, plus a `slice_fade_s` fade-out when truncated. The clip is added into a memmap timeline the length of `source_48k`, written in chunks of `slice_chunk_s`. The output is `dialogue` → `mix/dialogue.{h}.wav` (kind `mix`). Metric rows record `placed`, `tempo_gt_1_10` and `truncated`, and there is a warning "N lines sped up, M truncated" when either is above 0.

- [ ] **Step 1: Write the failing tests.**
  - `test_plan_fit_cases`, as exact numbers:
    - clip 2.0 s, slot 3.0 s → tempo 1, not truncated;
    - clip 3.5 s, span 3.0 s, next segment far away → available 3.75 s, tempo 1;
    - clip 4.5 s, span 3.0 s, next start +3.0 s → available 3.0 s, tempo 1.25, out 3.6 s → truncated to 3.0 s;
    - short span 0.8 s, clip 1.1 s, next start +0.8 s → cap 1.5, tempo 1.375, out 0.8 s, not truncated.
  - `test_dialogue_length_equals_source`.
  - `test_clip_lands_at_start`: the sine onset in `dialogue.wav` is within 10 ms of `start`.
  - `test_chunked_equals_unchunked` (Review Focus 4): `slice_chunk_s=0.5` versus 60 gives identical arrays.
  - `test_no_segments_writes_silence` (Review Focus 5).
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Gates. Commit `Slice: FIT_AND_PLACE`.

### Task 8: MIXING_AUDIO (numpy)

**Files:**
- Create: `core/dubber/src/dubber/stages_impl/mix.py`, `tests/unit/test_mix.py`

**Interfaces:**
- **Produces:**
  - `duck_envelope(n_frames: int, sr: int, spans: list[tuple[float, float]], duck_db: float, ramp_s: float) -> np.ndarray`. The value is 1.0 outside the spans and `10**(duck_db/20)` inside, with linear ramps of `ramp_s` at each edge inside the span. It is computed per chunk by an equivalent function, `duck_envelope_chunk(start_frame, n, …)`.
  - `MixStage` (`MIXING_AUDIO`, `version=1`, `config_keys` = `slice_duck_db`, `slice_ramp_s`, `slice_dub_gain_clamp_db`). Its inputs are `source_48k` and `dialogue`.
  - Gain: `g` = original RMS over the spans ÷ dialogue RMS over the spans, in dB, clamped to ±clamp. With no spans or a silent dialogue, `g` is 0 dB.
  - Output: `mixed = source × env + dialogue × g` on both channels, processed in chunks, giving `mixed` → `mix/mixed.{h}.wav` (kind `mix`, stereo 48 kHz f32). Metric `dub_gain_db`.

- [ ] **Step 1: Write the failing tests.**
  - `test_envelope_levels`: −14.0 ± 0.1 dB at mid-span; 1.0 outside; a monotonic ramp of 50 ms.
  - `test_mix_ducks_only_under_spans`: the original tone's RMS inside a span is 14 ± 0.5 dB down, and unchanged outside.
  - `test_gain_clamped`: a dialogue at −60 dBFS against a −20 dBFS original gives a +12 dB gain.
  - `test_chunked_equals_unchunked` (Review Focus 4).
  - `test_no_spans_is_original` (Review Focus 5).
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Gates. Commit `Slice: MIXING_AUDIO`.

### Task 9: Slice render and the stage registry

**Files:**
- Modify: `core/dubber/src/dubber/stages_impl/render.py`, `core/dubber/src/dubber/pipeline.py`
- Test: `tests/integration/test_render_passthrough.py` (keep it passthrough), new `tests/integration/test_slice_pipeline.py`

**Interfaces:**
- **Produces:** `build_stage_registry(settings: Settings) -> dict[Stage, StageImpl]`, covering all six slice stages in slice mode and the three Phase 1 stages in passthrough mode. Update the callers in `worker.py` and `cli.py`.
- **Produces:** in slice mode, `RenderStage` takes the `mixed` artifact as track 0 input instead of `source_48k`.
  - Audio filter: `loudnorm=I=-16:TP=-1.5:LRA=11`, then aac at 192k.
  - Track 0: `language=<tgt>`, title "English (rough dub)" (also as `handler_name`), default disposition.
  - Track 1: unchanged.
  - Comment: "Rough English dub (demo slice, D-105)".
  - Its inputs, `config_keys` and output name `dubbed` are unchanged otherwise. Add `pipeline` to `config_keys` so a mode switch re-renders.

- [ ] **Step 1: Write the failing tests.**
  - `test_slice_job_end_to_end_with_fake_kaggle`: a 10 s fixture with the fake Kaggle (three sine "speech" segments) runs through `run_worker(once=True)` to COMPLETED. The output has 2 audio tracks; track 0 is titled "English (rough dub)" and is default; track 0 RMS inside the segments is above track 1 RMS inside the segments (the dub is audible over the ducked original).
  - `test_passthrough_mode_unchanged`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Gates. Commit `Slice: render the dub and register slice stages`.

### Task 10: API, CLI and UI for the slice

**Files:**
- Modify: `apps/api/src/voxshift_api/{app.py,schemas.py}`, `core/dubber/src/dubber/cli.py`, `core/dubber/src/dubber/doctor.py`, `apps/frontend/src/{api.ts,stages.ts,pages/JobPage.tsx}`
- Test: `tests/integration/test_api.py`, `tests/integration/test_cli_run.py`, `apps/frontend/src/__tests__/*`

**Interfaces:**
- **Produces, `schemas.RemoteOut`:** `batch_id: str; status: str; kernel_state: str | None; submitted_at; remote_finished_at; queued_or_running_s: float | None; session_s: float | None; cleanup_pending: list[str]` (the Kaggle URLs).
- **Produces, `JobOut`:** `JobOut.remote: RemoteOut | None` (the latest batch); `JobOut.pipeline` is the active pipeline.
- **Produces, retry:** `POST /api/jobs/{id}/retry` also accepts COMPLETED (the same conditional reset). The CLI gains `dubber run … --again` (a COMPLETED duplicate is requeued and run) and `dubber jobs rerun ID`.
- **Produces, doctor:**
  - Optional checks, which never print the token: `kaggle cli`, `kaggle token present`, `kaggle username`, and `gpu budget left` (e.g. "9.2 of 10 h left").
  - In slice mode, the Kaggle checks become required.
- **Produces, `dubber batch status`:** it also prints GPU hours used out of the budget, and pending cleanup URLs.
- **Produces, UI:**
  - The stage list uses `job.pipeline` as the active set. `TRANSCRIBING` and `TRANSLATING` show "inside the remote batch".
  - A line on the job page: "Kaggle: queued 12 min" / "running 4 min" / "fetching results" / "cleanup pending: delete <links>".
  - The note: "Rough English dub: one built-in voice, simple timing; quality improves in later steps." (passthrough mode keeps the Phase 1 note).
  - A "Run again" button for COMPLETED jobs, which calls retry.
  - `STAGES` is unchanged. `DEMO_PIPELINE` is removed in favour of `job.pipeline`.

- [ ] **Step 1: Write the failing tests.**
  - API: `test_job_out_includes_remote_state` (fake Kaggle), `test_retry_accepts_completed`.
  - CLI: `test_run_again_requeues_completed`, `test_doctor_kaggle_checks_never_print_token`.
  - Frontend:
    - the remote line renders for each state;
    - the "Run again" button appears only when COMPLETED and calls retry;
    - the slice stages are active, with "inside the remote batch" on `TRANSCRIBING` and `TRANSLATING`;
    - the stage test asserts against `job.pipeline` from a mocked response.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS, including `npm --prefix apps/frontend run build`. **Step 5:** Gates. Commit `Slice: API, CLI and UI`.

### Task 11: Real Kaggle run on the 5-minute clip, then the 60-minute chunk

**Files:**
- Create: `tests/integration/test_long_slice.py` (marker `long`, fake Kaggle, real 5-minute clip)
- Modify: `docs/spikes.md`, `README.md`

- [ ] **Step 1:** `test_slice_on_5_minute_clip_with_fake_kaggle` (`long`). It skips without the clip. Through the CLI it reaches COMPLETED; output duration is within 0.1 s of the source; track 0 is "English (rough dub)".
- [ ] **Step 2:** Run all gates, including `uv run pytest -m long`.
- [ ] **Step 3 (real Kaggle, D-107 budget):**
  - Set `KAGGLE_USERNAME` if `dubber doctor` asks for it; it is the owner's Kaggle username, so stop and ask the owner if it is unknown.
  - Run `uv run dubber doctor`, then `uv run dubber run --input media/o1b-cTUM_ig_5m.mp4 --confirm-consent`, or upload through the API.
  - Record in `docs/spikes.md`: queue wait; setup and install time; per-step remote times (ASR, MT, TTS); session seconds; download and import time; segment counts (dubbed, kept-original by reason); fit counts; total wall time; GPU hours used out of 10. Include no transcript text.
  - If the run fails: fix within the task. Each fix keeps the Task 5 tests passing and adds a regression test. Report every Kaggle run and its GPU time. Stop and report BLOCKED after 3 failed real runs.
- [ ] **Step 4:** If the 5-minute dub is COMPLETED, run the 60-minute chunk once, but only if the budget left exceeds the projected time (from the 5-minute numbers) plus 1 h. Record the same numbers.
- [ ] **Step 5:**
  - README: how to set up Kaggle (`uvx` CLI, token in `~/.kaggle`, `KAGGLE_USERNAME`), slice versus passthrough mode, the GPU budget, and what "rough dub" means.
  - Commit `Slice: acceptance on the real clip (Kaggle), README`.
