# Demo slice: rough end-to-end English dub (D-105) — design

Date: 2026-12-05. Branch: `demo-slice-dub` (from the merged Phase 1, `a047be3`).
Decisions: D-104 (personal demo, licence work deferred), **D-105** (thin end-to-end slice first), **D-106** (this episode's audio only, private Kaggle copies deleted after import), **D-107** (standing approval for private Kaggle runs up to 10 GPU-hours), **D-108** (plain pinned remote install; SPEC §4.4 exclusions, Triton and the environment audit waived for these private runs).

## 1. Intent

The owner wants to hear the demo work: a Turkish video in, an MP4 with an English voice out. Phase 1 already produces a pass-through MP4 with two tracks. This slice adds the shortest path to real English speech. Each stage is deliberately simple and is replaced by the SPEC's full version in later steps (separation, diarization, per-speaker voices, better fitting and mixing, validation).

**Success:** the 5-minute clip `media/o1b-cTUM_ig_5m.mp4`, uploaded in the browser, produces an MP4 whose default track is understandable English speech roughly in sync with the speakers, with the original Turkish on track 2. The same then works for the 60-minute chunk.

## 2. Goals, non-goals, anti-goals

**Goals**
- One private Kaggle run per job transcribes, translates and synthesizes. The Mac exports, submits, waits, downloads, validates and imports, without the owner touching Kaggle.
- The Mac places the English clips on the timeline, mixes them over the ducked original and renders the MP4.
- Remote results are reused when the inputs haven't changed, so re-running a job does not spend GPU time again.
- The UI shows where a job is, including while it waits for Kaggle.

**Non-goals (later steps, SPEC Phases 2–8):** Demucs separation, VAD stems, word alignment, diarization and speakers, cast review, per-speaker or gendered voices, TranslateGemma and LLM rewrite rounds, translation review, the drift gate, the full §9 fitting and §10 mix, `VALIDATING`, checkpoint resume across Kaggle sessions.

**Anti-goals**
- Any ML on the Mac (D-90).
- Uploading video, or anything other than this episode's audio (D-106).
- Cloning a real voice (D-84).
- Logging transcript or translation text (CLAUDE.md rule 8).
- Kaggle credentials in bundles or logs.
- Exceeding 10 GPU-hours without asking (D-107).

## 3. Approaches

1. **SPEC order (A):** finish Phase 2 analysis, then Phases 3–8. Rejected by the owner (D-105): no English audio for a long time.
2. **Thin slice (B, chosen):** one remote batch does ASR → translation → TTS, followed by simple local fit, mix and render.

Within B, how the remote batch joins the stage engine:

- **B1. Remote stage as an ordinary `StageImpl` (chosen).** Its `run` exports the batch, submits it, polls, downloads and validates, then hands the files to the engine as `StageOutput`s. The engine keeps its heartbeat, StageRun, publish, artifact rows and input-hash reuse. Batch bookkeeping (RemoteBatch and RemoteCopy rows) uses its own short sessions, which R17 allows; `ctx.session` is never flushed during `run`.
- B2. A separate asynchronous remote path outside the engine. Rejected: it duplicates leases, StageRun and publish, and it loses reuse.
- B3. Manual hand-off (the owner pushes notebooks). Rejected: the goal is "upload in the browser, get a dub".

## 4. Design

### 4.1 Pipeline
`PIPELINE_SLICE = INGESTING, EXTRACTING_AUDIO, GENERATING_TTS, FIT_AND_PLACE, MIXING_AUDIO, RENDERING_VIDEO`.

A setting `pipeline: "slice" | "passthrough"` selects it. The default is `slice`; `passthrough` keeps the Phase 1 behaviour for offline use and existing tests.

The remote batch is registered as **`GENERATING_TTS`** and also performs transcription and translation. The UI shows `TRANSCRIBING` and `TRANSLATING` as "inside the remote batch (demo slice)". The other canonical stages show "not built yet". They are split into their own stages when deepened.

### 4.2 `GENERATING_TTS` — remote batch (Mac side)

- **Inputs:** the `source_16k_mono` artifact only (D-106: audio only, no video, not the 48 kHz master).
- **`config_keys`:** ASR, translation and TTS settings (model ids and revisions, beam size, voice, cfg, exaggeration, temperature, tempo caps used remotely), plus the runner's code identity.
- **`db_state`:** source and target language.
- **Code identity (my call, SPEC §6.4 "provider/executor source identities"):**
  - `StageImpl` gains an optional per-stage code identity.
  - The remote stage hashes only the runner package (`providers/kaggle_slice/`) and its own Mac module.
  - A fix to fit, mix, render, API or UI code therefore keeps the remote result, and no GPU time is spent again. Local stages keep the whole-package identity, since they re-run in seconds.
- **Export:**
  - Reuse `batch.export_batch`, extended to accept the engine's `input_hash`, so local and remote use the **same** formula. This resolves Q-55(1) for remote stages.
  - The batch folder is the dataset payload: `request.json`, `input-manifest.json`, `input.zip`.
- **One remote run per input (my call, SPEC §6.7 item 4 "restarts must not create duplicate runs"):**
  - When the stage starts, it first looks for an open batch of this job and stage with the same `input_hash`: EXPORTED, SUBMITTED, or finished but not imported.
  - If one exists, it adopts it: it skips export and submit, and resumes waiting or fetching.
  - A batch is matched on batch id plus `input_hash`. The batch keeps the attempt number it was exported with, and the importer compares the result against that batch's own `request.json`. The engine attempt that adopts the batch may differ.
  - Temporary CLI or network errors while waiting or fetching are retried inside the wait loop with back-off. They never cause a fresh submission.
  - Only a kernel that ended in error, or a rejected result, closes the batch (FAILED). A later attempt then submits a fresh one.
- **Submit (new `dubber/remote/kaggle.py`, a thin wrapper over the Kaggle CLI run through `uvx` with a pinned version at least 14 days old; credentials from `~/.kaggle/access_token`, never read or printed by our code):**
  1. Create a private dataset from the batch folder.
  2. Render kernel metadata: private, GPU T4, internet on, that dataset as its source, and a script kernel built by packaging the runner (4.3).
  3. `kernels push --accelerator NvidiaTeslaT4 --timeout <seconds>`, where the timeout is computed from audio duration with a cap.
  4. Record `RemoteBatch` (SUBMITTED, run id and version) and `RemoteCopy` rows (dataset, notebook, output version).
- **Wait:**
  - Poll `kernels status` every `kaggle_poll_s` (default 30 s) while the engine heartbeat keeps the lease.
  - Each poll checks job cancel. On cancel: stop waiting, mark the batch CANCELLED, and keep the remote copies for cleanup.
  - The kernel states shown to the UI are `queued`, `running` and `complete`/`error`, stored on `RemoteBatch.status` plus a small metrics JSON.
- **Fetch and validate:**
  - `kernels output` into the attempt folder.
  - Validate `result.zip` with the Phase 1 importer's checks (size, entries, manifest, hashes, identity echo, snapshot).
  - This needs the importer split into **validate-and-stage** (no DB writes; reused here) and **publish** (`batch import` CLI path). The engine then publishes the staged files.
- **Outputs (§6.6 names, `<h>` = stage hash):**
  - `transcription/transcription.<h>.json` (segments: idx, start, end, Turkish text, ASR scores, flags)
  - `translation/translations.<h>.json`
  - `tts/segment_<idx6>.<h>.wav` (24 kHz mono, one per dubbed segment)
  - `output/report.<h>.json` holds no text: counts, timings, model ids and Kaggle session seconds.
- **DB:** buffered `Segment` rows (`src_start`, `src_end`, `src_text`, `tgt_text`, `tts_path`, `gen_dur`, `dub_status` SYNTHESIZED or KEPT_ORIGINAL with `skip_reason`, flags). The job's previous Segment rows are replaced in the same commit.
- **Cleanup (D-106):**
  - After a successful publish, delete the kernel and the dataset if the CLI supports it, and mark the RemoteCopy rows deleted.
  - If the CLI can't delete, leave them `PENDING`, show "delete these Kaggle items" with their URLs in `dubber batch status` and on the job page, and record the gap in `docs/spikes.md`.
  - The builder verifies the CLI's real capabilities first.
- **Budget (D-107):**
  - Read each run's session seconds (from the result's runner timing, or the CLI if it reports it) into `RemoteBatch` metrics.
  - Before submitting, if completed runs plus this run's timeout would exceed `kaggle_gpu_budget_hours` (default 10), fail the stage with a readable message asking the owner.
- **Errors:**
  - Kaggle CLI missing or not logged in → Fatal "Kaggle is not set up: …" (`dubber doctor` also checks this).
  - Kernel error → Fatal, with the remote log saved to `stderr.log` (scrubbed of text by construction, see 4.3).
  - Network or temporary CLI failures → Retryable.

### 4.3 Remote runner (`providers/kaggle_slice/`)

The runner is a provider package of its own (SPEC §18.3). It never imports `dubber`.

- `slice_core.py`: stdlib-only pure logic, fully unit-tested on the Mac without ML. It covers:
  - manifest checks;
  - segment filtering and merging;
  - Turkish-aware blacklist casefolding;
  - translation output validation;
  - result manifest writing.
- `run.py`: the Kaggle entry point. It installs the environment, loads the models and calls `slice_core`.
- A packager embeds both into one script kernel, as `package_run.py` did in the Phase 0 spikes.

**Environment (D-108):** `uv venv` plus `uv pip install --exclude-newer <cutoff 14 days back>` of pinned top-level versions (faster-whisper, transformers plus sentencepiece for opus-mt, chatterbox-tts), with `setuptools<81`. This is a plain pinned install, not the D-95–D-98 audited offline runtime. Packages Chatterbox or Torch pull in (`pykakasi`, `gradio`, `spacy-pkuseg`, Triton) are allowed for these private runs. Models are pinned by Hugging Face revision; none are gated, and no secrets are needed.

**Steps:**
1. **Verify inputs:** check the input manifest hashes and load the 16 kHz WAV.
2. **ASR:** faster-whisper `large-v3`, fp16, `language="tr"`, `beam_size=5`, `temperature=0.0` only, `condition_on_previous_text=False`, `vad_filter=True`.
3. **Filters** (edge case 18 subset): skip `no_speech_prob > 0.6` together with `avg_logprob < −1.0`; skip `compression_ratio > 2.4`; skip repeated n-grams; skip blacklist phrases (`config/hallucination_blacklist.tr.txt`, Turkish casefold `İ→i`, `I→ı`). Skipped segments become KEPT_ORIGINAL with a reason.
4. **Merge** adjacent segments with a gap under 0.3 s up to 10 s, and mark segments under 0.6 s or under 2 words as skipped. Chatterbox fails on very short text.
5. **Translate:** `Helsinki-NLP/opus-mt-tr-en`, in batches. Validate the output: reject output that is empty, identical to the source, or contains Turkish letters (ç ğ ı ö ş ü İ). A rejected segment becomes KEPT_ORIGINAL `translation_failed`.
6. **TTS:** Chatterbox Multilingual (as in S3d, `chatterbox-tts` 0.1.7, `ChatterboxMultilingualTTS`), built-in default voice, `language_id="en"`, cfg 0.5, exaggeration 0.5, a fixed seed. Trim silence with 0.1 s padding. A failed segment becomes KEPT_ORIGINAL `tts_failed`. The Perth watermark is left as is.
7. **Write results:** `result.json` (identity echo plus `outputs`), `result-manifest.json`, `outputs/…`, zipped to `/kaggle/working/result.zip`. Timing per step goes into the report.

**Logging:** only counts, durations, model ids and stage names. Never print segment text. Tests assert this with a log scan using known fixture strings.

### 4.4 `FIT_AND_PLACE` (Mac, FFmpeg + numpy, no ML)

- **Slot for each dubbed segment:** `available = min(next_start − start, 1.25 × (end − start))`, where `next_start` is the start of the next dubbed segment, or the end of the audio.
- **Fitting by ratio** (`ratio = clip_dur / available`):
  - ratio ≤ 1: placed at `start` unchanged.
  - Otherwise `atempo` up to 1.25 (1.5 for source spans under 1 s), as in S3d.
  - Still too long: truncate at `available` with a 150 ms fade-out.
- **Output:** one `mix/dialogue.<h>.wav` (48 kHz mono float32), built with numpy into a memory-mapped timeline, so a 60-minute job doesn't load everything into RAM.
- **Report:** counts (placed, tempo > 1.10, truncated) go into Metric rows and the job warnings ("N lines sped up, M truncated").

### 4.5 `MIXING_AUDIO` (Mac, numpy)

- The original `source_48k` is ducked by `duck_db` (default −14 dB) over each dubbed segment span, with 50 ms ramps, and stays at 0 dB elsewhere. That keeps music and non-dubbed lines and hides the Turkish under the English.
- Gain-match the dub to the original's RMS over the dubbed spans, clamped to ±12 dB.
- Sum both, mixing the dub into both stereo channels.
- Write `mix/mixed.<h>.wav` (48 kHz stereo float32).
- Turkish bleed under the English is a known slice limitation; Demucs replaces ducking later.

### 4.6 `RENDERING_VIDEO`

The render is the same as Phase 1, except for two things in slice mode:
- Track 0 is `mixed` encoded with `loudnorm` I=−16 and AAC 192 kb/s, `language=eng`, title "English (rough dub)".
- The comment reads "Rough English dub (demo slice, D-105)".

Track 1 stays the original. In `passthrough` mode the Phase 1 behaviour is unchanged.

### 4.7 API, UI and CLI

- **Run again (my call):**
  - Retry also accepts COMPLETED jobs (COMPLETED → QUEUED, same reset), exposed as a "Run again" button on the job page and as `dubber run` on a completed duplicate with `--again`.
  - Unchanged stages are reused through their input hash, so after a mix fix only the cheap local stages run again.
  - `pipeline` and the slice settings join `config_snapshot`. Uploading the same clip in slice mode then creates a new job instead of returning the old pass-through job.
- **API:**
  - `JobOut` gains `remote` (latest batch: status, kernel state, submitted, started and finished times, session seconds, cleanup state and URLs) so the job page can show "Waiting for Kaggle: queued 12 min".
  - `pipeline` reflects the active pipeline.
- **UI:**
  - `DEMO_PIPELINE` becomes the slice stages.
  - The job page shows the remote state line and the new note ("Rough English dub: one built-in voice, simple timing; quality improves in later steps").
  - The player defaults to track 0 (English).
- **CLI:**
  - `dubber doctor` checks the Kaggle CLI, the token's presence (never its contents) and the GPU budget left.
  - `dubber batch status` shows GPU time used against the budget and any pending remote cleanup.

### 4.8 Packages
- numpy goes into `core/dubber`. It is non-ML and named as allowed in the plan constraints.
- The Kaggle CLI runs through `uvx` with a pinned version; it is not a project dependency.
- The remote runner's packages install only on Kaggle.

### 4.9 Testing
- **Mac, no network:**
  - `tests/mocks/fake_kaggle.py` emulates dataset create/delete, kernel push, status, output and delete, with modes ok, queued-then-running, error and slow. Its `output` writes a valid `result.zip` built from the batch: synthetic segments plus FFmpeg-generated sine "speech" WAVs.
  - Unit tests cover `slice_core`, fit math, the ducking envelope, budget enforcement and cleanup.
  - Integration covers a full slice job through the worker and API with the fake.
  - A `long` test runs the real 5-minute clip through the slice with the fake.
- **Real Kaggle (owner-approved budget, D-107):**
  - one run on the 5-minute clip;
  - after fixes, the 60-minute chunk.
  - Record queue, setup, ASR, MT, TTS and transfer times and GPU seconds in `docs/spikes.md`.

## 5. Left to the builder
- Exact package versions and model revisions: the newest that are at least 14 days old and compatible.
- The timeout formula, the poll interval, file names inside `outputs/`, and the shape of the Kaggle state in `JobOut`.
- Whether the dataset is versioned per batch or created fresh (fresh per batch is preferred).

## 6. Known risks
- Kaggle queue waits have been 0–102 minutes; the UI must make waiting visible.
- TTS speed is about 1.1–1.3× real time on the T4. A 60-minute episode with roughly 35–45 minutes of speech may need about an hour of GPU, a large share of the 10-hour budget, so test on the 5-minute clip first.
- One voice for every character, and opus-mt quality on idioms: acceptable for the slice, and improved later.
- The Kaggle CLI may not support deleting datasets or kernels. If not, cleanup is manual and tracked (4.2).
