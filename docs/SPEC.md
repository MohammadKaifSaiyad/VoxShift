# AI Video Dubber — Specification v3

Single source of truth. Prepared 3 October 2026; execution/reference amendment completed 1 November 2026 (D-93); scoped runtime-license amendment applied 3 November 2026 (D-94); bounded eager-Nano trial exception applied 10 November 2026 (D-95).
Decision history: `docs/DECISIONS.md`. Unresolved items: `docs/OPEN_QUESTIONS.md`.
Files in `docs/archive/` are historical and must never be used as instructions.

| § | Section | § | Section |
| --- | --- | --- | --- |
| 0 | Working rules | 10 | Mixing |
| 1 | Product | 11 | Render |
| 2 | Definition of Done | 12 | Validation |
| 3 | Voice consistency | 13 | API |
| 4 | Licensing and license gate | 14 | UI |
| 5 | Stack | 15 | Edge cases (1–51) |
| 6 | Architecture | 16 | Testing |
| 7 | Data model | 17 | Phases (0–12) |
| 8 | Pipeline stages | 18 | Environment and guides |
| 9 | Timing and fitting | 19 | Verify in Phase 0 |

---

## 0. Working rules

1. Work one phase at a time (§17). Start a phase only when the previous one has passing automated tests and a runnable app.
2. Write the failing test first, then the code.
3. Mocks live only under `tests/`. The shipped pipeline always uses real providers.
4. No model without entries in `models.lock.json` and `MODEL_LICENSES.md`; no package without passing the package license audit (§4.4). Model names appear only in their provider package and the lock file.
5. The API and worker processes never import torch, MLX or any ML library (numpy and soundfile are allowed). ML runs only in provider subprocesses (§6).
6. Before each commit: `uv run pytest -m "not models and not long"`, lint and type-check. Commit at least once per phase.
7. If this spec proves wrong or unverifiable, stop and record it in `docs/OPEN_QUESTIONS.md`. Record benchmarks and surprises in `docs/spikes.md`. Never silently work around the spec.
8. Spec changes: add a numbered entry to `docs/DECISIONS.md`, then update this file.
9. Never log transcript or translation text, and never log secrets.

---

## 1. Product

### 1.1 Goal

A local-first application that dubs a video from a source language into a target language. It keeps the original video and background audio, and gives every actor a distinct voice that stays consistent for the whole video. Default pair: Turkish (`tr`) → English (`en`). Other pairs are configurable; only `tr → en` is acceptance-tested in this release.

Local-first means the Mac owns editable state, review and imported artifacts. The main personal workflow uses bounded private Kaggle batches for ML, with no local model installation required (D-93). The batch interface is portable to a suitable Linux GPU host; Kaggle is not a web server or a commercial execution service for this project.

### 1.2 Inputs

| Input | Rule |
| --- | --- |
| File upload (any container FFmpeg reads) | Primary input |
| URL (via yt-dlp) | Best-effort; not required by §2 |
| `source_language`, `target_language` | Defaults `tr`, `en` |
| `consent_confirmed` | Must be `true`: the user has rights to the video and to the voices |
| Options | `pause_after_translation` (default false), `audio_stream_index` (override, §8.1), `glossary` (names and terms) |

### 1.3 Outputs

- Dubbed video `output/dubbed.<h>.mp4` (`.mkv` when the video codec cannot be stream-copied into MP4, §11). Video stream-copied. Audio track 0 = dubbed mix (default track); track 1 = original audio. Target-language subtitles embedded.
- SRT file, validation report, and all intermediates (database rows plus artifact files, §6.6). The final video is never the only source of truth.

### 1.4 Scope limits

- Typical input 60–90 minutes. `MAX_VIDEO_MINUTES = 120` (default); longer inputs are rejected before any compute (§8.1).
- Not in this release: lip sync; changing video timing (video is never sped up or slowed); authentication or multiple users; permanent cloud storage or a cloud-authoritative database; server-sent events (polling only); background mode chosen per region. Temporary private batch inputs/outputs are required by §6.7 and tracked for cleanup.
- Voice expectation: each actor gets a consistent timbre and gender in the target language. The output does not reproduce the original actor's accent or emotional performance exactly.

### 1.5 Legal and consent

- Process only content the user has the right to dub. Use voice references only with consent. Test only with rights-cleared footage (`docs/footage.md`); never copyrighted TV footage.
- Clone an actor's voice only with that actor's explicit consent. This applies to test footage too: a CC-BY license does not cover cloning. Without an actor's consent, that actor's voice is not cloned.
- Voice contributors to tests (the consenting speakers in §17, Phase 0 item 3) give explicit, project-specific consent to voice cloning: written, naming VoxShift and the uses, and covering the checklist in `docs/platform_terms.md` (Kaggle processing, its license, access, deletion timeline, cross-border processing, withdrawal). Consent notes are kept outside git.
- Keep the TTS watermark. Label outputs as AI-dubbed (§11).
- Speaker embeddings and reference clips are biometric data: scoped to one job, never reused across jobs. `DELETE /api/jobs/{id}` removes local copies and initiates/tracks remote cleanup (§6.7); platform retention is disclosed separately and immediate remote erasure is never claimed.
- Kaggle use is personal, internal and non-commercial under the recorded platform terms. Private visibility does not establish upload rights. CC film footage stays off Kaggle unless film-specific upload rights are verified (D-85); voice contributors must consent to that processing (D-86). The architecture change does not authorize existing film uploads or cloning. See `docs/platform_terms.md` and `docs/footage.md`.
- Non-commercial models are disabled by default (§4.3).
- The repository is private, and spike or test outputs that contain film dialogue or voices (for example `review_*.md`) are never committed.

---

## 2. Definition of Done

The release is done when every row holds on the reference setup (§18.1): Mac coordination/review plus one recorded Tesla T4 for remote ML. "Golden clips" are the rights-cleared clips in `golden/` (§16.4), with remote-processing rights verified for any uploaded inputs.

| # | Criterion | Measure |
| --- | --- | --- |
| 1 | Input-agnostic | Every golden clip runs from an uploaded file. URL ingest is optional. |
| 2 | Hard checks | No hard-check failure (§12.1) on any golden clip. |
| 3 | Intelligibility | Re-transcription WER ≤ 25% (§12.2) on each golden clip. |
| 4 | Timing | ≤ 15% of dubbed segments use tempo > 1.10×. |
| 5 | Voice consistency | ≥ 95% of gate-eligible segments pass the drift gate (§3.2.7) within the allowed regenerations. |
| 6 | Cast review | Completed by a human on every golden clip (`cast_review_mode = human` in the report). |
| 7 | Speed | A 90-minute video completes in ≤ 270 minutes (3×; stretch goal 2×; > 5× is a defect). Measure from accepted job submission to completion, including local/remote processing, environment setup, model downloads, queue/launch waits, uploads, downloads and manual batch handoff time. Exclude only genuine human review in `PAUSED`. Report each component separately. Target remains provisional until Phase 0 measurements; warm generation RTF alone cannot pass it. |
| 8 | Resilience | After `kill -9` of the worker or a provider process at any stage, restarting resumes the job, reuses verified outputs and completes. Also test remote session loss: resume from the last saved/imported checkpoint, redo only work without recoverable verified outputs, and reject stale/tampered imports. A controlled pause alone does not pass crash recovery. |
| 9 | Behaviour | Different actors get different voices; the same actor keeps the same voice throughout; overlapping speech is mixed at its timestamps; background audio is kept where separation allows; every stage can be retried on its own. |
| 10 | Cost | The default pipeline needs no paid API, license or SaaS. |

---

## 3. Voice consistency (central requirement)

Two separate layers: **identity** (who is who across the whole video) and **voice** (each actor sounds the same every time).

### 3.1 Identity layer

1. **Whole-file diarization** with `pyannote/speaker-diarization-community-1` for any input up to `MAX_VIDEO_MINUTES`. Chunked diarization with embedding reconciliation is a fallback, used only if whole-file diarization fails or runs out of memory (edge case 31).
2. **Second pass** (stage `BUILDING_SPEAKER_PROFILES`). Embed every clean segment (not overlapped, ≥ 1.0 s of speech) and compute per-speaker centroids. Per segment:
   - `speaker_cos` = cosine to its own speaker centroid;
   - `speaker_margin` = `speaker_cos` − highest cosine to any other centroid;
   - `speaker_confidence` = our own score computed from `speaker_cos` and `speaker_margin` (formula and thresholds calibrated in Phase 0; the diarization model provides no confidence);
   - outlier when `speaker_cos < OUTLIER_COS` or `speaker_margin < OUTLIER_MARGIN` → flag `speaker_outlier`.
   Segments too short to embed keep their diarization speaker and get `speaker_confidence = null`.
3. **Proposals** from the speaker similarity matrix (cosine between centroids):
   - merge proposal: cosine ≥ `MERGE_COS`;
   - "similar voices" warning: `SPLIT_COS` ≤ cosine < `MERGE_COS` (edge case 12);
   - split proposal: a speaker whose segment embeddings form two clusters (agglomerative; cosine between cluster centroids < `SPLIT_COS`; each cluster ≥ 5 segments and ≥ 5 s).
4. **Cast review** (stage `CAST_REVIEW`, mandatory). Job status `PAUSED`. Shown per speaker: 3 audio clips (highest confidence, spread across the timeline), segment count, speech seconds, estimated gender with confidence, the similarity matrix and the proposals. Actions: `merge`, `split` (accept a proposal or list segment ids), `rename` (display name), `ignore` (reason `crowd | tv | song | other`; that speaker's segments are not dubbed and keep original audio), `set_gender` (`female | male | unknown`), `set_voice` (§3.2.9), `set_speaker_count` (`n`; reruns `DIARIZING` with `num_speakers = n` and the stages after it, so `CAST_REVIEW` pauses again with the new speakers). `set_speaker_count` is allowed only before any other cast edit. Once other cast edits exist, changing the speaker count requires an explicit reset of those edits followed by re-diarization; the user is told first that the edits will be discarded. Actions are stored as `SpeakerOverride` rows. The effective cast (diarization + overrides) feeds the input hash of every later stage. Leave the pause with `POST /api/jobs/{id}/resume`.
5. **`--auto-cast`** (CLI) / `auto_cast=true` (API) resumes `CAST_REVIEW` with no overrides. Accepted only when `DUBBER_TEST_MODE=true`. The report records `cast_review_mode = auto | human`; only `human` counts for §2.
6. Overrides may change after later stages ran. The changed hash invalidates the affected downstream stages and segments.

### 3.2 Voice layer

1. **One canonical reference per actor**, immutable once registered.
2. **Candidates** (stage `EXTRACTING_REFERENCES`): top-3 candidate references per actor, cut from the dialogue stem. Source segments: not overlapped, `speaker_confidence ≥ REF_MIN_CONF`, ASR confidence ≥ `REF_MIN_ASR`, estimated SNR ≥ `REF_MIN_SNR_DB`, 2–12 s each. Prefer one continuous clip; otherwise join ≤ 3 clips with 150 ms silence. Clean each candidate: denoise (method chosen in Phase 0; default none), trim silence, loudness-normalize to `REF_LUFS`. Length 10–15 s by default; Phase 0 compares 5–15 s and 10–30 s and may change the default.
3. **Audition** (stage `AUDITIONING_VOICES`): each candidate synthesizes the same fixed test sentences (`config/audition_sentences.<lang>.txt`) with the first `AUDITION_SEEDS` seeds of the actor's seed list. The QC embedder (§5) embeds every output and the actor's clean source segments (same embedding space). Score = mean cosine to the actor's source centroid − `AUDITION_LAMBDA` × standard deviation across seeds. The best candidate wins if its mean cosine ≥ `AUDITION_MIN_COS`. The winner also provides `voice_cps` (target-language characters per second, used for translation budgets, §8.14) and the initial drift centroid (§3.2.7).
4. **Fallback is per actor.** If no candidate passes, or the actor is minor (< 2 s of clean speech), the whole actor uses a fixed bank voice (§3.3). This is decided in `AUDITIONING_VOICES`, before bulk TTS.
5. **Registry** (stage `REGISTERING_VOICES`): one immutable `Voice` row per actor holding the canonical reference (path, sha256), the prepared voice conditioning (prepared once, cached as a file), the seed list, the exaggeration value, the `cfg_weight` value, `voice_cps` and `source` (`cloned | fallback_bank`).
6. **Generation rules** (stage `GENERATING_TTS`):
   - Group segments by actor; within an actor, process in timeline order.
   - Before each actor's first segment, explicitly set that actor's conditioning: load the cached file, or re-prepare from the canonical reference if the cache is missing or its hash differs. Never rely on the model's current voice state; some TTS models keep the previous voice.
   - No per-segment or per-emotion references.
   - Exaggeration: one value per actor, inside a narrow band (band and default from Phase 0).
   - Seeds: a fixed per-actor seed list derived from `job_id` and `speaker_id`, logged. Attempt *k* uses seed *k*.
7. **Drift gate** on every segment with `gen_dur ≥ DRIFT_MIN_DUR_S` (default 1.0 s). Compute the cosine between the segment's QC embedding and the running centroid of that actor's accepted TTS outputs. The centroid starts from the winning audition outputs and is never compared against the source-language reference, because cross-language similarity is lower. Below `DRIFT_MIN_COS` → regenerate with the next seed, up to `DRIFT_MAX_REGENERATIONS = 3` (4 attempts in total). If no attempt passes, keep the attempt with the highest cosine and set `needs_review`. Only passing outputs update the centroid. On resume the centroid is rebuilt from stored per-segment embeddings. Shorter segments are not gated and are excluded from the §2 ratio.
8. **Optional timbre lock**: voice conversion of each generated segment to the canonical reference (Chatterbox VC). `TTS_VC_LOCK=false` unless Phase 0 shows it reduces drift.
9. **Changing an actor's voice** (`set_voice`) creates a new `Voice` and points the actor at it. `voice_id` is part of every segment hash, so all of that actor's segments regenerate. A voice never changes in the middle of a video.

### 3.3 Fallback voice bank

- `assets/voice_bank/`: 4–6 clips (≥ 2 female, ≥ 2 male, 1–2 neutral), each with `LICENSE` and `PROVENANCE` files. Allowed sources: synthetic voices from a permissively licensed TTS, or recordings of people who consented to voice cloning. First candidates: Kokoro-82M voices (Apache-2.0), used only after their provenance and redistribution rights pass the license gate (§4). The license must allow redistribution. Target-language clips are preferred, because a same-language reference avoids accent transfer.
- Assignment per actor: by effective gender (`unknown` → neutral), in a fixed order, and avoiding reuse while unused bank voices of that gender remain. Reuse produces a warning.

### 3.4 Gender

- F0 heuristic (librosa pYIN) on clean voiced frames: median F0 < `GENDER_MALE_MAX_HZ` (≈ 155) → `male`; > `GENDER_FEMALE_MIN_HZ` (≈ 185) → `female`; otherwise `unknown`. Confidence comes from the margin to the band and the amount of voiced audio. Whispered or barely voiced speech → `unknown`. Bands are calibrated in Phase 0.
- Gender is an estimate of voice pitch. It is used only to choose bank voices and is shown (editable) in cast review. It never decides speaker identity, and unknown gender never fails a job.
- The audeering age/gender model exists only as an optional non-commercial plugin (§4.3).

---

## 4. Licensing and license gate

### 4.1 Policy

- Default models and runtime packages must permit commercial use. The chosen execution service has separate terms: Kaggle is restricted to the owner's personal use; commercial work needs an appropriate compute host. "Zero cost" means no paid API, license or SaaS is required; local resources and free remote quota are consumed, and quota/availability is not guaranteed.
- Allowed model licenses: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, MPL-2.0, Unlicense, CC0-1.0, CC-BY-4.0 (attribution in `NOTICE`). Custom terms (for example the Gemma Terms of Use) only if listed in `config/license_allowlist.yaml` with a note.
- Blocked: non-commercial, research-only, NC share-alike, or unknown.

### 4.2 `models.lock.json` and the gate

- Fields per model: `id`, `role`, `source` (`hf | ollama | url | package`), `ref` (repo, registry name or URL), `revision` (commit sha or registry digest), `files` with `sha256` of the main weights, `license_spdx`, `commercial_ok`, `gated`, `attribution`, `notes` (training-data caveats).
- A provider refuses to load a model whose revision or hash differs from the lock (edge case 41), or whose `commercial_ok` is false while `ALLOW_NONCOMMERCIAL_MODELS=false` (raises `LicenseBlockedError`; unit-tested).
- Providers load models from explicit paths on the execution host and run with `HF_HUB_OFFLINE=1` (and equivalent switches) after preflight, so libraries cannot download sub-models that are not in the lock. In the Kaggle workflow, explicit downloads and caches live in remote scratch; this does not require model files on the Mac.
- `scripts/license_report.py` generates `MODEL_LICENSES.md` and `NOTICE` from the lock file. Re-read each model card when locking; licenses change.
- Hugging Face token: read from an env var or Docker secret, never logged; needed only to download gated models. `python -m dubber doctor` lists gates not yet accepted. Gated models work offline once downloaded.

### 4.3 Non-commercial plugins

Optional. Never defaults. Loadable only when `ALLOW_NONCOMMERCIAL_MODELS=true`:

| Plugin | Role | License |
| --- | --- | --- |
| XTTS-v2 | TTS | Coqui Public Model License (non-commercial; vendor defunct) |
| NLLB-200 | Translation | CC-BY-NC-4.0 |
| audeering wav2vec2 age/gender | Gender | CC-BY-NC-SA-4.0 |

Keep them disabled for any commercial use, including internal use within a company.

### 4.4 Packages and tools

- Python and npm package licenses are audited by `scripts/license_report.py` into `THIRD_PARTY_LICENSES.md`. Runtime packages: permissive, MPL-2.0, or LGPL (unmodified, dynamically used). GPL packages only in dev-only tooling (for example fixture generation), never imported by the shipped runtime.
- Two narrow runtime exceptions apply to the private remote execution profile. The reviewed NVIDIA runtime dependencies of PyTorch and GCC runtime libraries carrying `GPL-3.0-or-later WITH GCC-exception-3.1` may be used unmodified under their applicable terms. The initial scope is the exact thirteen NVIDIA wheels and exception-covered NumPy 1.26.4 Linux `libgfortran` components recorded in `docs/audits/2026-11-02-runtime-license-evidence.json`; that evidence is not an environment lock or production clearance. Record verified full artifact hashes, component identities, license/exception notices and applicable conditions in the environment audit. Install directly from upstream on the owner's private NVIDIA execution host; retain notices and keep binaries out of VoxShift distributions, containers and result/saved-output bundles. The host-managed driver is an external prerequisite, not redistributed by VoxShift. Review changed artifacts/terms before use and escalate new components or materially different license/usage scope to the owner. Redistribution requires separate review. Ordinary GPL application dependencies remain prohibited in runtime; the existing LGPL rule and the TTS exclusions below remain in force.
- For the Phase 0 eager-only Nano qualification trial described in `docs/proposals/2026-11-07-eager-tts-trial.md` and its accompanying JSON, extend the GCC runtime allowance only to the four exact SciPy 1.17.1, scikit-learn 1.9.1 and Torch 2.6.0 components identified there. Install the exact upstream wheels unchanged by VoxShift, retain the applicable delivered/source notices, and preserve the existing private-use, no-redistribution and no-driver-change conditions. For this trial only, omit the exact Triton 3.2.0 wheel despite Torch's declared Linux dependency; record the known dependency conflict without changing package metadata. Qualification must pass a model-free import/CUDA probe before downloading the model, then exercise only the pinned built-in-voice Nano smoke with hidden downloads and compiler/Triton execution blocked. Use one visible T4, the 1,200-second session and 6 GiB aggregate download limits, the listed artifact/notice checks and scratch cleanup. New or changed components and broader use require review. This experiment does not approve Triton's bundled NVIDIA payloads, production selection or release distribution. (D-95.)
- For the single Phase 0 Chatterbox Multilingual V3 offline trial described in `docs/proposals/2026-11-15-v3-offline-trial.md` and its accompanying JSON, the D-95 allowance for the four identified GCC components and the omission of the exact Triton 3.2.0 wheel applies again, unchanged, with the same private-use, no-redistribution and no-driver-change conditions. The trial replaces the one pinned Chatterbox tokenizer source file with the reviewed tr/en overlay, retaining the MIT notice and marking the modification. It must pass a model-free import/CUDA probe before downloading the five pinned V3 files, then exercise only built-in-voice English and Turkish synthesis with hidden downloads and compiler/Triton execution blocked. Use one visible T4, the 1,200-second session and 8 GiB aggregate download limits, the listed artifact/notice checks and scratch cleanup. New or changed components and broader use require review. This experiment does not approve voice cloning, production selection or release distribution. (D-96; run 1 failed on a runner bug before any model download, and D-97 allows exactly one rerun with the same scope.)
- For the single Phase 0 long-form Chatterbox Multilingual V3 timing run described in `docs/proposals/2026-11-16-v3-longform-timing.md` and its accompanying JSON, the D-96 allowance applies once more, unchanged: the same runtime artifacts, GCC components, Triton omission, model files, tokenizer overlay, limits and conditions. The run exercises only built-in-voice English synthesis of the pinned eighty-line fixture. New or changed components and broader use require review. This experiment does not approve voice cloning, production selection or release distribution. (D-98.)
- For the single Phase 0 Qwen environment-only probe described in `docs/proposals/2026-11-27-qwen-environment-only-trial.md` and its accompanying JSON, the D-95 allowance for the four identified GCC components and the omission of the exact Triton 3.2.0 wheel applies again, unchanged, with the same private-use, no-redistribution and no-driver-change conditions. The probe installs the exact 62 pinned wheels offline, audits the installed environment before any import, and only imports the Qwen 12Hz APIs and the Perth class and runs fixed CUDA operations. It downloads no model and synthesizes nothing. The two provenance questions recorded for the changed wheels stay open for production and release review. New or changed components and broader use require review. (D-99; its run failed on a runner check before any import, and D-100 allows exactly one rerun with the same scope; that rerun failed on a probe guard defect, and D-101 allows one further run with the same scope; D-102 allows one diagnostic run with the same scope; D-103 answers only NumPy's exact import-time `lscpu` check as absent, never executing it, and allows one run.)
- Provider environments declare their dependencies explicitly. The TTS environment excludes three packages; an install without them (explicit dependency list) is verified when that environment is built:
  - `pykakasi` and `gradio`: `chatterbox-tts` 0.1.7 requires `pykakasi==2.3.0` (GPL-3.0-or-later, not allowed in the shipped runtime) and `gradio==6.8.0`, but the tr/en runtime does not import either (Phase 0, S4a);
  - `spacy-pkuseg`: Chatterbox's tokenizer imports it on every load, and it downloads `spacy_ontonotes.zip` from GitHub, outside the lock and the offline rule (§4.2). It is needed only for Chinese.
- FFmpeg is installed by the user and run as an executable; it is not redistributed in this release. Use the native `aac` encoder (never `libfdk_aac`). Never depend on GPL-only filters such as `rubberband`. A future image that bundles FFmpeg must use an LGPL build.

---

## 5. Stack

"Default" means the candidate that Phase 0 must confirm; Phase 0 results go to `docs/spikes.md` and `config/defaults.yaml`.

| Role | Default | Fallback / optional | Notes |
| --- | --- | --- | --- |
| Ingest | File upload; yt-dlp (Unlicense) for URLs | — | URL path needs Deno and `yt-dlp-ejs`; best-effort |
| VAD | Silero VAD (MIT) | — | No token needed |
| Audio events | Tagger chosen in Phase 0 (license-checked) | — | Singing, laughter, crying, screams, sighs (edge cases 46, 47) |
| ASR | faster-whisper (MIT), Whisper large-v3 or large-v3-turbo, CUDA in the remote profile | CPU int8 on the execution host; mlx-whisper/Metal deferred to an optional local profile | Existing CUDA path becomes the active backend under D-93; model size and artifacts from Phase 0 |
| Language ID | Whisper language detection per segment | — | Edge case 48 |
| Word alignment | WhisperX `align()` (BSD-2-Clause) with the per-language wav2vec2 model | Whisper word timestamps | Turkish alignment model license audited in Phase 0 |
| Separation | Demucs v4 `htdemucs` from the maintained `adefossez/demucs` fork (MIT code; training-data terms to verify) | None. If separation fails or misses its thresholds, mixing uses `speech_mask_ducked_original` (§10) | Demucs is a music separator: singing goes to the dialogue stem, so singing detection (edge case 46) must keep songs from the original |
| Diarization | `pyannote/speaker-diarization-community-1` (CC-BY-4.0, gated, free), CUDA on the remote host | CPU on that host | Validate chosen CUDA/CPU behavior in Phase 0; MPS and its parity gate are deferred with the optional local profile |
| Identity embeddings | From the pyannote pipeline, if exposed | WeSpeaker or SpeechBrain ECAPA (Apache-2.0; check training-data terms) | |
| QC embedder | WeSpeaker speaker-embedding model through ONNX Runtime, inside the TTS process | — | Used for audition and the drift gate. No torch dependency, so it does not conflict with Chatterbox's torch pin. License and lock entry checked in Phase 0 |
| Gender | F0 heuristic (librosa pYIN, ISC) | audeering model (non-commercial plugin) | |
| Translation | TranslateGemma 4B or 12B (Gemma Terms of Use, allowlisted) via Ollama on the remote execution host | `Helsinki-NLP/opus-mt-tr-en` (Apache-2.0); MADLAD-400 3B (Apache-2.0) for other pairs; NLLB-200 (non-commercial plugin) | Size from Phase 0 by memory |
| Rewrite (shorten) | Qwen3-4B-Instruct-2507 (Apache-2.0) via Ollama, thinking disabled | — | A larger instruct model is benchmarked in Phase 0 and adopted only by a later decision |
| TTS | Chatterbox Multilingual V3 (MIT; 23 languages incl. Turkish and English) | Chatterbox English, Turbo, Nano; Qwen3-TTS 0.6B/1.7B (Apache-2.0, no Turkish); `chatterbox-mlx` fork (deferred local candidate); XTTS-v2 (non-commercial plugin) | Remote CUDA/CPU backend and model variant from Phase 0; the Nano transport spikes do not select a production replacement |
| Voice conversion | Chatterbox VC (MIT), optional | — | §3.2.8 |
| TTS text normalization | Permissively licensed number-to-words library (for example `inflect`, MIT) | — | §8.14 |
| Reference denoise | None | DeepFilterNet (MIT/Apache-2.0) if Phase 0 shows a benefit | §3.2.2 |
| Mix and render | FFmpeg and ffprobe | — | Native `aac` encoder |

Notes:

- Chatterbox embeds the Perth watermark in all output. Keep it; never strip it.
- Provider environments pin Python 3.11.
- `transformers` v5 is reported to have removed `pipeline("translation")`; load `AutoModelForSeq2SeqLM` directly (verify in Phase 0).
- `cfg_weight` default is **0.5**, stored per voice. Try 0.3 for a voice whose Turkish accent is too strong. `0` is not used: although the Chatterbox README advises it for cross-language references, it makes clips longer and doubles truncations.
- Ollama runs only on the remote execution host for this profile, with loopback access inside that session. Every request sets `keep_alive=0` (or the model is unloaded at the end of the stage) so memory is free for the next model process. No public tunnel or always-on Kaggle service is required.
- LLM calls: thinking off; `num_predict` capped at 160 tokens for translation and 100 for rewrites; any text up to and including a closing `</think>` tag is stripped from the reply; latency is measured without model load time.

---

## 6. Architecture

### 6.1 Processes

| Process | What | Rules |
| --- | --- | --- |
| api | FastAPI on `127.0.0.1:8000` | Never runs stages. No auth in this release; do not expose the port. No ML imports. |
| worker | `python -m dubber worker` on the Mac | Stage engine, DB-backed queue and batch export/import; one job at a time; no ML imports. |
| batch executor | Bounded private Kaggle session | Validates an exported snapshot, runs providers sequentially, saves result bundles; no access to the Mac database, no web hosting. |
| provider | `providers/<name>/`, own Python 3.11 environment, `pyproject.toml` and `uv.lock`, subprocess on the execution host | One model family per process; the process exits after each call, which frees memory. |
| ollama | Session-local service on the remote execution host | Translation and rewrite LLMs; models unloaded before another provider runs. |
| frontend | React + Vite + TypeScript | Talks only to the api. |
| CLI | `python -m dubber run --input file.mp4 --src tr --tgt en`, plus `doctor`, `worker`, `cast`, batch export/import/status/cleanup operations | Same local engine; manual remote handoff first; no Docker needed. |

- api and worker share one SQLite database in WAL mode. Queue is DB-backed; no Redis.
- Docker Compose covers api and frontend only. ML runs in isolated uv environments in private Kaggle batches. Local CPU orchestration, ingest, review and final FFmpeg muxing require no local ML. Keep the batch interface portable to another appropriate Linux GPU host; local Mac ML is deferred.
- Exactly one model process runs at a time. The local worker allows only one outstanding executing batch and the remote executor serializes providers on one visible GPU. Restarting the local worker must reconcile the outstanding remote run before resubmitting, not start duplicate GPU work. Peak memory is the largest single model process; unload Ollama before starting another provider.

### 6.2 Provider protocol

- The stage request is `request.json` (`schema_version`, input paths, config, model lock ids, device). The remote executor validates and unpacks the batch (§6.7), maps only declared relative paths inside its workspace, and starts the provider. The provider appends NDJSON events (progress, heartbeat, per-item results) to `events.ndjson` and writes `result.json`. Logs must obey §0.9; no raw transcript/translation text or secrets in saved stderr. All under `runs/<stage>/<attempt>/` (§6.6). Files pass by path within the execution host; tensors never cross the boundary.
- Interfaces are batch-shaped (§6.3). Per-item results are checkpointed as they complete, so a restart redoes only unfinished items.
- A stage may call several provider processes, strictly one after another (for example `FIT_AND_PLACE` calls translation, then TTS).
- Typed errors: `Retryable`, `NeedsSmallerConfig`, `Fatal`, `LicenseBlockedError`. Verified allocation failure or an execution-host out-of-memory kill maps to `NeedsSmallerConfig`. A platform timeout, cancellation or unexplained lost session is not automatically an out-of-memory error; reconcile its cause and saved checkpoints before retry.
- The executor records provider PID/process group together with its execution host/run identity; these PIDs are never signalled on the Mac. Within a live execution host, kill orphaned provider processes before reclaiming leases. For a lost session, reconcile remote run state and recover saved outputs before scheduling replacement work.
- Provider cancel on its execution host: SIGTERM to the process group, SIGKILL after 10 s. Remote run cancellation is tracked separately; local cancellation never falsely reports that an unconfirmed remote process has stopped.

### 6.3 Provider interfaces (Protocols)

```python
class VADProvider(Protocol):
    def speech_regions(self, wavs: list[Path]) -> list[list[Region]]: ...
class AudioEventProvider(Protocol):
    def tag(self, wav: Path, labels: list[str]) -> list[EventRegion]: ...
class TranscriptionProvider(Protocol):
    def transcribe(self, wav: Path, regions: list[Region], language: str, cfg: AsrConfig) -> Transcript: ...
    def detect_language(self, clips: list[Clip]) -> list[LanguageGuess]: ...
class AlignmentProvider(Protocol):
    def align(self, wav: Path, transcript: Transcript, language: str) -> AlignedTranscript: ...
class SeparationProvider(Protocol):
    def separate(self, wav: Path, out_dir: Path) -> SeparationResult: ...  # dialogue, background
class DiarizationProvider(Protocol):
    def diarize(self, wav: Path, cfg: DiarCfg) -> Diarization: ...  # turns, exclusive turns, embeddings if exposed
class EmbeddingProvider(Protocol):
    def embed(self, clips: list[Clip]) -> list[Embedding]: ...
class GenderProvider(Protocol):
    def classify(self, clips_by_speaker: dict[str, list[Clip]]) -> dict[str, GenderResult]: ...
class TranslationProvider(Protocol):
    def translate(self, groups: list[SegmentGroup], ctx: TranslationContext) -> list[Translation]: ...
    def rewrite_shorter(self, items: list[RewriteRequest]) -> list[Translation]: ...
class TTSProvider(Protocol):
    def prepare_voice(self, reference: Path, meta: VoiceMeta) -> VoiceConditioning: ...
    def synthesize(self, items: list[TtsItem], voice: VoiceConditioning, gate: DriftGate) -> list[TtsResult]: ...
```

- All inputs and outputs are Pydantic models with `schema_version`. Providers are registered by name from config.
- `TranslationProvider` always returns translations keyed by segment id; each model's adapter chooses its own prompt format (§8.14).
- `synthesize` takes items for one actor. The drift gate (§3.2.7) runs inside the TTS worker with the QC embedder loaded in the same process; `TtsResult` returns the chosen attempt, its seed, its embedding and all attempt scores.

### 6.4 Stage engine

- Each stage declares `inputs`, `outputs`, `version`, `config_keys`.
- `input_hash = sha256(input artifact sha256s + stage version + provider/executor source identities + environment lock digests + relevant config + model lock revisions + hash of the DB state the stage reads)`. DB state includes the effective cast, segment texts and overrides, and voice ids.
- A completed `StageRun` with the same `input_hash` and verified outputs is not rerun; the new run is recorded as `REUSED`.
- Segment-level key: `seg_hash = sha256(tts_text + voice_id + conditioning sha256 + TTS params + seed + model lock revision + provider source identity + environment lock digest)`. It is part of the segment's file names, so changed text, voice, params or generation code/environment can never reuse stale audio.
- Manifest: every output is an `Artifact` row (kind, path, size, sha256), also exported to `manifest.json`. Verify before reuse; a mismatch means corruption, so invalidate that stage and everything downstream (edge case 43).
- Atomic writes: outputs are written to `runs/<stage>/<attempt>/tmp/` (same filesystem), then renamed into place. Never overwrite a file recorded by a completed `StageRun`.
- Leases: a running `StageRun` holds `worker_id` and `heartbeat_at`. Remote provider events are saved with the result; absence of a live event stream is not evidence that a notebook stopped. Reconcile its recorded run/status before reclaiming a remote lease (§6.7); kill local or same-host orphans where applicable before rerun.
- Retry: per-stage `max_attempts` with exponential backoff for `Retryable`. `NeedsSmallerConfig` steps down `OOM_BACKOFF` (§6.5). `Fatal` fails the job. stderr of FFmpeg and provider failures is stored.
- Cancel: cooperative between items within the executor, plus tracked remote cancellation. Reject results from cancelled/superseded batches even if they arrive later.
- Progress = completed stages weighted by typical cost, plus completed items in the current stage (from provider events). No timers.
- Disk guard: before each stage, estimate the space it needs; if free space < estimate + `DISK_RESERVE_GB`, fail early with a readable message (edge case 37).
- `KEEP_INTERMEDIATES=true` by default. When false, intermediates are deleted only after `VALIDATING` succeeds.
- The effective config, including any out-of-memory downgrade, is stored on the `StageRun` and in the report.

### 6.5 Config (pydantic-settings, env-overridable)

| Group | Keys |
| --- | --- |
| Providers and models | `PROVIDER_<ROLE>`, model sizes and variants, compute dtype, batch sizes, chunk seconds |
| Devices | `DEVICE_<ROLE>` = `auto | mps | cpu | cuda`; in the remote profile `auto` prefers CUDA, then an explicitly supported remote CPU fallback. Never silently fall back to local Mac ML. MPS is reserved for a later local profile. |
| Batch execution | Execution profile/host, bounded batch timeout, input/output byte limits and scratch reserve; defaults fixed from Phase 0 within live quota/session/output limits |
| Inputs | `ASR_INPUT`, `DIARIZATION_INPUT` = `dialogue | original` (default from Phase 0) |
| Policy | `ALLOW_NONCOMMERCIAL_MODELS=false`, `ALLOW_SINGLE_SPEAKER_FALLBACK=false`, `FOREIGN_SPEECH_POLICY=keep_original`, `FIT_TERMINAL_POLICY=truncate`, `BACKGROUND_MODE=auto`, `TTS_VC_LOCK=false`, `DUBBER_TEST_MODE=false` |
| Limits | `MAX_VIDEO_MINUTES=120`, `MAX_UPLOAD_GB`, `DISK_RESERVE_GB`, `OOM_BACKOFF` (ordered list: smaller batch → shorter chunk → quantized or smaller model → CPU) |
| Thresholds | Voice (§3), segments (§8.8), fitting (§9), mixing (§10), validation (§12) |
| Storage | `DATA_DIR` (default `./data`), `KEEP_INTERMEDIATES=true` |

Memory-dependent defaults (Whisper size, TranslateGemma size, Chatterbox variant and backend) are set by Phase 0 in `config/defaults.yaml`.

### 6.6 Job directory layout

Root: `<DATA_DIR>/jobs/<job_id>/` on the Mac. `<h>` = first 12 hex characters of the producing `input_hash` (or `seg_hash` for per-segment files). Verified imported artifacts use this local layout; remote batches use isolated temporary workspaces and declared relative paths, never absolute Mac paths.

```
source/source.<ext>                           original upload or download; extension from the container
source/probe.json                             ffprobe output
audio/source_48k.<h>.wav                      selected track, offset-corrected, stereo float32
audio/source_16k_mono.<h>.wav                 model input
audio/source_16k_mono_asr.<h>.wav             loudness-normalized ASR copy (quiet audio only)
separation/dialogue.<h>.wav
separation/background.<h>.wav
analysis/vad.<h>.json                         speech regions: original, dialogue, background
analysis/events.<h>.json                      audio-event regions
analysis/separation_metrics.<h>.json
transcription/transcription.<h>.json          incl. per-segment language ID
transcription/aligned.<h>.json
diarization/diarization.<h>.rttm
diarization/exclusive.<h>.rttm
diarization/speakers.<h>.json
segments/segments.<h>.json                    DB export
speakers/embeddings.<h>.npy                   + embeddings.<h>.index.json
speakers/profiles.<h>.json                    centroids, confidence, similarity matrix, proposals (DB export)
speakers/review/<speaker>_<n>.<h>.wav         cast-review clips
voices/<speaker>/candidates/cand_<n>.<h>.wav
voices/<speaker>/audition/<cand>_<seed>_<k>.<h>.wav
voices/<speaker>/reference.<h>.wav            canonical reference (immutable)
voices/<speaker>/conditioning.<h>.<ext>       cached voice conditioning
translation/translations.<h>.json             DB export
tts/segment_<idx6>.<h>.wav                    accepted TTS attempt
tts/attempts/segment_<idx6>.<seed>.<h>.wav    rejected attempts (kept while KEEP_INTERMEDIATES)
tts/embeddings/segment_<idx6>.<h>.npy         QC embedding of the accepted attempt
fit/segment_<idx6>.<h>.wav                    tempo-adjusted or trimmed clip
mix/blocks/dialogue_<blk3>.<h>.wav            5-minute dialogue blocks with overlap
mix/dialogue.<h>.wav
mix/mixed.<h>.wav                             pre-encode master
output/dubbed.<h>.mp4 | output/dubbed.<h>.mkv
output/subtitles.<lang>.<h>.srt
output/report.<h>.json
manifest.json                                 export of the Artifact rows
runs/<stage>/<attempt>/request.json | result.json | events.ndjson | stderr.log | tmp/
batches/<batch_id>/request.json | input-manifest.json | input.zip | result-manifest.json | result.zip
```

Shared local assets: `assets/voice_bank/` (license-cleared files only). Hugging Face and Ollama model stores live on the execution host; large remote scratch caches are not exported to the Mac.

### 6.7 Remote batch boundary (D-93)

1. **Export.** Start with manual export → private notebook → import. A batch identifies `schema_version`, `job_id`, unique `batch_id`, canonical stage/attempt, stage version, `input_hash`, and the DB snapshot hash. Include immutable provider/executor source revisions or source-manifest SHA256s and environment lock digests, as well as the editable state that stage reads, effective config/overrides, model lock revisions, required voice state and declared input artifacts (relative path, bytes, SHA256). These code/environment identities participate in `input_hash` and are echoed in results; a model-weight revision alone does not identify provider code. Each batch is bounded by timeout, scratch/output capacity and available quota. Preflight validates all rights/consent required for these particular inputs before any upload.
2. **Execution and review.** The initial transport is stage-scoped; per-segment chunks may resume that stage. The remote executor never edits the local DB and never skips a review boundary. Import analysis before `CAST_REVIEW`; export later work only after human cast confirmation. Do the same at `TRANSLATION_REVIEW` when requested. Export each actor's immutable conditioning, seed list and accepted-output embeddings; reload conditioning explicitly and rebuild drift centroids before continuing TTS. There is no per-segment fallback voice reassignment.
3. **Import.** Require matching job/batch/attempt/schema, provider/executor source identities, environment lock digests and the still-current stage/DB snapshot hashes. Reject cancelled, superseded or stale batches, including edits made while the notebook ran. Validate the complete manifest and every artifact before publishing anything: bounded compressed/uncompressed sizes, no traversal/symlinks/duplicates or undeclared entries, byte counts, SHA256s and expected media/schema formats. Stage verified files under a new attempt directory; publish immutable versioned files and update DB state transactionally so a crash cannot expose partial results. A repeated import is idempotent. Remote result JSON is a proposal to validate, never the authority for editable state.
4. **Recovery.** Checkpoint completed items inside the running session; save output versions before the session limit with enough reserve for export. Cross-session recovery uses saved or already imported manifests and audio, never assumes scratch survives. A lost session can require recomputing work since the last recoverable checkpoint. Saved output or a queued remote run is not `Job.status=PAUSED`; only human review pauses are excluded from §2 timing. Track remote run/version, submitted/start/end/import times and status so restarts do not create duplicate runs.
5. **Retention and cancellation.** Track every remote input dataset, notebook and saved version with cleanup status. After verified local import and completion of any active dependent handoff, delete these temporary remote copies (D-81); do not keep a remote media library. A purge cancels outstanding work, removes local media/embeddings/references, and records any remote cleanup still needed. Retain only a minimal non-content cleanup record until it is resolved, even after the job rows are removed. Report requests, confirmed deletions and platform retention separately; never claim immediate deletion of provider backups. Existing Q-46 deletion work remains separately authorized.

API-assisted submission, polling and transfer may follow the verified manual path. They must use the same snapshot/import checks; no Kaggle credentials go into exported bundles or notebook logs. The executor remains portable rather than binding provider logic to Kaggle APIs.

---

## 7. Data model

SQLite via SQLAlchemy, WAL mode, schema migrations (tool chosen in Phase 1). **The database is the authority for everything editable** (segments, translations, speakers, voices, overrides). JSON files in §6.6 are exports for debugging and reuse checks. Every edit writes the DB row plus an override row, and the affected stages' `input_hash` includes that DB state, so "regenerate" can never reuse stale audio.

### 7.1 Status values

| Field | Values |
| --- | --- |
| `Job.status` | `QUEUED`, `RUNNING`, `PAUSED`, `COMPLETED`, `FAILED`, `CANCELLED` |
| `Job.current_stage` | One of the 20 stage names in §8.0; null while `QUEUED` before the first stage |
| `StageRun.status` | `PENDING`, `RUNNING`, `SUCCEEDED`, `REUSED`, `SKIPPED`, `FAILED`, `CANCELLED` |
| `Segment.dub_status` | `PENDING`, `TRANSLATED`, `SYNTHESIZED`, `PLACED`, `KEPT_ORIGINAL` |
| `Segment.skip_reason` (when `KEPT_ORIGINAL`) | `hallucination`, `low_confidence`, `ignored_speaker`, `singing`, `foreign_language`, `translation_failed`, `tts_failed`, `fit_terminal`, `user_skip` |

- `PAUSED` occurs only with `current_stage` = `CAST_REVIEW` or `TRANSLATION_REVIEW`.
- Remote queueing, setup, saved-checkpoint handoff and import waits are tracked on the batch; they do not introduce a canonical stage or a human-review pause.
- `COMPLETED` only if every hard check passes (§12.1); soft-check failures add warnings and `needs_review` flags.
- `SKIPPED` marks an optional stage that is switched off (`TRANSLATION_REVIEW` when `pause_after_translation=false`).

### 7.2 Tables

| Table | Fields |
| --- | --- |
| `Job` | id, status, current_stage, progress, source_type (`upload | url`), source_url (nullable), original_filename, source_sha256, source_language, target_language, consent_confirmed, idempotency_key, config_snapshot JSON, background_mode, audio_stream_index, audio_offset_s, pause_after_translation, cast_review_mode (`human | auto`), error_type, error_message, warnings JSON, metadata JSON, created_at, updated_at |
| `StageRun` | id, job_id, stage, attempt, status, input_hash, effective_config JSON, worker_id, heartbeat_at, provider_pid, started_at, finished_at, error_type, error_message, stderr_path, metrics JSON |
| `RemoteBatch` | batch_id, job_id, stage_run_id, schema_version, snapshot_hash, input_manifest_sha256, result_manifest_sha256 (nullable), execution_host, remote_run_id/version (nullable), status, submitted_at, remote_started_at, remote_finished_at, imported_at, timeout_s, transfer/setup/queue metrics JSON, cancellation state. Remote PID values are scoped to this execution identity. |
| `RemoteCopy` | id, batch_id, platform, remote_object_id/version, kind (`input_dataset`, `notebook`, `output_version`), cleanup_status, cleanup_requested_at, deletion_confirmed_at, retention_note. Purge retains only the minimal non-content cleanup tombstone needed for unresolved external copies (§6.7). |
| `Artifact` | id, job_id, stage_run_id, kind (`source`, `audio`, `stem`, `analysis`, `transcript`, `diarization`, `segments`, `embeddings`, `review_clip`, `reference`, `conditioning`, `translations`, `tts_segment`, `fit_segment`, `mix`, `video_mp4`, `video_mkv`, `srt`, `report`, `manifest`), name (unique per job), path, sha256, size, downloadable, created_at |
| `Segment` | id, job_id, idx, speaker_id, src_start, src_end, src_text, src_words JSON, language, language_confidence, asr_confidence, avg_logprob, no_speech_prob, is_overlap, assignment_overlap, speaker_cos, speaker_margin, speaker_confidence, flags JSON, available_s, hard_limit_s, tgt_text, tts_text, tgt_budget_chars, rewrite_count, dub_status, skip_reason, voice_id, seed, tts_attempts, drift_cos, seg_hash, tts_path, gen_dur, final_dur, fit_method, placement_start, ripple_delay_s, needs_review, warnings JSON |
| `SpeakerProfile` | id, job_id, speaker_label, display_name, status (`active | minor | ignored | merged`), merged_into, speech_seconds, segment_count, gender, gender_confidence, voice_id, reference_segment_ids JSON, reference_quality, similar_to JSON |
| `SpeakerOverride` | id, job_id, seq, action (`merge | split | rename | ignore | set_gender | set_voice | set_speaker_count`), payload JSON, created_at |
| `SegmentOverride` | id, job_id, segment_id, seq, field (`tgt_text | skip | regenerate`), value JSON, created_at |
| `Voice` | voice_id, job_id, speaker_id, source (`cloned | fallback_bank`), provider, model_lock_id, reference_path, reference_sha256, conditioning_path, conditioning_sha256, seed_list JSON, exaggeration, cfg_weight, voice_cps, audition_score, fallback_reason, created_at. Immutable. |
| `Metric` | id, job_id, stage, name, value, unit, created_at (processing time, CPU time, accelerator time, peak memory, model ids, WER, drift, LUFS) |

---

## 8. Pipeline stages

### 8.0 Canonical stage list

`Job.current_stage`, `StageRun.stage`, the API and the UI use exactly these names, in this order.

| # | Stage | Does | Provider processes | Main outputs |
| --- | --- | --- | --- | --- |
| 1 | `INGESTING` | Upload or URL, probe, limits, track choice | — (yt-dlp, ffprobe) | `source/` |
| 2 | `EXTRACTING_AUDIO` | Track, offset, downmix, resample | — (ffmpeg) | `audio/` |
| 3 | `SEPARATING_AUDIO` | Dialogue and background stems | separation | `separation/` |
| 4 | `DETECTING_SPEECH` | VAD on original and stems, audio events, separation metrics | vad, audio_events | `analysis/` |
| 5 | `TRANSCRIBING` | VAD-gated ASR, hallucination filters, language ID | asr | `transcription.json` |
| 6 | `ALIGNING_WORDS` | Word timestamps | alignment | `aligned.json` |
| 7 | `DIARIZING` | Whole-file diarization | diarization | `diarization/` |
| 8 | `BUILDING_SEGMENTS` | Words → speakers → segments, flags, timing slots | — | Segment rows |
| 9 | `BUILDING_SPEAKER_PROFILES` | Embeddings, confidence, proposals, gender, review clips | embedding, gender | `speakers/` |
| 10 | `CAST_REVIEW` | Pause for human cast review | — | SpeakerOverride rows |
| 11 | `EXTRACTING_REFERENCES` | Top-3 candidate references per actor | — (optional denoise provider) | `voices/*/candidates/` |
| 12 | `AUDITIONING_VOICES` | Audition; canonical reference or bank voice | tts (+ QC embedder) | `voices/*/audition/` |
| 13 | `REGISTERING_VOICES` | Immutable Voice rows, cached conditioning | tts | `voices/*/reference`, `conditioning` |
| 14 | `TRANSLATING` | Budgeted translation through per-model prompt adapters | translation; opus-mt fallback | Segment rows |
| 15 | `TRANSLATION_REVIEW` | Optional pause | — | SegmentOverride rows |
| 16 | `GENERATING_TTS` | Synthesis with drift gate | tts (+ QC embedder) | `tts/` |
| 17 | `FIT_AND_PLACE` | Timing (§9), batched rewrite rounds | translation, tts | `fit/` |
| 18 | `MIXING_AUDIO` | Background mode, assembly, loudness, ducking | — (numpy, ffmpeg) | `mix/` |
| 19 | `RENDERING_VIDEO` | Mux, metadata, subtitles | — (ffmpeg) | `output/` |
| 20 | `VALIDATING` | Hard and soft checks, report | asr (WER sample) | `output/report` |

### 8.1 INGESTING

1. Upload: stream to `source/source.<ext>` (extension from the probed container, never from the user's filename); compute sha256 while streaming; enforce `MAX_UPLOAD_GB`.
2. URL: `http(s)` only. Resolve DNS and block private, loopback, link-local, CGNAT and unique-local ranges. Run yt-dlp as a subprocess with timeout, `--no-playlist`, an extractor allowlist (`URL_EXTRACTORS`); fetch metadata first (duration check), then download; prefer `avc1` + `mp4a` formats. Log the yt-dlp version at startup; warn if it is older than 60 days. Known limitation: pre-resolution checks do not cover redirects or DNS rebinding; acceptable while the API binds to localhost.
3. Probe with ffprobe. Duration > `MAX_VIDEO_MINUTES` → `Fatal` with a readable error, before any other compute (edge case 51). No audio stream → `Fatal` (edge case 5).
4. Audio track (edge case 50): `audio_stream_index` if given; else the stream whose language tag matches the source language (`tr`/`tur`); else the default-disposition stream; else the first. Record the choice and the reason on the job.
5. `consent_confirmed` must be true. Idempotency key = sha256(source sha256 or normalized URL + languages + config snapshot hash). A duplicate returns the existing job (edge case 35).

### 8.2 EXTRACTING_AUDIO

1. Start offset (edge case 49): read `start_time` of the selected audio and video streams; pad or trim the start so that t = 0 equals the first video presentation time; store `audio_offset_s`.
2. Downmix (edge case 50): more than 2 channels → stereo using explicit ITU-R BS.775 coefficients (center −3 dB into both channels, surrounds −3 dB, LFE dropped). Record the source layout.
3. Write `source_48k` (stereo float32) and `source_16k_mono`. Measure the integrated loudness of `source_48k` and store it as a `Metric` (`source_lufs`); it is also the master loudness target (§10.6). Integrated loudness < `QUIET_LUFS` (default −40 LUFS) → warning plus a normalized copy used only for ASR (edge case 6).

### 8.3 SEPARATING_AUDIO

1. Provider's chunked inference with overlap for long audio. Outputs `dialogue` and `background` (music + effects) at 48 kHz.
2. Separation failure → warning; the job continues and `MIXING_AUDIO` uses a mode without stems (edge case 28).

### 8.4 DETECTING_SPEECH

1. Silero VAD on the original, dialogue and background (16 kHz mono).
2. Audio-event tagging: singing, music, laughter, crying, screaming, sighs.
3. Separation metrics: `speech_in_background` (VAD speech seconds on the background stem ÷ on the original), `background_in_dialogue` (dialogue-stem energy where the original has no speech), `dialogue_coverage` (share of original speech present in the dialogue stem).

### 8.5 TRANSCRIBING

1. Input per `ASR_INPUT`. Transcribe only VAD speech regions (merged, padded 0.2 s, windows ≤ 30 s), `condition_on_previous_text=False`, fixed source language. Decoding is deterministic: temperature 0 only, with no temperature fallback. Checkpoint per window.
2. Second pass: each VAD speech region of ≥ 0.6 s that first-pass segments cover < 30% is transcribed again on its own, with the same settings.
3. Hallucination filters (edge case 18), on both passes; flagged segments are never dubbed: `no_speech_prob > 0.6` together with `avg_logprob < −1.0`; `compression_ratio > 2.4`; repeated n-grams; blacklist phrases (item 4); < 50% overlap with VAD speech. Second-pass segments must also have `avg_logprob ≥ −0.8` and `no_speech_prob ≤ 0.5`. All thresholds are configurable.
4. Blacklist: `config/hallucination_blacklist.<lang>.txt` (for Turkish, subtitle-credit phrases Whisper emits on silence). The segment text and each phrase are normalized the same way: for Turkish, Turkish-aware casefolding first (`İ→i`, `I→ı`), then lowercase, then strip punctuation. A phrase matches only as a whole word sequence. The bare phrase "altyazı" matches only in segments of ≤ 4 words.
5. Language ID (edge case 48): for segments ≥ 1.0 s, detect the language. If the top language is not the source language and its probability ≥ `LID_MIN_CONF`, flag `foreign_language` and re-transcribe that segment in the detected language for the record. Never force-transcribe it as the source language. With `FOREIGN_SPEECH_POLICY=keep_original` (default) the segment is not dubbed. Shorter segments inherit the language of their neighbours.
6. Persist all confidences.

### 8.6 ALIGNING_WORDS

1. WhisperX `align()` with the source-language alignment model if its license passes the gate; otherwise use Whisper word timestamps.
2. Words the aligner cannot time (digits, symbols) take Whisper timestamps, or are interpolated between neighbours.
3. Timestamp sanity (edge case 19): start < end, monotonic, within media duration; clamp and flag violations.

### 8.7 DIARIZING

1. Whole-file community-1 on `DIARIZATION_INPUT`; regular and exclusive diarization; RTTM; per-speaker embeddings if the pipeline exposes them. Use the remote CUDA backend with the validated remote CPU fallback; no local MPS execution in this profile.
2. Failure: retry. Out of memory → chunked diarization with embedding reconciliation (edge case 31). Still failing: single speaker with a warning only if `ALLOW_SINGLE_SPEAKER_FALLBACK=true`; otherwise the job fails.
3. If cast review recorded `set_speaker_count` (§3.1 item 4), diarization runs with `num_speakers` set to that count. The count is part of this stage's input hash.

### 8.8 BUILDING_SEGMENTS

1. Assign each word to the exclusive-diarization speaker with maximum overlap. Words with no overlap → nearest turn within 0.5 s; otherwise speaker `unknown` and flagged. Flip smoothing: a run of another speaker's words shorter than `FLIP_S` (default 0.5 s), lying between two runs of one speaker, takes that speaker.
2. Split at speaker changes. Merge same-speaker fragments when the gap is < 0.35 s and no sentence end intervenes. Cap at 12 s (split at punctuation, else at the largest word gap).
3. Fragment merge: a segment shorter than `MIN_SEG_S` (default 1.0 s) merges into an adjacent same-speaker segment (the previous one first) when the gap is < `FRAGMENT_GAP_S` (default 1.0 s), even across a sentence end, as long as the result stays within the 12 s cap. A short segment that cannot merge stays a segment of its own if it lasts ≥ 0.3 s or is a complete short utterance ("Evet", "Ne?") (edge case 23); other fragments under 0.3 s are dropped and flagged. Complete short utterances are therefore never dropped: they stay a segment of their own or become part of the merged segment.
4. `assignment_overlap` = share of the segment covered by the assigned speaker's exclusive turns. `is_overlap` = another speaker's regular turn covers > 20% of the segment (edge case 15).
5. Not dubbed (`KEPT_ORIGINAL`): hallucination flags; singing (singing events cover > 50% of the segment; edge case 46); `foreign_language` under the default policy; speaker `unknown` with low ASR confidence; background, TV and crowd voices (low `assignment_overlap` and speech also present on the background stem → `low_confidence`; edge cases 16, 17).
6. Compute each segment's `next_speech`, `hard_limit_s` and `available_s` (§9); translation budgets use them.

### 8.9 BUILDING_SPEAKER_PROFILES

§3.1 items 2–3, gender (§3.4), cast-review clips. Speakers with < 2 s of clean speech get `status = minor`.

### 8.10 CAST_REVIEW

§3.1 items 4–6.

### 8.11 EXTRACTING_REFERENCES

§3.2 item 2. Actors with `status = ignored` get no references.

### 8.12 AUDITIONING_VOICES

§3.2 items 3–4.

### 8.13 REGISTERING_VOICES

§3.2 item 5.

### 8.14 TRANSLATING

1. Dubbable segments only. Group consecutive segments of one speaker with gaps < 1 s into utterances (≤ 6 segments each).
2. The translation provider always returns translations keyed by segment id, but each model's adapter chooses its own prompt format:
   - TranslateGemma is not forced into keyed JSON. It translates each segment separately with its native prompt and the segment's character budget. Whether it also gets context lines (the previous 3 and next 1 source sentences) is decided in Phase 0 (§19 item 8).
   - Keyed JSON stays available for instruct models (for example the rewriter): the utterance, the previous 3 and next 1 source sentences, the glossary and a character budget per segment, with output JSON keyed by segment id.
   - The glossary (job glossary plus detected names and numbers) is enforced by validation (item 4), whether or not the adapter puts it in the prompt.
3. Budget: `tgt_budget_chars = floor(available_s × voice_cps × 0.95)`, with `voice_cps` from the actor's `Voice`.
4. Validate: every segment id has a translation (for keyed JSON: the JSON parses and every id is present), no text is empty, digits are preserved, glossary names are present. Also rejected: multi-line output; bullets; commentary phrases (for example "literally", "this phrase"); length > 2 × the source length + 15 characters; output in which ≥ 50% of the words are source words (untranslated); lowercase words containing ç, ğ, ı, ö, ş or ü (Turkish letters left in the output; capitalized names are allowed). Characters outside the TTS character set are normalized or stripped (edge case 25). On failure: retry once → translate per segment with context (adapters that group segments) → opus-mt → `KEPT_ORIGINAL` with `translation_failed`, keeping the source text (edge case 24).
5. `tgt_text` = display and subtitle text (numbers as digits). `tts_text` = text for speech (numbers as words, abbreviations expanded).

### 8.15 TRANSLATION_REVIEW

If `pause_after_translation`: job `PAUSED`; the user edits `tgt_text` or skips segments (SegmentOverride rows) and resumes. Otherwise the stage is `SKIPPED`.

### 8.16 GENERATING_TTS

1. §3.2 items 6–8.
2. `tts_text` longer than `TTS_MAX_CHARS` (from Phase 0) is split at sentence boundaries and joined with 80 ms gaps.
3. Silence trim before fitting: leading and trailing audio below −35 dB relative to the clip's peak is cut, keeping 40 ms on each side. `gen_dur` is the trimmed duration.
4. Duration sanity: `gen_dur` outside [0.4, 2.0] × expected duration (`len(tts_text) / voice_cps`) counts as a failed attempt (babble or truncation) and moves to the next seed.
5. No usable attempt after all seeds → `KEPT_ORIGINAL` with `tts_failed` and `needs_review` (edge case 26).
6. Results are checkpointed per segment.

### 8.17 FIT_AND_PLACE

§9.

### 8.18 MIXING_AUDIO

§10.

### 8.19 RENDERING_VIDEO

§11.

### 8.20 VALIDATING

§12.

---

## 9. Timing and fitting

Per segment:

| Term | Definition |
| --- | --- |
| `src_dur` | `src_end − src_start` |
| `next_speech` | Start of the earliest speech after `src_end`, from any other segment (dubbed or kept original) or any VAD speech region on the original. Segments that overlap this one in the source are excluded: source overlaps are reproduced, not avoided. Last segment: media end. |
| `guard` | 0.12 s |
| `hard_limit_s` | `next_speech − guard − src_start`; never crossed |
| `available_s` | `min(hard_limit_s, 1.25 × src_dur)` |
| `r` | `gen_dur / available_s` |

Rules:

1. `r ≤ 1.0`: accept. Place at `src_start`; pad with silence; never slow speech down. `fit_method = none`.
2. `1.0 < r ≤ 1.10`: FFmpeg `atempo = r`. `fit_method = tempo`.
3. `r > 1.10`: rewrite rounds. All such segments go in one batch to `rewrite_shorter` with budget `floor(available_s × voice_cps × 0.9)`, then one TTS batch regenerates them (drift gate applies); recompute `r`. At most 2 rounds. Then apply rule 1 or 2, or `atempo` up to 1.25 if `r ≤ 1.25`. `fit_method = rewrite` or `rewrite+tempo`.
4. Still `r > 1.25` after the rounds: `atempo = 1.25`. If the result ends before `hard_limit_s` (extended by rule 5b where it applies), it overflows into the following silence with a 150 ms fade-out: `fit_method = overflow`, `needs_review = true`. Otherwise apply `FIT_TERMINAL_POLICY`: `truncate` (default) cuts at `hard_limit_s` with a 150 ms fade-out (`fit_method = truncated`, `needs_review = true`); `keep_original` sets `KEPT_ORIGINAL` with `fit_terminal`.
5. `gen_dur < 0.5 × src_dur`: keep as is, placed at `src_start` (edge case 22).
5a. **Short lines** (`src_dur < 1.0 s`): the `atempo` cap in rules 3–4 is 1.5 instead of 1.25, and the clip may start up to 0.3 s before `src_start` (pre-roll), only into silence after the previous speech end + `guard` and only as much as it needs. Pre-roll adds to both `available_s` and `hard_limit_s`.
5b. **Ripple**: when a segment still does not fit after rules 3–4 (at the `atempo` cap it would end after its `hard_limit_s`), then, before rule 4 chooses overflow or the terminal policy, the next dubbed segment may start up to `RIPPLE_MAX_S` (default 0.25 s) after its own placement start, only as much as needed, and only if that delayed segment still ends before its own `hard_limit_s`. The current segment's `hard_limit_s` grows by the same delay. One level only: a delayed segment cannot delay another. Only a dubbed segment can be delayed; kept-original audio and original VAD speech never move, so ripple applies only when the next dubbed segment sets the current segment's `hard_limit_s`. The delay is stored as `ripple_delay_s` on the delayed segment.
6. Never overwrite later dialogue: rule 5b moves a later dubbed line, it never overwrites it. Never use the `rubberband` filter. Never change video timing.

Each rewrite round is one translation process call plus one TTS process call; the round number is part of the stage input hash. Persist `gen_dur`, `final_dur`, `fit_method`, `rewrite_count`, `tts_attempts`, `placement_start`, `ripple_delay_s`. All thresholds live in config: initial values from Phase 0, checked on fixtures in Phase 6, tuned on golden clips in Phase 11.

---

## 10. Mixing

1. **Background mode**, chosen in this stage because it needs the final segment spans. `BACKGROUND_MODE=auto` picks the least destructive mode that passes; the choice is stored on the job. One mode per job.

   | Mode | Background | Chosen when |
   | --- | --- | --- |
   | `separated` | Background stem | Separation succeeded, `speech_in_background ≤ SEP_MAX_SPEECH_IN_BG` and `dialogue_coverage ≥ SEP_MIN_DIALOGUE_COVERAGE` |
   | `speech_mask_ducked_original` | Original mix, attenuated by `MASK_DUCK_DB` (12–20 dB, default 15) under a smoothed mask of the dubbed spans | `separated` fails its thresholds, or separation failed |
   | `attenuated_original` | Original mix at −`ATTEN_DB` (default 12 dB), except kept-original spans | Only when forced by config |

2. **Original dialogue restore** (`separated` mode only):
   - Kept-original segments (any `skip_reason`) and ignored speakers: dialogue stem at 0 dB over the segment span, 50 ms fades.
   - Non-verbal lay-back (edge case 47), speech-aware: dialogue stem at `NONVERBAL_GAIN_DB` (default −6 dB) outside dubbed spans, excluding `DUB_SPAN_MARGIN` (default 100 ms) around each dubbed span, with 20 ms fades, but only where VAD on the dialogue stem hears no speech or the audio-event tagger hears a non-verbal sound (§8.4). VAD speech that no dubbed or kept-original segment covers (untranscribed source speech) is muted. The muted seconds and the speech coverage (§12.2 SC7) are stored as metrics.
   - Inside dubbed spans the dialogue stem is fully removed (tested for Turkish leakage).
   - In the two original-mix modes the original dialogue is already present; ducking applies only to dubbed spans, so kept-original regions stay at their original level.
3. **Dialogue assembly** in blocks of `BLOCK_SECONDS` (default 300) with 2 s crossfaded overlap; within a block, per-speaker tracks are summed (overlaps are mixed, never serialized; edge case 15); every clip gets 10–20 ms fades (edge case 30). Blocks are concatenated, or memory-mapped. Full-length multi-track audio is never held in RAM; a 90-minute stereo 48 kHz float32 track is about 2 GB.
4. **Loudness match**: each clip is gain-matched to the original dialogue loudness over the same span (short-term LUFS; spans < 400 ms use RMS), clamped to ±12 dB. Whispers stay quiet, shouts stay loud.
5. **Ducking**: background ducked under dubbed dialogue with FFmpeg `sidechaincompress`, in `separated` mode only (the other modes are already attenuated; no double ducking).
6. **Master**: two-pass `loudnorm` with `linear=true` to the original program's integrated loudness (`source_lufs`, §8.2) and `TRUE_PEAK_TARGET_DBTP` (default −2.0), so switching between the dubbed and original tracks keeps the same loudness. If the original's loudness gives no result, or is below `QUIET_LUFS` (default −40 LUFS, §8.2), the target is `LOUDNESS_FALLBACK_LUFS` (default −16); below `QUIET_LUFS` a warning also says that the original was unusually quiet. The true-peak target is the same in both cases. The effective target and its source (`original | fallback`) are stored in the report. If the second pass reports `normalization_type` other than `linear`, apply a static gain plus a true-peak limiter instead. Verify no clipping (edge case 29).
7. Background stereo is preserved; dialogue sits near the center.

---

## 11. Render

1. Video stream-copied; never re-encoded by default. MP4 when the video codec is in `MP4_COPY_CODECS` (default `h264, hevc, av1, vp9`; confirmed in Phase 0); otherwise MKV. HEVC video in MP4 is written with the `hvc1` sample entry (`-tag:v hvc1`) for Apple players. An explicit, logged H.264 transcode is the only permitted video re-encode.
2. Audio track 0: dubbed mix, native AAC 192 kb/s, default disposition, language = target (`eng`), title "English (AI-dubbed)".
3. Audio track 1: the original selected audio stream, stream-copied (AAC if copying fails), language = source (`tur`), title "Original".
4. Subtitles: target language, `mov_text` in MP4, SRT in MKV; also written as a separate SRT file.
5. Global metadata: `comment` = "AI-dubbed; synthetic voices", plus the TTS model id.
6. Audio track 0 starts at the same presentation time as the video (edge case 49).
7. `-movflags +faststart` for MP4. FFmpeg stderr is captured on failure; the job fails with a readable message and is never `COMPLETED`.
8. Outputs are registered as `Artifact` rows (`video_mp4 | video_mkv`, `srt`, `report`).

---

## 12. Validation

### 12.1 Hard checks (any failure → job `FAILED`)

| # | Check | Edge case |
| --- | --- | --- |
| H1 | ffprobe: valid container, ≥ 1 video and ≥ 1 audio stream | 44 |
| H2 | Track 0 not silent: mean volume > −50 dB | 44 |
| H3 | Track 0 true peak ≤ −1.0 dBTP, measured on the decoded track | 29 |
| H4 | Audio and video durations within 0.5 s | 45 |
| H5 | Every segment not `KEPT_ORIGINAL` has placed audio | 26 |
| H6 | End-of-video sync: cross-correlate the background component of track 0 with track 1 over the last 60 s with enough energy; lag ≤ 45 ms | 49 |

### 12.2 Soft checks (warning + `needs_review`)

| # | Check |
| --- | --- |
| SC1 | Integrated loudness within 1.5 LU of the effective target (§10.6) |
| SC2 | WER ≤ 25%: re-transcribe a random 10% sample (≥ 20 segments) of placed clips and compare with `tts_text`, both through Whisper's English text normalizer |
| SC3 | Drift gate pass rate ≥ 95% of gate-eligible segments; per-speaker standard deviation of `drift_cos` |
| SC4 | Share of segments with tempo > 1.10× ≤ 15% |
| SC5 | Similar-voice warnings, bank-voice reuse, actors on bank voices |
| SC6 | Watermark detectable in track 0 (only if Phase 0 shows the detector survives processing) |
| SC7 | Speech coverage ≥ 75% (initial threshold, calibrated later): (dubbed + kept-original + non-verbal speech seconds) ÷ VAD speech seconds, using VAD on the dialogue stem (on the original when there is no stem) |

§2 uses SC2–SC4 as pass criteria on golden clips.

### 12.3 Report

`output/report.<h>.json`, also served by `GET /api/jobs/{id}/report`: every check result, metrics, `background_mode`, `cast_review_mode`, model ids and lock revisions, effective configs, per-stage processing time, CPU time, accelerator time where measurable, peak memory, warnings. Include the recorded local/remote hardware, batch/run/version and manifest identities, setup/model-download/queue/upload/download times, human-review exclusion, total wall-clock and remote cleanup state. Missing timing components make an end-to-end speed claim unverified; never silently treat them as zero. Cost metrics are also stored in `Metric`.

---

## 13. API

Binds to `127.0.0.1` by default. No authentication in this release; do not expose the port. Clients poll status every 2 s.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/jobs` | Create: multipart file **or** `source_url`; `source_language`, `target_language`, `consent_confirmed=true` (required), `pause_after_translation`, `audio_stream_index`, `glossary`. A duplicate returns the existing job. |
| GET | `/api/jobs` | List jobs (status, current_stage, progress) |
| GET | `/api/jobs/{id}` | Job detail |
| DELETE | `/api/jobs/{id}` | Cancel, purge local files/embeddings/references/job state, and return remote cleanup status or a minimal outstanding-cleanup receipt (§6.7). Never claim immediate remote erasure. |
| POST | `/api/jobs/{id}/retry` | Optional `from_stage`; default = first stage without verified outputs |
| POST | `/api/jobs/{id}/cancel` | Cancel |
| POST | `/api/jobs/{id}/resume` | Leave `PAUSED` (`CAST_REVIEW` or `TRANSLATION_REVIEW`) |
| GET | `/api/jobs/{id}/stages` | StageRun list |
| GET | `/api/jobs/{id}/cast` | Cast-review data: speakers, clips, similarity matrix, proposals, overrides |
| PUT | `/api/jobs/{id}/cast` | Replace the override list (`merge`, `split`, `rename`, `ignore`, `set_gender`, `set_voice`, `set_speaker_count`). `set_speaker_count` follows the rule in §3.1 item 4. |
| GET | `/api/jobs/{id}/speakers` | Speaker profiles and voices |
| GET | `/api/jobs/{id}/segments` | Segments (paged) |
| PATCH | `/api/jobs/{id}/segments/{sid}` | Edit `tgt_text` or skip. Voice cannot be changed per segment (use `set_voice` per actor). |
| POST | `/api/jobs/{id}/segments/{sid}/regenerate` | Record a regenerate override (next seed), then run from `GENERATING_TTS`; unchanged segments are reused by `seg_hash` |
| GET | `/api/jobs/{id}/artifacts` | Downloadable `Artifact` rows |
| GET | `/api/jobs/{id}/download` | Primary dubbed video |
| GET | `/api/jobs/{id}/download/{artifact_name}` | Download by name, looked up in the `Artifact` table; paths are never accepted |
| GET | `/api/jobs/{id}/report` | Validation report |
| POST | `/api/jobs/{id}/batches` | Export an eligible stage snapshot and register its manifest; return the batch id and downloadable bundle. No automatic external upload in the initial manual workflow. |
| GET | `/api/jobs/{id}/batches` | Batch manifests, remote run/version identities, execution and cleanup status, timing components |
| POST | `/api/jobs/{id}/batches/{batch_id}/remote-run` | Record the notebook/run/version used for the exported snapshot; credentials are never part of the request bundle |
| POST | `/api/jobs/{id}/batches/{batch_id}/import` | Validate uploaded result bundle and current snapshot, then publish/import atomically; stale/cancelled results rejected, repeated imports idempotent |

Segment edits are applied by a run starting at the earliest affected stage (`retry` with `from_stage`, or automatically by `regenerate`). Mixing, render and validation rerun afterwards.

Equivalent CLI batch operations are required before the UI. Cleanup receipts remain inspectable after job purge; local cancellation/deletion and remotely confirmed status must be distinguishable. Direct Kaggle submission/status integration is added only after the manual batch path is verified and uses the same validation boundary.

---

## 14. UI

- Job form: file upload (primary) or URL, consent checkbox, language selectors, "pause after translation" toggle.
- Job list (reachable again after closing the browser).
- Job page: `status`, `current_stage`, progress per stage using the §8.0 names, errors and warnings.
- Batch handoff: export inputs, record the private notebook run, import returned results, show remote queue/run state and saved-checkpoint progress. Explain what will be uploaded and require the existing rights/consent preflight. Do not present queue/handoff waits as human review or show a remote deletion as complete before confirmation.
- Cast review screen (job `PAUSED` at `CAST_REVIEW`): per speaker 3 clips, segment count, speech seconds, gender with confidence (editable), similarity-matrix heatmap, proposals; merge, split, rename, ignore, set gender, set speaker count (once other edits exist, only through a reset, after telling the user the edits will be discarded; §3.1 item 4); "Confirm cast" resumes.
- Speakers table: display name, gender with confidence, voice source (`cloned | fallback_bank`), audition score, segment count, reference preview, similar-voice warning; change voice per actor.
- Segment table: source text, translation, `dub_status` and `skip_reason`, `fit_method`, `drift_cos`, `needs_review`, audio preview; edit text, skip, regenerate. In edit mode it serves the `TRANSLATION_REVIEW` pause.
- Player: original vs dubbed (track switch).
- Downloads: video, SRT, report.

---

## 15. Edge cases

Every case maps to at least one test in `tests/edge_cases/`.

| # | Case | Handling | Test |
| --- | --- | --- | --- |
| 1 | Invalid URL | 422 with readable error (§8.1) | `test_input.py::test_ec01_invalid_url` |
| 2 | Unsupported URL | Scheme, extractor and IP-range checks; readable error | `test_input.py::test_ec02_unsupported_url` |
| 3 | Private or unavailable video | yt-dlp error mapped to a readable `Fatal` | `test_input.py::test_ec03_unavailable_video` |
| 4 | Download failure | `Retryable` with backoff, then readable error | `test_input.py::test_ec04_download_failure` |
| 5 | No audio | `Fatal` at `INGESTING` | `test_audio_quality.py::test_ec05_no_audio_stream` |
| 6 | Very quiet audio | Warning; normalized ASR copy | `test_audio_quality.py::test_ec06_quiet_audio` |
| 7 | Mostly music | VAD gating; few segments; background kept | `test_audio_quality.py::test_ec07_mostly_music` |
| 8 | One speaker | Works without forced splits | `test_speakers.py::test_ec08_single_speaker` |
| 9 | Many speakers | Registry scales; bank reuse warning | `test_speakers.py::test_ec09_many_speakers` |
| 10 | Same speaker throughout | One `voice_id` on every segment of the actor | `test_speakers.py::test_ec10_voice_consistent_across_video` |
| 11 | Speaker appears once | `minor` → per-actor bank voice | `test_speakers.py::test_ec11_one_time_speaker` |
| 12 | Similar voices | Similarity warning and merge proposal in cast review | `test_speakers.py::test_ec12_similar_voices_flagged` |
| 13 | Gender uncertain | `unknown` → neutral bank voice if needed; never fails | `test_speakers.py::test_ec13_gender_unknown` |
| 14 | Insufficient clean reference | Best shorter candidate; audition fail → per-actor bank voice | `test_speakers.py::test_ec14_insufficient_reference` |
| 15 | Simultaneous speech | `is_overlap`; separate tracks mixed at timestamps | `test_speakers.py::test_ec15_overlap_mixed_not_serialized` |
| 16 | Background TV or radio voices | `low_confidence` or ignored in cast review → kept original | `test_audio_quality.py::test_ec16_background_tv_voices` |
| 17 | Crowd speech | As 16 | `test_audio_quality.py::test_ec17_crowd_speech` |
| 18 | Whisper hallucination | Filters (§8.5); never dubbed | `test_audio_quality.py::test_ec18_hallucination_filtered` |
| 19 | Incorrect timestamps | Sanity checks, clamping, interpolation (§8.6) | `test_text.py::test_ec19_timestamp_sanity` |
| 20 | Translation much longer | Budgeted prompt and rewrite rounds (§8.14, §9) | `test_text.py::test_ec20_translation_too_long` |
| 21 | TTS longer than slot | §9 rules 2–4 | `test_tts_timing.py::test_ec21_tts_longer_than_slot` |
| 22 | TTS much shorter | §9 rule 5 | `test_tts_timing.py::test_ec22_tts_much_shorter` |
| 23 | Very short utterances | §8.8 rule 3 | `test_text.py::test_ec23_short_utterances_kept` |
| 24 | Empty translation | Retry → per segment → opus-mt → kept original | `test_text.py::test_ec24_empty_translation` |
| 25 | Unsupported characters | Normalized to the TTS character set | `test_text.py::test_ec25_unsupported_characters` |
| 26 | TTS failure | Seed attempts → `KEPT_ORIGINAL` + `needs_review` | `test_tts_timing.py::test_ec26_tts_failure` |
| 27 | Voice cloning fails for one actor | Whole actor uses a bank voice, decided before bulk TTS | `test_tts_timing.py::test_ec27_cloning_fails_actor_fallback` |
| 28 | Separation fails | Background-mode ladder (§10) | `test_mix_render.py::test_ec28_separation_failure_fallback` |
| 29 | Clipping | True-peak target and limiter; H3 | `test_mix_render.py::test_ec29_no_clipping` |
| 30 | Clicks at boundaries | Fades on every clip | `test_mix_render.py::test_ec30_segment_fades` |
| 31 | Long videos | Whole-file diarization; chunked ASR; block mixing; chunked diarization only after failure or out-of-memory | `test_resources.py::test_ec31_long_video_strategy` |
| 32 | Large temporary files | Per-attempt temp dirs, cleanup policy | `test_resources.py::test_ec32_temp_cleanup` |
| 33 | Worker crash | Reconcile recorded remote run before reclaim/resubmission; kill only same-host orphans; no duplicate GPU batch | `test_resilience.py::test_ec33_worker_crash_reclaim` |
| 34 | Restart after partial completion | Resume from verified stage/segment outputs; after session loss use saved/imported checkpoints and redo only unrecoverable work | `test_resilience.py::test_ec34_resume_partial` |
| 35 | Duplicate submission | Idempotency key returns the existing job | `test_input.py::test_ec35_duplicate_submission` |
| 36 | Browser closed | Jobs run in the worker; `GET /api/jobs` | `test_input.py::test_ec36_job_survives_client_disconnect` |
| 37 | Disk full | Disk guard fails early | `test_resources.py::test_ec37_disk_guard` |
| 38 | Out of memory | `NeedsSmallerConfig` → `OOM_BACKOFF`, incl. SIGKILL mapping | `test_resources.py::test_ec38_oom_backoff_ladder` |
| 39 | Model download failure | `doctor`; readable error | `test_environment.py::test_ec39_model_download_failure` |
| 40 | Missing Hugging Face token | `doctor` lists missing gates; readable error | `test_environment.py::test_ec40_missing_hf_token` |
| 41 | Model version changes | Lock revision or hash mismatch refuses to load | `test_environment.py::test_ec41_lock_hash_mismatch` |
| 42 | FFmpeg unavailable | `doctor` and startup check | `test_environment.py::test_ec42_ffmpeg_missing` |
| 43 | Corrupt intermediate | Manifest check invalidates the stage and downstream | `test_resilience.py::test_ec43_corrupt_artifact_invalidates_downstream` |
| 44 | Invalid or missing audio in output | H1, H2 | `test_mix_render.py::test_ec44_output_audio_validated` |
| 45 | Audio/video duration mismatch | H4 | `test_mix_render.py::test_ec45_av_duration_match` |
| 46 | Songs and lyrics | Singing detected → not dubbed, original kept | `test_content.py::test_ec46_singing_not_dubbed` |
| 47 | Laughs, cries, sighs, screams | Dialogue-stem lay-back outside dubbed spans (§10.2) | `test_content.py::test_ec47_nonverbal_layback_no_leak` |
| 48 | Mixed-language speech | Per-segment language ID; kept original by default | `test_content.py::test_ec48_foreign_language_kept` |
| 49 | Audio start offset | Offset applied (§8.2, §11); H6 | `test_content.py::test_ec49_audio_start_offset_sync` |
| 50 | Multiple audio tracks or 5.1 | Track selection and ITU downmix; recorded; overridable | `test_content.py::test_ec50_track_selection_and_downmix` |
| 51 | Duration over `MAX_VIDEO_MINUTES` | Fails at `INGESTING` before compute | `test_input.py::test_ec51_duration_limit` |

---

## 16. Testing

### 16.1 Levels and markers

- Unit and integration tests run on CPU with mock providers (mocks only in `tests/`).
- Marker `models`: loads real models in bounded remote runs (run manually with eligible inputs). Marker `long`: media ≥ 5 minutes. Default local run: `uv run pytest -m "not models and not long"`; it requires no local model files or ML setup.
- Real-model smoke tests use the smallest model variants.

### 16.2 Synthetic fixture

`scripts/make_fixture.py` generates it (commit the script, not the output) with FFmpeg `lavfi`:

- Turkish female and male voices that return later, an overlap, silences, very short utterances, one English sentence (edge case 48).
- Synthetic background music made with `lavfi` (no downloaded music).
- Variants: audio start offset (edge case 49); 5.1 with two language-tagged audio tracks (edge case 50).
- Turkish speech comes from Chatterbox Multilingual in Turkish (MIT), using license-cleared bank voices (§3.3) as references. English speech from Kokoro (Apache-2.0).
- Fixture speech generation runs remotely and returns verified artifacts for local CPU tests; fixture generation does not authorize local model execution or unverified bank/reference uploads.
- Real singing and laughter clips (CC0, listed in `docs/footage.md`) are used only by `models` tests; CPU tests mock the audio-event provider.

### 16.3 Required tests (beyond §15)

License gate; lock-hash mismatch; offline enforcement; hallucination filters; language ID; segment building; overlap detection; speaker confidence, outliers and proposals; cast overrides invalidating hashes; `--auto-cast` refused outside test mode; audition selection; conditioning reload on actor switch (interleaved order); drift gate (regeneration, best-of, centroid update, rebuild on resume); bank voice assigned per actor, never per segment; fitting thresholds and terminal policy; batched rewrite rounds; lay-back without leakage; background-mode selection; block mixing equal to whole-file mixing on a short clip; atomic outputs; segment checkpoints; lease reclaim and same-host orphan kill; `kill -9` resume at every stage; out-of-memory ladder; SSRF blocking; duplicate submission; purge; FFmpeg stderr surfaced without dialogue/secrets; artifact download path-traversal attempt.

Remote additions: corrupt/traversing/oversized/duplicate/undeclared bundle entries; schema/model/input-source/provider-source/executor-source/environment-lock/config/voice/override mismatch; local edits during a run reject stale imports; cancelled/superseded result rejection; idempotent and crash-safe import; no duplicate remote run on worker restart; process kill and complete session loss from saved checkpoints; conditioning/seeds/drift-centroid continuity across sessions; review gates cannot be bypassed; remote cleanup receipts survive local purge; setup/queue/transfer timing included. Validate the selected remote CUDA/CPU diarization behavior on eligible golden audio. MPS parity remains a prerequisite only if a later local MPS profile is enabled.

### 16.4 Golden clips

`golden/` holds ≥ 5 rights-cleared, dialogue-dense, multi-speaker Turkish clips (1–5 minutes), plus one long clip (≥ 60 minutes, or concatenated golden clips per D-60) for Phase 12. Sources, licenses and attributions are recorded in `docs/footage.md`. The golden clips are regression fixtures from Phase 0 onward and the acceptance set for §2.

Per clip, in `golden/<clip_id>/`:

| File | Content |
| --- | --- |
| `clip.<ext>` | The excerpt (video, or audio only where video is not needed) |
| `reference_turns.rttm` | Corrected speaker turns in RTTM. Overlapping turns are allowed. Speaker names are stable within the clip. |
| `reference_transcript.json` | Corrected segments: `id`, `start`, `end`, `speaker` (matching the RTTM), `text` (verbatim Turkish), `flags` (`overlap`, `singing`, `foreign_language`, `non_verbal`, `unintelligible`) |

- Speaker labels are corrected by a human listening to and watching the clip. Model output only provides drafts.
- Cloning an actor's voice from a golden clip requires that actor's explicit consent (§1.5); the clip's CC-BY license does not cover cloning. Without an actor's consent, that actor's voice is not cloned.
- The remote acceptance set must also have verified platform upload rights (D-85/D-86). Existing CC film fixtures are not automatically eligible. If suitable remote inputs are unavailable, record the gap and pause affected calibration; do not silently upload them or run local ML instead.
- Only `golden/manifest.json` is committed. Per clip it records:
  - source URL, license and attribution;
  - excerpt start and end in the source, and duration;
  - speaker count;
  - the sha256 of each file above;
  - who verified the clip and when.
- Media and reference files stay out of git, because they contain the films' audio and dialogue.
- Once frozen, a reference file changes only with a `docs/DECISIONS.md` entry. Tests verify the hashes against the manifest.

---

## 17. Phases

One numbering, Phase 0 to 12. Each phase ends runnable, with automated tests, and is committed.

| Phase | Scope | Exit |
| --- | --- | --- |
| 0 | Feasibility, licenses, footage (below) | `docs/spikes.md`, `docs/footage.md`, `models.lock.json`, `MODEL_LICENSES.md`, `NOTICE`, initial `THIRD_PARTY_LICENSES.md`, `config/defaults.yaml`; §19 resolved or moved to `docs/OPEN_QUESTIONS.md` |
| 1 | Skeleton: repo layout, uv workspace, `dubber` package, api (127.0.0.1), worker, SQLite WAL and migrations, data model (§7), stage engine (hashing, Artifact rows, manifest, atomic per-attempt dirs, segment checkpoints), provider protocol with license gate and offline enforcement, local storage, batch export/import/run records and validation (§6.7), FFmpeg wrapper, `INGESTING`, `EXTRACTING_AUDIO`, pass-through `RENDERING_VIDEO`, local/remote `doctor`, CLI | Upload → pass-through MP4 with two audio tracks; model-free bundle round trip rejects stale/corrupt inputs; edge cases 1–6, 35, 36, 42, 50, 51 tested; 49 tested for offset handling (H6 sync check added in Phase 8) |
| 2 | Audio analysis: remote ML for `SEPARATING_AUDIO`, `DETECTING_SPEECH`, `TRANSCRIBING`, `ALIGNING_WORDS`, `DIARIZING`, then imported results and `BUILDING_SEGMENTS` | Verified remote fixture analysis imported as segments with speakers/flags; no local ML required |
| 3 | Identity: `BUILDING_SPEAKER_PROFILES`, `CAST_REVIEW` (API and `dubber cast` CLI; UI in Phase 10), `EXTRACTING_REFERENCES`, gender, voice-bank assets | Local human cast review changes hashes and invalidates stale remote results; accepted cast feeds the next batch |
| 4 | Translation: `TRANSLATING` (opus-mt baseline, then the LLM through per-model prompt adapters, with budgets, glossary and validation), rewrite provider, `TRANSLATION_REVIEW` | Validated translations on the fixture |
| 5 | Voices and TTS: remote TTS provider (variant and backend from Phase 0), `AUDITIONING_VOICES`, `REGISTERING_VOICES`, `GENERATING_TTS` with drift gate, per-actor fallback, optional VC lock | Drift gate and voice-consistency tests pass, including conditioning/seeds/accepted embeddings across fresh sessions |
| 6 | `FIT_AND_PLACE` (§9), including batched rewrite rounds, ripple (rule 5b) and overlap placement | Fitting tests on fixture |
| 7 | `MIXING_AUDIO` (§10) | Mix tests incl. lay-back leakage |
| 8 | `RENDERING_VIDEO` and `VALIDATING` (§11, §12), report | Hard checks pass on the fixture |
| 9 | Resilience: leases and remote-run reconciliation, same-host orphan kill, `kill -9` resume at every stage, remote session loss/saved checkpoints, atomic/idempotent imports, out-of-memory ladder, cancel, local/remote disk guards, purge and remote cleanup tracking, `retry` with `from_stage` | §15 and §16.3 resilience/resource/import tests pass; no duplicate remote work or false cleanup claims |
| 10 | React UI (§14), including the cast review screen | UI drives a full job |
| 11 | Golden clips end to end with human cast review; tune thresholds | §2 criteria 1–6 and 9–10 |
| 12 | Long video: 90-minute run on the Mac + one-T4 setup; speed includes setup/downloads/queues/transfers, memory, `kill -9` and session-loss resume; chunked diarization only if whole-file fails | §2 criteria 7–8 with complete timing and saved-checkpoint evidence |

**Phase 0 — feasibility, licenses, footage.** Must finish before any provider code; spike scripts live in `scripts/spikes/` and are throwaway.

1. Hardware: record the Mac's chip/RAM, OS, disk and FFmpeg; for each remote run record allocated/used GPU, VRAM, CPU/RAM, driver/runtime, scratch/output limits and live quota. Use only one visible Tesla T4 for reference measurements; a run on different hardware is recorded separately. No local ML or model download is required.
2. Benchmarks (real-time factor and peak memory on eligible 60-second and 5-minute clips): remote VAD; ASR (faster-whisper large-v3 vs large-v3-turbo, CUDA plus the supported remote CPU int8 fallback); alignment; diarization CUDA and remote CPU with parity check; separation Demucs `htdemucs` on a 5-minute clip; TTS Chatterbox Multilingual V3, Chatterbox English, Turbo/Nano and Qwen3-TTS on applicable CUDA/remote CPU backends; translation TranslateGemma 4B vs 12B and the rewrite LLM via session-local Ollama. S4a's Mac result is historical evidence for D-93, not a reason to resume local downloads. Native Mac/MPS/MLX comparisons are deferred. Stage the remote experiments with per-run budgets and record setup/download/queue/transfer costs as well as inference.
3. TTS bake-off (Turkish reference, English text): speaker similarity, re-transcription WER, real-time factor, memory, listening tests; voice-consistency metrics (drift over 50 segments per actor, cosine to centroid, variance across seeds); VC lock on vs off; exaggeration band; `cfg_weight` 0 vs default, including its effect on clip duration (hypothesis: 0 lengthens clips); reference length 5–15 s vs 10–30 s. Voices: 2–3 consenting Turkish speakers (consent as in §1.5) with ≥ 2 min of speech each. Consent notes are kept outside git; the recordings are kept only in private datasets and deleted after use.
4. Calibrate thresholds (§19 item 12) on golden clips eligible for remote processing. Pause affected model work if upload rights or voice consent are missing; local clipping/playback/human annotation may continue without local ML.
5. Footage: source rights-cleared multi-speaker Turkish footage (CC-BY or the owner's recordings) for `golden/`; record source, license, attribution and film-specific remote-processing eligibility in `docs/footage.md`. If none can be found, ask the owner. A CC license alone is not Kaggle upload clearance (D-85). Never use copyrighted TV footage.
6. Licenses: build `models.lock.json`, `MODEL_LICENSES.md`, `NOTICE`, initial `THIRD_PARTY_LICENSES.md`; work through §19.
7. Output: `docs/spikes.md` with every number, chosen defaults and the combined Mac/remote 90-minute projection against §2 criterion 7, including setup/downloads/queues/transfers; `config/defaults.yaml`. Record uncertainty and missing measurements rather than declaring acceptance from short spikes. Validate saved-session transfer, stale-import rejection, voice-state persistence and cleanup behavior before production implementation; full process-kill/session-loss acceptance remains in the later phases.

---

## 18. Environment and guides

### 18.1 Reference setup

Apple M1 Pro Mac for coordination, authoritative SQLite, local artifacts, human review and CPU media work; one recorded Tesla T4 in private Kaggle batches for ML (D-93). Phase 0 records the actual local and remote hardware/runtime per run. Additional allocated GPUs remain unused. Free quota and queue capacity vary; availability is not guaranteed. Results on other accelerators are separate measurements, not silent replacements for the reference. Docker Compose covers local api/frontend only. No model weights or local Ollama service are required on the Mac. Keep the batch executor portable to another appropriate Linux GPU host for uses Kaggle does not permit.

### 18.2 G1 — Local and remote setup

Local setup uses `ffmpeg`/ffprobe (user-installed, not redistributed), `uv` for the lightweight app/test environment, and optionally `deno` for URL ingest. Reuse installed tools; do not install local ML or download model weights for this profile. `doctor` checks local tools, disk for input/output bundles, app state and transport configuration without requiring local model caches or a GPU.

Remote preflight checks the actual accelerator, memory/scratch/output budget, live quota, bounded runtime, isolated Python 3.11 environments, required tools, exact model locks/licenses and gates. Create a free Hugging Face account and accept required gates; a read token belongs only in the permitted remote secret mechanism for explicit downloads, never in a bundle or log. Set up session-local Ollama only for its model stages. Verify all model files before offline inference. Gated runs follow the platform-specific secret/start procedure documented in the spike or later executor guide; a green local `doctor` alone does not certify a remote environment.

### 18.3 G2 — Repo layout

```
apps/api/            FastAPI app (no ML imports)
apps/frontend/       React + Vite + TypeScript
core/dubber/         engine, schemas, storage, batch transport, ffmpeg wrapper, worker, CLI (no ML imports)
providers/<name>/    own pyproject.toml and uv.lock (asr, alignment, vad, audio_events, separation,
                     diarization, embedding, gender, translation, tts_chatterbox, nc_plugins/...)
config/              defaults.yaml, license_allowlist.yaml, hallucination_blacklist.<lang>.txt,
                     audition_sentences.<lang>.txt
assets/voice_bank/   bank clips with LICENSE and PROVENANCE
scripts/             make_fixture.py, license_report.py, spikes/
tests/               unit/, integration/, edge_cases/, mocks/
golden/              rights-cleared clips (media git-ignored; manifest.json committed)
docs/                SPEC.md, DECISIONS.md, OPEN_QUESTIONS.md, spikes.md, footage.md, archive/
models.lock.json  MODEL_LICENSES.md  NOTICE  THIRD_PARTY_LICENSES.md  CLAUDE.md
```

### 18.4 G3 — Working with Claude Code

Keep `CLAUDE.md` short. One phase per session; plan first and review the plan before code; tests first; commit per phase; start each session by pointing at the relevant sections of this file only. Review each phase's diff in a separate session. Log surprises in `docs/spikes.md`.

### 18.5 G4 — Debugging audio

Keep intermediates while developing. `ffprobe -show_streams -show_format`; `ffmpeg -i x.wav -af ebur128 -f null -` (loudness); `ffmpeg -i x.wav -lavfi showspectrumpic=s=1200x400 out.png` (spectrogram); `ffplay` for listening. Debug on 30–60 s clips; judge fit and mix by ear before long files.

### 18.6 G5 — Memory and remote session budgets

Use one visible GPU and one model process at a time; exit each provider rather than relying on cache clearing. Unload Ollama with `keep_alive=0` before the next family. Check scratch and saved-output space separately; keep caches in scratch and save bounded checkpoint outputs with time reserved for export. Record out-of-memory downgrades and retries, including their time. Implement the remote out-of-memory/session-loss ladder (Phase 9) before Phase 12. A later optional Apple Silicon ML profile must separately verify unified-memory limits, MPS fallbacks and parity; it is not required or authorized by the current workflow.

### 18.7 G6 — Legal and ethical checklist

Process only content you have the right to dub; voice references only with consent; keep the TTS watermark; label outputs as AI-dubbed in metadata and wherever they are published; respect platform terms (prefer uploading files you own over downloading; for test footage, see the owner exception below); keep `NOTICE` current for CC-BY models; keep non-commercial plugins disabled; purge jobs you no longer need (biometric data).

**Owner exception for test footage (D-83):** CC-BY videos uploaded by the rights holder may be downloaded from YouTube with yt-dlp, for private evaluation, on the owner's Mac only. The owner accepts the risk that YouTube's Terms of Service prohibit this (download clause; `docs/platform_terms.md`): CC-BY covers copyright, not the platform agreement. Never run a downloader inside Kaggle.

### 18.8 G7 — Reading list

pyannote community-1 model card (https://huggingface.co/pyannote/speaker-diarization-community-1); Chatterbox README (https://github.com/resemble-ai/chatterbox); yt-dlp JavaScript runtime announcement (https://github.com/yt-dlp/yt-dlp/issues/15012); open-dubbing reference pipeline (https://github.com/Softcatala/open-dubbing); opus-mt-tr-en (https://huggingface.co/Helsinki-NLP/opus-mt-tr-en); MADLAD-400 (https://huggingface.co/google/madlad400-3b-mt).

---

## 19. Verify in Phase 0

1. Licenses: Turkish WhisperX alignment model; audio-event tagger; QC embedder; Turkish fixture TTS voices; voice-bank sources; all active remote dependencies. Audit `chatterbox-mlx` only before enabling that deferred local profile.
2. Model names and revisions exist as named: Chatterbox Multilingual V3, Chatterbox Turbo and Nano, Qwen3-TTS sizes, TranslateGemma sizes in Ollama.
3. pyannote community-1: whether the pipeline exposes per-speaker embeddings (else add a separate embedding model); chosen CUDA/remote CPU backend behavior and parity (same speaker count and ≥ 95% frame agreement after label mapping). Native Mac/MPS validation is deferred.
4. faster-whisper CUDA and supported remote CPU fallback: per-segment `avg_logprob`, `no_speech_prob`, `compression_ratio`, word timestamps and language detection. mlx-whisper validation is deferred.
5. WhisperX `align()` works on the pinned remote faster-whisper transcripts.
6. Chatterbox: memory per backend; maximum useful reference length; maximum input length per call; saving and loading conditioning; whether voice state carries over between calls; cross-lingual quality; effect of `cfg_weight` on duration; VC availability.
7. Perth watermark survives `atempo`, mixing, `loudnorm` and AAC (detector check).
8. TranslateGemma: Hugging Face gating vs Ollama pull (the Gemma terms apply either way); whether it follows context, glossary, keyed-JSON and budget instructions; which size fits in memory. Rewrite LLM with thinking disabled.
9. `transformers` v5 and `pipeline("translation")` for opus-mt.
10. Ollama `keep_alive=0` frees memory before the next model process starts.
11. FFmpeg build: license (GPL or LGPL); filters present (`loudnorm`, `sidechaincompress`, `atempo`, `ebur128`, `alimiter`, `pan`); MP4 stream copy of VP9 and AV1.
12. Thresholds: `speaker_confidence` formula, `OUTLIER_COS`, `OUTLIER_MARGIN`, `MERGE_COS`, `SPLIT_COS`, `AUDITION_MIN_COS`, `DRIFT_MIN_COS`, F0 gender bands, fit thresholds, separation thresholds, reference SNR and quality floors, `LID_MIN_CONF`, singing threshold, hallucination thresholds for Turkish.
13. `ASR_INPUT` and `DIARIZATION_INPUT`: dialogue stem vs original (WER and diarization error on golden clips).
14. Reference denoise: none vs DeepFilterNet.
15. Speed: per-stage real-time factors plus measured setup/download/queue/upload/download/handoff costs, projected to a 90-minute video on §18.1's combined reference. Saved-session reuse does not establish long-job crash recovery or the full-pipeline speed target.
