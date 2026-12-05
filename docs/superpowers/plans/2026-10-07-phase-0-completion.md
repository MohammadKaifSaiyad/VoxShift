# Phase 0 Completion Plan

**Status (2026-11-30):** Under D-104, Phase 1 (skeleton plus minimal UI) was built on branch `phase-1-skeleton-and-ui` while the Phase 0 licence and legal exit items remain deferred.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish Phase 0 (SPEC §17): every §19 item is measured, decided or moved to `docs/OPEN_QUESTIONS.md`, and the exit files exist, so the owner can approve Phase 1.

**Architecture (D-93):** No application code in Phase 0. The adopted execution split is Mac coordination, authoritative SQLite, review and local artifacts, plus bounded private Kaggle batches for personal ML work. Measurements remain throwaway spikes under `scripts/spikes/`; the reference is M1 Pro coordination plus one recorded Tesla T4. Model weights and isolated Python 3.11 environments stay on the remote host. D-81/D-84/D-85/D-86 still govern every input. Results go to `docs/spikes.md`; decisions go to `docs/DECISIONS.md` and `docs/SPEC.md`; licensing goes to `models.lock.json` and the license files.

**Tech Stack:** uv and Python 3.11 per isolated provider environment on Kaggle, existing Kaggle CLI for submission/status/transfer, remote Ollama for translation/rewrite stages, Hugging Face Hub API, local FFmpeg (Homebrew) for CPU media preparation/review. No local ML installs or model downloads under D-90.

**Spec:** `docs/SPEC.md` §17 (Phase 0), §19 (verify list), §4 (licensing), §5 (stack), §6.5 (config). Open items: `docs/OPEN_QUESTIONS.md`.

## Execution (owner decision, 2026-10-07)

The plan runs subagent-driven, with review by the main agent:
1. Each task goes to a subagent with a bounded scope.
2. The subagent investigates, implements and tests only within that task. It does not commit.
3. The main agent reviews the diff and the results.
4. The main agent verifies them against `docs/SPEC.md` and `docs/DECISIONS.md`.
5. Only then does the main agent commit and move to the next task.

Subagents must not decide on their own:
- licensing exceptions;
- model substitutions;
- architecture changes;
- acceptance criteria;
- dependency exceptions.

They report these to the main agent, which takes them to the owner.

## Status (reviewed 2026-11-24)

- **Done:** Task 1 (commit `6495eda`) and Task 2 (D-69 to D-80).
- **Open:** Q-17, Q-18, Q-19, Q-24, Q-45 to Q-48 and Q-50. D-93 closes Q-43 by adopting the Mac review/private Kaggle batch design. Q-19 now needs a measured/projection-based assessment of the combined reference against 270 minutes for a 90-minute video, including setup, downloads, queues and transfers; only human review in `PAUSED` is excluded. D-94 closes Q-49's policy question. The November 6 environment collection verified all 14 approved artifacts; D-95’s bounded eager-Nano trial passed and closes Q-51’s experimental qualification; broader production audit/selection remains under Q-18, while Q-50 tracks Qwen qualification. TTS selection and quality gates remain open. Kaggle terms are recorded in `docs/platform_terms.md`.
- **Effects of D-83 to D-85 on this plan:**
  - CC film footage remains ineligible for Kaggle without film-specific upload-rights verification (D-85). Under D-90, local ML is also skipped: affected Task 6 model measurements wait for eligible inputs; local clipping, playback and human annotation can proceed.
  - Golden-clip dubbing waits for Q-45 (actor consent, D-84).
  - The completed clean S4a rerun used a built-in voice. D-84 continues to prohibit cloning a film actor without consent.
  - Task 12's Kaggle clean-up waits for Q-46.
  - The "sanctioned routes only" line below is superseded by D-83.
- **Task 3:** S4a run 1 (`2ac1ed4`) and the D-87 clean rerun (`74814d4`, 2026-10-08) are done. Run 2 measured RTF 5.45 CPU / 6.47 MPS; CPU projects about 390 min of TTS alone for a 90-min film, against a 270 min whole-pipeline budget. The recorded multilingual weights are V2, not V3. Task 3 remains partial.
- **Latest completed model run (D-98):** the single eighty-line English V3 timing run passed November 18 and was verified November 19: RTF 1.0767 over 183.6 s audio, stable 3.139 GiB peak allocation, 548.717 s remote elapsed, 80 finite raw Perth readings, zero guard attempts and verified returned artifacts. Queue/launch wait was 48m24s–48m55s; next-day retrieval/handoff delay is recorded separately. See `docs/audits/2026-11-19-d98-v3-longform.md`. All 364 local stdlib spike tests passed before submission. D-95/D-96/D-97/D-98 approvals are consumed. The owner accepted the earlier D-97 clips informally; D-98 samples await listening. Next: consented voice quality, Qwen runtime/offline/watermark qualification, remaining model comparisons, whole-pipeline timing, locks/license reports and Phase 0 approval.
- **Q-50 source follow-up (November 20):** pinned snapshot checks are wired into Qwen's load paths, caller file/config overrides are restricted, real-Perth detection explicitly requests unrounded values, invalid/silent audio fails closed, and modified source notices are retained. All 375 stdlib spike tests pass (38 Qwen); no model or remote execution. `docs/audits/2026-11-20-qwen-runtime-preparation.md` records a 62-package metadata candidate set, not an installed audit or license clearance. Next prepare the concrete bounded artifact-audit/probe proposal; Qwen-specific trial exceptions and consented references remain gates. No production provider or Phase 0 completion.
- **Q-50 environment preparation (November 27):** Apple/vendor notice mapping finished and re-verified; draft environment-only probe profile and proposal written (`docs/proposals/2026-11-27-qwen-environment-only-trial.*`), gated off, dry-packaged; all 474 stdlib spike tests pass. D-99 (same day) approved one such T4 session; it failed after 150 s on a runner check (wheel-shipped numpy bytecode) after a verified install and installed audit, before any import. D-100's rerun passed every environment check and failed in the import probe on a guard defect; fixed; D-101's run passed the environment again and stopped on one unidentified denied compiler-guard call during imports. The guard now names denied calls (482 tests pass); D-102's diagnostic run named it as NumPy's import-time `lscpu` SVE check; D-103's run passed and was verified (`docs/audits/2026-11-27-d103-qwen-environment-passed.md`); no model loaded. No run, model or Phase 0 completion.
- **Q-50 CPU collection (verified November 24):** one private CPU run passed November 23; all three archive identities and 2,263 returned JSON/text files (3,002,550 bytes) verified. Collector elapsed 2.406 s; next-day retrieval and API/approval-service interruptions are separately recorded. All 437 stdlib tests pass. The single static authorization is consumed. See `docs/audits/2026-11-24-qwen-static-wheels.md`. Original/vendor notice mapping (including Apple references), the future coordinator/installed audit, and a fresh scoped GCC/Triton decision remain before runtime use. No model execution or Phase 0 completion.
- **Q-50 staged preparation (November 23):** CPU data-only inspection of three wheels is source-reviewed and dry-packaged (12,940,492 bytes, 16 MiB download cap, 600 seconds). All 429 stdlib spike tests pass. No remote run or wheel/model download. See `docs/proposals/2026-11-21-qwen-environment-probe.*` and `scripts/spikes/kaggle_qwen_probe/README.md`. This was the pre-submission state; the preceding bullet records the completed collection and remaining notice/runtime gates. No production code or Phase 0 completion.
- **Kaggle smoke (D-91):** private version 1 passed on Tesla T4, with three built-in-voice clips, zero inference network attempts, measured watermarks, and a verified result bundle. Generation RTF 0.3007; whole run 209.1 s. See `docs/spikes.md`. This proves the first remote compute/transfer boundary; the architecture/reference is now adopted by D-93, while implementation and Phase 0 acceptance remain open.
- **Kaggle saved-session resume (D-92):** passed in two private version-1 notebooks. Six clips were preserved unchanged and six missing items generated after fresh-session import; 34.16 s total audio, zero inference network attempts, all twelve raw watermark scores 1.0. Fifty-six stdlib checks pass. This establishes controlled saved-output reuse, not crash recovery, voice drift, full dubbing or Phase 0 completion. D-93 adopts the Q-43 amendment in `docs/KAGGLE_WORKFLOW.md`; the measured limitations still apply.
- **Golden shortlist:** recorded in `docs/footage.md` (commit `084873b`) and waiting for owner approval.
- **Changes caused by Task 2:**
  - Task 4's QC-embedder row now checks that WeSpeaker ONNX (D-72) separates speakers; it no longer compares embedders.
  - Task 10, Step 2's blacklist rule is already in SPEC §8.5.
  - Task 5's outcome feeds §19 item 8 and D-71.
- **Footage:** D-83 permits the documented CC-BY YouTube route on the owner's Mac; D-84 still requires actor consent for cloning, and D-85 keeps CC film footage off Kaggle unless the film-specific upload rights are verified.

## Global Constraints

- Phase 0 must finish, and be approved by the owner, before any provider code (SPEC §0.1, `CLAUDE.md` rule 1). Spike scripts live in `scripts/spikes/` and are throwaway.
- Allowed model licenses: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, MPL-2.0, Unlicense, CC0-1.0, CC-BY-4.0 (attribution in `NOTICE`). Custom terms (for example the Gemma Terms of Use) are allowed only if listed in `config/license_allowlist.yaml` with a note. Blocked: non-commercial, research-only, NC share-alike, or unknown (§4.1).
- Lock fields per model: `id`, `role`, `source` (`hf | ollama | url | package`), `ref`, `revision`, `files` with `sha256` of the main weights, `license_spdx`, `commercial_ok`, `gated`, `attribution`, `notes` (§4.2).
- Runtime packages: permissive, MPL-2.0, or LGPL (unmodified, dynamically used), plus D-94's exact scoped unmodified NVIDIA/GCC-runtime exceptions for private remote execution (§4.4). Complete the full artifact/environment audit and retain applicable terms/notices; no binary redistribution or driver installation is authorized. Ordinary GPL application packages remain dev-only, never imported by the shipped runtime. Review changed artifacts/terms and escalate new components or materially different scope.
- Never use copyrighted TV footage. Test clips are for private evaluation only. Media and dubbed outputs are never committed or published (`docs/footage.md`).
- Never commit or log tokens. The HF token lives only in the Kaggle secret `HF_TOKEN` or a local environment variable.
- Kaggle free tier only, no billing. Start gated runs from the editor (**Save & Run All**), then stop the interactive session. Recheck the live quota before a run; the 2026-10-05 usage record is historical.
- One visible reference GPU and one model process at a time in the remote execution host; isolated environments per provider. Remote Ollama runs only for its stage and releases models with `keep_alive=0` before any other model process (§5, §6.1).
- No local model execution/downloads under D-90/D-93. Other Mac installs/downloads still need the owner's go-ahead; reuse existing tooling and session authorization.
- Use versioned input/result bundles with full job/model/config/voice/override hashes, reject stale imports after local edits, and preserve per-actor conditioning, seeds and accepted embeddings. Saved-session reuse does not establish process-kill or lost-session recovery.
- Keep a remote-copy inventory per job (datasets, notebooks and versions). Verify small outputs locally before cleanup, and report remote cleanup separately from local purge without claiming immediate platform erasure.

## Review Focus

These are the failure modes most likely to bite that no task's "done when" check covers by default. Each one is pinned to a step in the owning task.

1. **Turkish casefolding.** Python's `"İ".lower()` returns `"i̇"` (two code points), so the S3d blacklist could never match "İzlediğiniz için teşekkür ederim", Whisper's most common Turkish phantom line. In S3d that line was removed only by the stricter pass-2 scores. Matching must map `İ→i` and `I→ı` first. Pinned in Task 10, Step 2.
2. **Lock drift.** Ollama tags (`translategemma:4b`) and Hugging Face `main` branches move, so a model benchmarked today may not be the one locked next week. Record the revision or digest at measurement time, and lock the same value. Pinned in Task 3, Step 1 and Task 7.
3. **Disk and session budget.** D-90/D-93 prohibit the earlier local model download; S4b stays unrun even if disk is later freed. Before remote setup, check scratch/output capacity, live quota and a bounded runtime; before local transfers, check room for the manifest and required artifacts (Task 3, Step 2). The old 25 GiB Mac model-download gate is historical, not a reason to resume local ML. Cleanup is separately scoped; do not delete existing caches or media without authorization.
4. **Transitive GPL.** `chatterbox-tts` 0.1.7 requires `pykakasi==2.3.0` (GPL-3.0-or-later) and `gradio==6.8.0`. Pinned in Task 3 (import check) and Task 9, Step 3 (Q-33).
5. **Spike outputs on GitHub.** `origin/main` already holds the S3 `review_*.md` files, which contain the Turkish and English lines of the CC-BY films. Pinned in Task 12, Step 2 (Q-34).

---

## Where Phase 0 stands

### SPEC §17, Phase 0 items

| # | Item | Status | Evidence / gap |
| --- | --- | --- | --- |
| 1 | Hardware recorded | Done | M1 Pro, 16 GB and local FFmpeg checks recorded; D-91/D-92 record T4 hardware for the remote half of D-93's reference. Recheck live capacity, driver/runtime and quota for each new run. S4a MPS numbers are historical evidence. |
| 2 | Benchmarks | Partial | S1 measured families on Kaggle T4; D-91/D-92 add short Nano inference and saved-session reuse. D-93 requires current CUDA/CPU provider measurements on the remote reference with setup/transfer/queue costs. S4a is the historical V2 CPU/MPS baseline; other native Mac comparisons are deferred, not required. Bandit/TIGER are retired by D-75. |
| 3 | TTS bake-off | Partial | `cfg_weight` decided (D-63). Consistency measured on the CC-BY actors (S3–S3d). Not run: seed variance, exaggeration band, reference length 5–15 s vs 10–30 s, VC lock, consented voices. |
| 4 | Threshold calibration | Not started | No golden set. Only spike values exist (hallucination filters, short lines, pass-2 filters). |
| 5 | Footage | Partial | 3 CC-BY shorts (`docs/footage.md`), each with only 31–55 s of speech. The golden set needs ≥ 5 clips of 1–5 min, one clip ≥ 60 min, and `golden/manifest.json`. |
| 6 | License files | Not started | `models.lock.json`, `MODEL_LICENSES.md`, `NOTICE`, `THIRD_PARTY_LICENSES.md` |
| 7 | Output | Partial | `spikes.md` has T4 stage numbers and historical Mac V2 TTS projections. Missing: a combined Mac-coordination/private-T4 whole-pipeline projection including setup, downloads, queues and transfers, final defaults, and `config/defaults.yaml`. |

### SPEC §19, verify list

| # | Item | Status | Evidence / gap |
| --- | --- | --- | --- |
| 1 | Licenses | Partial | Turkish aligner and AST licenses are reported, not locked. D-72 selects WeSpeaker ONNX; exact artifact/license checks remain. D-75 removes TIGER/Bandit. Voice-bank candidates and fixture sources are decided by D-76, pending their license gate. Every selected model card must be re-read at lock time. |
| 2 | Model names | Partial | S4a fetched multilingual V2 explicitly, not V3. Current upstream exposes an explicit V3 selector and official Nano (MIT, currently ungated). Nano/V3 production revisions and hashes remain to be selected/locked; Qwen3-TTS remains untried. See Q-18 and the S4b preparation record. |
| 3 | pyannote | Partial | Exposes per-speaker 256-d embeddings and exclusive diarization. Verify the pinned CUDA path and any remote CPU fallback on eligible fixtures; native Mac/MPS parity is deferred by D-93. |
| 4 | ASR fields | Partial | faster-whisper exposed the required fields in S1. Recheck the pinned CUDA path and remote CPU fallback chosen for D-93; mlx-whisper/Metal comparison is deferred. |
| 5 | WhisperX adapter | Partial | Works on faster-whisper output in S1; verify the pinned remote ASR/alignment pair. mlx-whisper compatibility is deferred with native Mac ML. |
| 6 | Chatterbox | Partial | V2 CPU/MPS baseline measured in S4a; `cfg_weight` chosen by D-63. D-91/D-92 measure Nano CUDA and built-in conditioning identity/reuse, not production choice, multi-actor voice carry-over or drift. Reference/input limits, consented quality and VC remain open. S4b/MLX are deferred. |
| 7 | Perth watermark | Partial | Survives `atempo` and AAC. Mixing and `loudnorm` untested. |
| 8 | TranslateGemma | Partial | The Ollama pull needs no HF gate (the Gemma terms still apply). 4B matches 12B on T4. The budget was met 52% of the time. Translates meaning better than Qwen3 (S3d). Untested: context, glossary and keyed JSON, because the spikes used its own one-line prompt (Q-12, Q-27); pinned remote memory/setup and prompt variants. Done: rewrite LLM with thinking off (Qwen3-4B-Instruct-2507). |
| 9 | transformers v5 / opus-mt | **Done** | `MarianMTModel` loads directly under transformers 5.18.0 (S1, chrF 73.3). `pipeline("translation")` is not needed. |
| 10 | `keep_alive=0` | Partial | Frees GPU memory on CUDA (S1). Reverify in the pinned remote environment before the next model family starts; native Mac unified-memory measurement is deferred. |
| 11 | FFmpeg | Done | Task 1 recorded required filters, native AAC, and synthetic MP4 stream-copy checks for h264/hevc/vp9/av1 in `spikes.md`; D-80 adds the HEVC `hvc1` tag. Real HDR/profile compatibility is not established by those synthetic checks. |
| 12 | Thresholds | Partial | Spike values only; most need golden clips. |
| 13 | `ASR_INPUT` / `DIARIZATION_INPUT` | Open | The dialogue stem yields 11–75% more ASR words, but these are unverified. Diarization over-splits on both inputs. Needs human transcripts. |
| 14 | Reference denoise | Not started | The D-58 default (none) stands. |
| 15 | Speed | Partial | Historical T4 stage projection ≈ 2.4 h and Mac V2 TTS ≈ 6.5 h are not D-93 acceptance. Q-19 needs the combined reference measurement/projection, counting setup/downloads/queues/transfers and excluding only human review. |

## Decisions needed from the owner

The full wording is in `docs/OPEN_QUESTIONS.md`. Rows are ordered by how much work each decision blocks.

| Q | Decision | Recommendation | Blocks |
| --- | --- | --- | --- |
| Q-50 | How does Qwen meet watermark, dependency and offline requirements? | Qualify minimal 12Hz imports, real Perth watermarking, pinned local snapshots and T4 settings; do not waive requirements or silently drop the comparison. | Qwen inference comparison and selection |
| Q-19 | Does the adopted combined reference meet the ≤ 270-minute target? | Measure private one-T4 batches plus Mac coordination, including setup/download/queue/transfer costs; retain the target until evidence warrants a new owner decision. Q-43 is closed by D-93. | Task 3, final defaults and speed acceptance |
| Q-18 | Which exact multilingual V3/Nano artifacts are verified and locked? | Preserve S4a as a V2 baseline; pin each new source and weight revision explicitly. | Tasks 3, 4, 7 |
| Q-17 / Q-24 | Which tagger and singing policy pass validation? | Verify AST's artifact/license and test whether songs survive the selected mix. | Tasks 6–7 |
| Q-45 | How are golden actors without cloning consent dubbed? | Owner decides consented actors, bank voices, or both; D-84 forbids private-evaluation cloning without actor consent. | Golden-clip dubbing/calibration |
| Q-48 | Which golden inputs may be uploaded under D-85/D-86? | Verify film-specific Kaggle upload rights or obtain suitable owned/consented footage. No local ML fallback under D-90. | Task 6 remote calibration and golden acceptance |
| Q-46 | Delete earlier film/cloned-voice material? | Obtain explicit approval for an exact inventory before irreversible local/Kaggle deletion. | Task 12 |
| Q-47 | Is contributor-specific legal review needed? | Owner resolves alongside the D-86 consent checklist. | Consented-reference collection/use |

---

## Tasks

**Order:**
- Tasks 1–2 are complete.
- Task 3 continues on the private remote reference under D-93/D-94 after the full runtime audit; Qwen also needs Q-50's qualification. Q-49's policy exception is approved, not a completed environment clearance. S4a is complete historical evidence; S4b stays unrun under D-90. D-92's synthetic saved-checkpoint experiment is complete.
- Tasks 3–6 use eligible synthetic/owned/consented inputs on Kaggle. Task 4 requires D-74/D-86 consent. Task 6's model measurements wait if film-specific upload rights or Q-45 are unresolved; local media preparation and human review do not require local ML.
- Tasks 7–10 write the exit files from the measured defaults.
- Tasks 11–12 close Phase 0.

Each task ends with a commit. Nothing is pushed without the owner's OK.

### Task 1: Record the Mac and check FFmpeg (§17.1, §19.11, Q-08)

**Files:**
- Modify: `docs/spikes.md` (new section "Reference machine")

- [ ] **Step 1:** Record the values read on 2026-10-07:
  - Apple M1 Pro, 16 GB, macOS 27.0.1, 52 GB free of 460 GB;
  - uv and Ollama installed; FFmpeg and Deno not installed.
- [ ] **Step 2 (needs the owner's OK):** `brew install ffmpeg`
- [ ] **Step 3: License flags.** Run `ffmpeg -hide_banner -buildconf | grep -E "enable-(gpl|nonfree|libfdk)"`. Expected: `--enable-gpl`, which is acceptable because FFmpeg is not redistributed (§4.4), and no `--enable-nonfree`.
- [ ] **Step 4: Filters and encoder.**
  - Run `ffmpeg -hide_banner -filters | grep -wE "loudnorm|sidechaincompress|atempo|ebur128|alimiter|pan"`. Expected: 6 lines.
  - Run `ffmpeg -hide_banner -encoders | grep -w aac`. Expected: the native encoder.
- [ ] **Step 5: MP4 stream copy of VP9 and AV1, with `mov_text` subtitles** (Q-08, §11):

```bash
cd "$(mktemp -d)"
ffmpeg -y -f lavfi -i testsrc=d=3:s=320x240 -c:v libvpx-vp9 vp9.webm
ffmpeg -y -f lavfi -i testsrc=d=3:s=320x240 -c:v libsvtav1 av1.mkv
printf '1\n00:00:00,000 --> 00:00:02,000\nHello\n' > t.srt
for f in vp9.webm av1.mkv; do
  ffmpeg -y -i "$f" -i t.srt -map 0 -map 1 -c copy -c:s mov_text -movflags +faststart "${f%.*}.mp4"
done
for f in vp9.mp4 av1.mp4; do ffprobe -v error -show_entries stream=codec_name -of csv=p=0 "$f" | paste -sd, -; done
```

  Expected output: `vp9,mov_text` and `av1,mov_text`.
- [ ] **Step 6:** Write the results under "Reference machine" in `docs/spikes.md`. Mark §19.11 as done and record the answer to Q-08.
- [ ] **Step 7:** Commit:

```bash
git add docs/spikes.md
git commit -m "Phase 0: reference machine and FFmpeg checks"
```

**Done when:** `docs/spikes.md` lists the hardware, the FFmpeg version and license flags, the 6 filters, and the VP9/AV1 MP4 result.

### Task 2: Apply the owner's decisions to the spec

**Files:**
- Modify: `docs/DECISIONS.md` (D-66 onward, plus a changelog line)
- Modify: `docs/SPEC.md` (the sections named below)
- Modify: `docs/OPEN_QUESTIONS.md` (delete the answered items)

Q-29's batch, with the values measured in S3–S3d (`scripts/spikes/kaggle_s3d/run_s3d.py`):

| # | Change | SPEC section | Spike evidence |
| --- | --- | --- | --- |
| a | Cast-review action `set_speaker_count`: reruns `DIARIZING` with `num_speakers` | §3.1.4, §8.7 | Speaker counts went 7 → 3, 4 → 2 and 5 → 2 with a fixed count (S3b) |
| b | Flip smoothing: a run of another speaker's words shorter than 0.5 s, lying between two runs of one speaker, takes that speaker | §8.8 | `flip_s = 0.5` |
| c | Fragment merge: a segment under 1.0 s merges into a same-speaker neighbour within 1.0 s | §8.8 | `min_seg_s = 1.0`, `fragment_gap_s = 1.0` |
| d | Deterministic ASR: temperature 0 only, with no fallback sampling | §8.5 | ISLIK gave 44 vs 69 words between runs when fallback sampling was on (S3b) |
| e | Second ASR pass on VAD speech ≥ 0.6 s that segments cover < 30%. Stricter filters: `avg_logprob ≥ −0.8`, `no_speech_prob ≤ 0.5`, plus the blacklist | §8.5 | S3c, S3d |
| f | Turkish blacklist file (Task 10), matched after Turkish-aware casefolding | §8.5 | 7 phrases |
| g | Translation validation also rejects: multi-line output, bullets, commentary phrases, length > 2 × source + 15, output that is ≥ 50% source words ("untranslated"), and lowercase words containing ç ğ ı ö ş ü | §8.14.4 | S3c, S3d |
| h | TTS silence trim before fitting: cut leading and trailing audio below −35 dB of the clip's peak, keeping 40 ms | §8.16 | ≈ 0.1 s saved per line |
| i | Speech-aware lay-back: lay back only non-speech; mute VAD speech that no dubbed or kept segment covers | §10.2 | Stopped the Turkish leak (S3c) |
| j | Speech coverage metric `(dubbed + kept + non-verbal) ÷ VAD speech`, with soft check SC7 (provisional threshold 75%) | §12.2 | 67–86% across the clips |
| k | LLM calls: thinking off; `num_predict` caps (translate 160, rewrite 100); strip text up to `</think>`; latency counted without model load | §5, §8.14 | S3c, S3d |

- [ ] **Step 1:** For each approved item, add a D-entry with the decision, the reason (spike evidence), what it overrides, and its status.
- [ ] **Step 2:** Edit the named SPEC section so it reads correctly on its own, without referring to the spikes.
- [ ] **Step 3:** Apply the answers to Q-25 (§9), Q-26 (§5) and Q-31 (§5) the same way.
- [ ] **Step 4:** For each confirmed item in Q-01–Q-15, change its status from "provisional" to "final" in `docs/DECISIONS.md` and delete its row from `docs/OPEN_QUESTIONS.md`.
- [ ] **Step 5:** Run `grep -n "provisional" docs/DECISIONS.md` and check that every remaining hit is still open in `docs/OPEN_QUESTIONS.md`.
- [ ] **Step 6:** Commit:

```bash
git add docs/DECISIONS.md docs/SPEC.md docs/OPEN_QUESTIONS.md
git commit -m "Phase 0: owner decisions after S3d"
```

**Done when:** no answered question is left in `docs/OPEN_QUESTIONS.md`, and each answered one has a D-entry and matching spec text.

### Task 3: Remote reference benchmarks (§17.2, §19.3–6, §19.8, §19.10, §19.15; Q-19)

**Depends on:** D-93's adopted reference, Task 1's local CPU/media checks, verified
input eligibility under D-81/D-84/D-85/D-86, and pinned source/weight identities
for each bounded experiment. No local model setup is required or authorized.

**Files:**
- Create: `scripts/spikes/kaggle_reference/` with per-family runners, private submission metadata and a README. Use the isolation, offline enforcement and small-result transfer demonstrated by `kaggle_smoke/` and `kaggle_batch/`.
- Output: `scripts/spikes/kaggle_reference/out/` with aggregate `results.json` and `summary.md`. Media, text-bearing review files, job inputs and bundles stay out of git.
- Preserve `scripts/spikes/mac_s4/` and its S4a results as historical evidence; `mac_s4b/` remains prepared but unrun.

**Input:** 60-second and 5-minute synthetic/owned fixtures or recordings whose
Kaggle-processing rights and any cloning consent are verified. Use built-in
voices and self-authored text for initial TTS speed measurements. The old ISLIK
and S3d film inputs are not automatically eligible. Golden WER/diarization
quality still requires Task 6's verified footage and human ground truth.

**Staging:**
1. D-91's short GPU smoke and D-92's saved-checkpoint resume are complete. They establish transport and short Nano inference only; they do not select the production TTS or pass the speed/quality criteria.
2. Prepare and review each remaining family as a bounded task. Check live quota, scratch/output/local-transfer capacity and an explicit run limit before submission. Use one visible Tesla T4; remote CPU measurements use the same recorded host where relevant.
3. Fetch explicit pinned files in remote scratch, verify hashes, then run inference offline in an isolated Python 3.11 subprocess. Run families sequentially; remote Ollama is isolated to its stage, bound only to the notebook host, and unloaded before the next family.
4. Native Mac CPU/MPS/MLX comparisons are deferred under D-90/D-93. If the adopted reference still misses the target, record the result in Q-19; do not silently change the model or acceptance criterion.

| Family | Variants | Measures | Answers |
| --- | --- | --- | --- |
| ASR | Existing faster-whisper CUDA path, large-v3-turbo vs large-v3; remote CPU int8 fallback | RTF, peak memory, `avg_logprob`, `no_speech_prob`, `compression_ratio`, word timestamps and language probability; quality on eligible ground truth | §19.4, ASR size |
| Alignment | WhisperX `align()` on the selected faster-whisper output, CUDA and remote CPU fallback where supported | RTF, share of words timed and adapter compatibility | §19.5 |
| Diarization | community-1 on CUDA; remote CPU fallback, with known speaker count on a synthetic/consented fixture | RTF, memory, exposed embeddings/exclusive output and parity (same speaker count and ≥ 95% frame agreement after label mapping) | §19.3 |
| Separation | Demucs htdemucs on CUDA, remote CPU fallback if needed | RTF on 5 min, memory and separation quality | 90-minute projection |
| VAD, tagger | Silero on remote CPU; AST on CUDA/remote CPU | RTF, memory and selected tag outputs | 90-minute projection |
| TTS | Chatterbox Multilingual V3, English, Turbo/Nano and Qwen3-TTS on applicable remote CUDA/CPU backends, staged from the measured Nano candidate and explicit V3 baseline. Any unmeasurable/deferred candidate must be recorded in `docs/OPEN_QUESTIONS.md` under the Phase 0 exit process; do not silently omit it. | RTF, synchronized timing, peak memory, source/weight identity, offline enforcement, watermark measurements; consented cross-language quality is Task 4 | §17 Phase 0 item 2, §19.6, Q-18/Q-19 |
| LLM | Remote Ollama TranslateGemma 4B vs 12B and the D-70 rewrite model; Task 5's eligible self-authored text | Tokens/s, seconds per line, load/setup time, peak memory and release after `keep_alive=0`; no Mac Ollama/model installation | §19.8, §19.10 |
| Perth | Detector after TTS → `atempo` 1.2 → synthetic background mix → two-pass `loudnorm` → native AAC | Watermark detected or not at each step | §19.7, SC6 |

The candidate table does not adopt a replacement model. Q-18 and Tasks 4/7/8
still determine exact production identities, quality and licensing. Bandit/TIGER
remain excluded by D-75; Flash and any other unverified candidate require their
own compatibility/license review before execution or selection.

- [ ] **Step 1:** Write the throwaway per-family runners and model-free boundary tests first. Record source commits, package versions, model revisions/hashes, Ollama digests and configuration in each result (Review Focus 2).
- [ ] **Step 2:** Check the account's current quota and requested accelerator, remote scratch/saved-output budgets, a run deadline and local capacity for returning artifacts (Review Focus 3). Keep model caches/environment files in remote scratch; do not attach user data to an unreviewed notebook.
- [ ] **Step 3:** Run one family at a time. Record actual GPU/CPU/RAM, driver/runtime, synchronized generation/inference time, process RSS and CUDA allocated/reserved peaks. Record setup/download/queue/upload/download intervals separately; a missing interval is a measurement gap, not zero.
- [ ] **Step 4:** Project the combined 90-minute wall-clock from measured per-stage work, local coordination/media work, setup/model downloads, queues and transfers. S1's 55 min of English speech × 1.3 is an explicitly labeled assumption, not acceptance evidence. Exclude only genuine human review in `PAUSED`; keep the ≤ 270-minute target.
- [ ] **Step 5:** Add a remote-reference section to `docs/spikes.md` with per-role measurements and chosen backend candidates, the combined projection and assumptions, output/transfer volume, quota observations, parity and Perth results. Keep any unresolved decision in Q-19/Q-18 or its existing quality question.
- [ ] **Step 6:** Verify and save allowed evidence locally. Inventory the run's remote datasets, notebooks and versions, follow the authorized cleanup scope, and report remote deletion/retention separately from local files. Preserve existing unrelated environments/media; do not claim immediate platform erasure.
- [ ] **Step 7:** Main-agent review and commit when this task is complete:

```bash
git add scripts/spikes/kaggle_reference docs/spikes.md
git commit -m "Phase 0: remote reference benchmarks"
```

**Done when:** each required role has a measured backend on the adopted remote
reference, the combined projection includes all required costs, and Q-19 has a
recorded assessment. This task's projection does not replace Phase 12's actual
90-minute acceptance run.

### Task 4: Spike S2, Chatterbox voice settings (§17.3, §19.6; Q-18, Q-28, Q-30)

**Depends on:** D-74/D-86's 2–3 consented Turkish speakers with at least 2 min each, and contributor-specific handling under Q-47. Runs on a Kaggle T4 only within that documented consent, started from the editor. Film actors without explicit cloning consent are not substitutes (D-84).

**Files:**
- Create: `scripts/spikes/kaggle_s2/` with `run_s2.py`, `push.sh`, `fetch.sh`, `kernel-metadata.template.json` and `README.md`, following the pattern of `kaggle_s3d/`.
- The voices go into a private Kaggle dataset, `voxshift-s2-voices`, deleted after the run. Consent notes stay outside git.

| Test | Design | Decides |
| --- | --- | --- |
| Reference length | 5–15 s vs 10–30 s, plus 2–6 s (the short-film case) | Default length (§3.2.2, D-09) |
| Seed variance | 5 seeds × 20 sentences per voice | Within-voice mean and p10 cosine; spread of durations |
| Exaggeration | 0.3 / 0.5 / 0.7 | Band and default (§3.2.6) |
| VC lock | Chatterbox VC on vs off | `TTS_VC_LOCK` (§3.2.8) |
| Text length | 50 / 100 / 200 / 300 / 400 characters | `TTS_MAX_CHARS` (rate of babble or cut-off output) |
| Conditioning cache | `prepare_conditionals` → save → load in a fresh process and saved-output notebook session; verify the conditioning hash and compare outputs with fixed seeds | §19.6, save and load; D-93 |
| Resume voice state | Restore the same per-actor conditioning, seeds and accepted-output embeddings; rebuild the drift centroid and verify stale voice/override snapshots are rejected | D-93 voice continuity across batches; this is experimental evidence, not Phase 9 crash acceptance |
| Voice carry-over | Synthesize A, B, then A again without resetting the conditioning | The §3.2.6 rule |
| QC embedder | Validate the selected WeSpeaker ONNX artifact on the same consented clips, comparing between- vs within-speaker cosine and auditing its license/lock entry | D-72, initial thresholds |
| Drift threshold | Regeneration rate at `DRIFT_MIN_COS` = 0.55 / 0.60 / 0.65 | Initial `DRIFT_MIN_COS` and its speed cost |
| Model identity | Record the `ResembleAI/chatterbox` revision and whether the multilingual weights are V3 | Q-18 |
| Reference denoise | No denoise vs DeepFilterNet (MIT/Apache-2.0) on 2–6 s excerpts of the approved consented recordings | §19.14, D-58 |

- [ ] **Step 1:** Write the scripts and push them. Then **Save & Run All** from the editor and stop the interactive session.
- [ ] **Step 2:** The owner listens to the exaggeration and VC samples.
- [ ] **Step 3:** Add an "S2" section with the chosen values to `docs/spikes.md`.
- [ ] **Step 4:** After locally verifying the permitted measurements and review outputs, apply the consent/retention cleanup scope to the experiment's datasets, notebooks and every version. Record the remote-copy inventory and deletion results separately from local cleanup; do not claim immediate platform erasure.
- [ ] **Step 5:** Commit:

```bash
git add scripts/spikes/kaggle_s2 docs/spikes.md
git commit -m "Phase 0: S2 voice settings"
```

**Done when:**
- the reference length, exaggeration, `TTS_VC_LOCK`, `TTS_MAX_CHARS`, initial `DRIFT_MIN_COS` and reference-denoise setting are chosen;
- the exact selected model identity is recorded (Q-18), and the D-72 embedder's artifact/license and separation behavior are verified.

### Task 5: TranslateGemma prompt format (§19.8; Q-12, Q-27)

**Depends on:** the pinned remote Ollama setup from Task 3 and input eligibility. Run in a bounded private Kaggle session with one model loaded at a time; unload with `keep_alive=0`. D-90 still excludes local model execution.

**Files:**
- Create: `scripts/spikes/kaggle_reference/translate_format.py`.
- Output: aggregate `out/translate_format.json`. Text-bearing side-by-side review files stay git-ignored and are reviewed locally; notebook logs never contain dialogue.

**Input:** a self-authored Turkish dialogue set covering context, names and short timing budgets, or another set explicitly cleared for Kaggle processing. The old 68 S3d film lines are historical baseline evidence, not implicit upload permission. Keep a private human-reviewed meaning reference for the new set.

| Variant | Prompt |
| --- | --- |
| a | TranslateGemma's native one-line prompt with a budget (the S3d baseline) |
| b | (a) plus the previous 3 and next 1 source lines, marked as context |
| c | Keyed JSON for each utterance group (≤ 6 segments) |
| d | (b) plus a glossary of 2–3 names per dialogue set |

- [ ] **Step 1:** For each variant, measure:
  - the JSON parse rate and whether all ids are present;
  - budget compliance and whether glossary names are kept;
  - rejects under Task 2's item g;
  - seconds per line.
- [ ] **Step 2:** The owner reads 20 lines side by side and judges the meaning.
- [ ] **Step 3:** Follow D-71: TranslateGemma uses its native per-segment adapter; choose whether context/glossary prompting helps without reducing validity or meaning. Keyed-JSON comparison is diagnostic only; it does not reopen Q-12/Q-27 or replace D-71 automatically. Record the result in `docs/spikes.md`.
- [ ] **Step 4:** Commit:

```bash
git add scripts/spikes/kaggle_reference/translate_format.py scripts/spikes/kaggle_reference/out/translate_format.json docs/spikes.md
git commit -m "Phase 0: translation prompt format"
```

### Task 6: Calibration set and initial thresholds (§17.4–5, §19.12–13; Q-15, Q-20, Q-24)

**Depends on:** D-67's footage/annotation requirements, Q-45 for dubbing actors without cloning consent, and documented rights to process each input on Kaggle. CC film footage cannot be uploaded without D-85's film-specific rights verification. D-90/D-93 do not authorize local ML as a workaround: affected model calibration waits for eligible inputs. Local CPU clipping/playback and human annotation may proceed.

**Files:**
- Modify: `docs/footage.md` (new clips)
- Create: `golden/manifest.json` (name, sha256, source)
- Create: `scripts/spikes/kaggle_cal/` for bounded remote model calibration on eligible inputs; local CPU preparation/review remains separate.

- [ ] **Step 1:** Find D-67-compliant dense multi-speaker Turkish footage and record source rights, Kaggle upload eligibility and actor-cloning consent separately. Candidate CC-BY shorts still need film-specific upload-rights verification; owner-created/consented footage must also meet the golden-set requirements. Reject re-uploads and TV footage. If no eligible set exists, keep the affected calibration blocked and bring the footage choice to the owner.
- [ ] **Step 2:** Cut 5 or more excerpts of 1–5 min into `golden/<clip_id>/clip.<ext>`, and write `golden/manifest.json`. Files and fields are listed in SPEC §16.4 (D-67).
- [ ] **Step 3:** On eligible inputs only, prepare draft `reference_turns.rttm` and `reference_transcript.json` in a private remote ASR/diarization batch. Validate the returned bundle locally; a human corrects every transcript and speaker label by listening to and watching the clip. Freeze the files by recording their sha256 in the manifest. Keep transcripts and media out of git; do not log them on Kaggle.
- [ ] **Step 4:** Compare `ASR_INPUT` and `DIARIZATION_INPUT` (dialogue stem vs original) by WER and by error in speaker count (§19.13).
- [ ] **Step 5:** Compute the calibration statistics:
  - Source-side embedding statistics (within vs between speakers, outliers). These set `MERGE_COS`, `SPLIT_COS`, `OUTLIER_COS`, `OUTLIER_MARGIN` and the `speaker_confidence` formula.
  - Separation metrics on the clips where the owner judged separation good. These set `SEP_MAX_SPEECH_IN_BG` and `SEP_MIN_DIALOGUE_COVERAGE`.
- [ ] **Step 6:** Fill the threshold table in `docs/spikes.md` with value, source and the label "provisional". Phase 11 retunes them, because three short films are easy to over-fit.
- [ ] **Step 7:** Commit:

```bash
git add docs/footage.md golden/manifest.json scripts/spikes/kaggle_cal docs/spikes.md
git commit -m "Phase 0: calibration set and initial thresholds"
```

| Threshold | Source of the initial value |
| --- | --- |
| Hallucination 0.6 / −1.0 / 2.4; pass 2 −0.8 / 0.5 | Whisper defaults (D-49); S3d |
| Fit: guard 0.12; tempo 1.10 / 1.25; short line 1.0 s / 1.5 / 0.3 s; budgets 0.95 / 0.9 | SPEC §9, D-65 |
| `DRIFT_MIN_COS`, `AUDITION_MIN_COS` | S2 (Task 4) |
| `MERGE_COS`, `SPLIT_COS`, `OUTLIER_COS`, `OUTLIER_MARGIN`, `speaker_confidence` | Step 5 |
| Separation thresholds | Step 5 |
| `REF_MIN_CONF`, `REF_MIN_ASR`, `REF_MIN_SNR_DB` | Step 5 distributions; provisional |
| Gender F0 bands 155 / 185 Hz | SPEC §3.4 defaults, checked against the credited cast |
| `LID_MIN_CONF` | Whisper's language probabilities on the golden clips |
| Singing threshold | Provisional. The current clips have no singing (Q-24). |
| SC7 coverage | 75%, provisional (S3c/S3d range: 67–86%) |

### Task 7: `models.lock.json` (§4.2)

**Depends on:** Tasks 3–5 (selected defaults), D-75 (Demucs only), D-76 (voice sources behind the license gate), and D-93's remote execution profile.

**2026-11-01 progress:** `docs/audits/2026-11-01-tts.md` and its candidate JSON
record exact source/model pins and upstream hashes for six TTS candidates.
This completes a metadata research slice, not Task 7: small-file SHA256s,
resolved runtime/notice clearance, measured selection and production locking
remain open. Q-49 initially paused new GPU benchmarks on the CUDA/runtime-license
conflict; D-94 resolves the policy question on 2026-11-03, with full runtime audit
still pending. Q-50 records Qwen's required qualification rather than silently
dropping it.

**Files:**
- Create: `models.lock.json` (repository root)

These are candidate lock entries for the enabled remote profile. The final list follows Tasks 3/4 and the license gate; D-91/D-92 do not select Nano. Native Mac/MLX artifacts are deferred and are not required downloads for this profile.

| id | role | source | ref | License to verify on the card | Gated |
| --- | --- | --- | --- | --- | --- |
| `silero_vad` | vad | package | `silero-vad` (pinned version; weights inside the package) | MIT | no |
| `ast_audioset` | audio_events | hf | `MIT/ast-finetuned-audioset-10-10-0.4593` | BSD-3-Clause | no |
| `whisper_ct2` | asr (CUDA; remote CPU fallback) | hf | faster-whisper conversion of Whisper large-v3 or large-v3-turbo, size from Task 3 | MIT | no |
| `align_tr` | alignment | hf | `mpoyraz/wav2vec2-xls-r-300m-cv7-turkish` | CC-BY-4.0 | no |
| `diar_community1` | diarization | hf | `pyannote/speaker-diarization-community-1` | CC-BY-4.0 | yes |
| `embed_wespeaker` | identity embeddings | hf | `pyannote/wespeaker-voxceleb-resnet34-LM` | CC-BY-4.0 (VoxCeleb data note) | check |
| `demucs_htdemucs` | separation | url | the htdemucs checkpoint listed in Demucs' remote files | MIT code; weights and MUSDB training data to verify | no |
| `translategemma_4b` | translation | ollama | `translategemma:4b` (digest) | Gemma Terms of Use (allowlisted) | no |
| `qwen3_4b_instruct` | rewrite | ollama | `qwen3:4b-instruct-2507-q4_K_M` (digest) | Apache-2.0 | no |
| `opus_mt_tr_en` | translation fallback | hf | `Helsinki-NLP/opus-mt-tr-en` | The SPEC says Apache-2.0. Check the card, because OPUS-MT also publishes under CC-BY-4.0. | no |
| `chatterbox_mtl` | tts, vc | hf | `ResembleAI/chatterbox` (revision) | MIT | no |
| `perth` | watermark | package | `resemble-perth` (pinned) | MIT | no |
| QC embedder | qc | hf or url, exact ONNX artifact pending | D-72 WeSpeaker ONNX selection, checked in Task 4 | verify | check |

- [ ] **Step 1:** Get Hugging Face revisions and weight hashes without downloading models on the Mac. Use existing metadata tooling or a bounded private Kaggle CPU session; run the example below remotely if its dependencies are not already available locally. Gated repositories need the authorized `HF_TOKEN` secret and accepted terms. Never print it.

```bash
uv run --no-project --with huggingface_hub python - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ.get("HF_TOKEN"))
REPOS = [
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    "mpoyraz/wav2vec2-xls-r-300m-cv7-turkish",
    "pyannote/speaker-diarization-community-1",
    "pyannote/wespeaker-voxceleb-resnet34-LM",
    "Helsinki-NLP/opus-mt-tr-en",
    "ResembleAI/chatterbox",
    # plus the Whisper repos chosen in remote Task 3
    # §19.2 existence check only (not locked): "ResembleAI/chatterbox-nano", "ResembleAI/chatterbox-flash"
]
for repo in REPOS:
    info = api.model_info(repo, files_metadata=True)
    print(repo, info.sha, (info.card_data or {}).get("license"), "gated:", info.gated)
    for s in info.siblings:
        if s.lfs:
            print("   ", s.rfilename, s.lfs.sha256, s.size)
EOF
```

- [ ] **Step 2:** Get the Ollama digests in the remote Task 3 environment: after its pull, run `ollama show <tag> --modelfile`; the `FROM` line holds the blob's sha256. Do not pull Ollama models onto the Mac.
- [ ] **Step 3:** For weights that come from a package or URL, pin the version and record the sha256 of the remote weight file. Record the selected provider/backend and source-package pin alongside the measured artifact provenance; CUDA/CPU variants must not silently use different unverified weights.
- [ ] **Step 4:** Re-read every model card at the pinned revision. Fill `license_spdx`, `commercial_ok`, `gated`, `attribution` and `notes` (training-data caveats).
- [ ] **Step 5:** Write the file. Each entry has this shape:

```json
{
  "schema_version": 1,
  "models": [
    {
      "id": "diar_community1",
      "role": "diarization",
      "source": "hf",
      "ref": "pyannote/speaker-diarization-community-1",
      "revision": "<commit sha printed by Step 1>",
      "files": [{"path": "<file printed by Step 1>", "sha256": "<sha256 printed by Step 1>"}],
      "license_spdx": "CC-BY-4.0",
      "commercial_ok": true,
      "gated": true,
      "attribution": "pyannote/speaker-diarization-community-1 by pyannote, CC-BY-4.0",
      "notes": ""
    }
  ]
}
```

- [ ] **Step 6:** Validate:

```bash
python3 - <<'EOF'
import json, re
lock = json.load(open("models.lock.json"))
ids = [m["id"] for m in lock["models"]]
assert len(ids) == len(set(ids)), "duplicate ids"
for m in lock["models"]:
    assert re.fullmatch(r"[0-9a-f]{40}|sha256:[0-9a-f]{64}|[0-9.]+", m["revision"]), m["id"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in m["files"]), m["id"]
print("ok", len(ids), "models")
EOF
```

- [ ] **Step 7:** Commit:

```bash
git add models.lock.json
git commit -m "Phase 0: models.lock.json"
```

### Task 8: `MODEL_LICENSES.md`, `NOTICE` and `config/license_allowlist.yaml`

**Files:**
- Create: `MODEL_LICENSES.md`, `NOTICE`, `config/license_allowlist.yaml` (paths per SPEC §18.3)

- [ ] **Step 1:** In `MODEL_LICENSES.md`, write one row per lock entry: id, role, ref@revision, license, `commercial_ok`, gated, attribution, notes.
- [ ] **Step 2:** In `NOTICE`, write:
  - the CC-BY-4.0 attributions (community-1, WeSpeaker, the Turkish aligner, and opus-mt if it is CC-BY);
  - the Gemma notice: "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms", with the use restrictions passed on.
- [ ] **Step 3:** Write `config/license_allowlist.yaml`:

```yaml
# Custom model licenses allowed by SPEC §4.1. Each entry needs a note.
- license: gemma-terms-of-use
  models: [translategemma_4b]
  url: https://ai.google.dev/gemma/terms
  note: Commercial use allowed. Pass the use restrictions on to users and ship the Gemma notice in NOTICE.
```

- [ ] **Step 4:** These files are hand-written for now. `scripts/license_report.py` (§4.2) is built test-first in Phase 1, next to the license gate, and must regenerate them byte for byte.
- [ ] **Step 5:** Commit:

```bash
git add MODEL_LICENSES.md NOTICE config/license_allowlist.yaml
git commit -m "Phase 0: model licenses and NOTICE"
```

### Task 9: `THIRD_PARTY_LICENSES.md`, first version (§4.4; Q-33)

**2026-11-03 progress:** D-94 records the owner's approved narrow exception and
SPEC §4.4 now contains its exact scope. Q-49's policy question is closed. The
next authorized step is the bounded remote environment/license report under
`scripts/spikes/kaggle_env_audit/PLAN.md`; full artifact hashes, installed/native
identity, bundled/transitive notices and exclusions still need verification.

**2026-11-02 progress:** exact license-entry bytes were read from all 13 pinned
NVIDIA wheels and the NumPy Linux wheel without installing or reading library
payloads. The runtime terms review records notice hashes and important
delivered/web differences. Q-49's concrete policy proposal awaited the owner at
that date and was approved as D-94 on 2026-11-03; full wheel verification and
resolved-environment coverage are still pending.

**2026-11-01 progress:** the TTS audit's dependency JSON records declarations
for the explicit smoke pins, not a complete resolved environment. Apply D-94's
scoped exception and finish the full audit before claiming SPEC §4.4 clearance
or launching another model comparison. Preserve
vendored Apache-2.0 source notices alongside Chatterbox's root MIT license.

**Files:**
- Create: `THIRD_PARTY_LICENSES.md`

- [ ] **Step 1:** List the direct dependencies the spec names, with licenses taken from PyPI metadata:
  - **Core:** FastAPI, pydantic-settings, numpy, soundfile (bundles libsndfile, LGPL), librosa, inflect, yt-dlp.
  - **Enabled remote providers:** torch, torchaudio, transformers, faster-whisper, ctranslate2, whisperx, pyannote.audio, silero-vad, demucs, chatterbox-tts, resemble-perth, sentencepiece, and the selected ONNX Runtime/embedding dependencies. Native Mac `mlx`/`mlx-whisper` are deferred; audit them separately only if that profile is later enabled.
  - **Frontend:** react, vite, typescript.
- [ ] **Step 2:** Audit the actual remote per-provider environments from Task 3, not an unrelated Mac cache. Export `uv pip list --format json`, package/source pins and license metadata for each environment, plus the Ollama runtime dependencies where applicable. Audit the local core/frontend separately. Flag GPL, AGPL and unknown licenses; keep runtime and dev-only packages distinct.
- [ ] **Step 3:** Record the known flags and Q-33's outcome:
  - `pykakasi` (GPL-3.0-or-later), required by chatterbox-tts 0.1.7;
  - `gradio` (heavy and unused);
  - `spacy-pkuseg` (hidden Chinese segmentation download; D-88).
  - All three are excluded by D-77/D-88. S4a verifies the blocked tr/en path; a clean explicit-dependency/no-deps install is still required when building the provider environment.
- [ ] **Step 4:** Commit:

```bash
git add THIRD_PARTY_LICENSES.md
git commit -m "Phase 0: first third-party license audit"
```

### Task 10: `config/defaults.yaml` and the Turkish blacklist

**Depends on:** Tasks 3–6. Loudness is already decided by D-68/D-79.

**Files:**
- Create: `config/defaults.yaml`, `config/hallucination_blacklist.tr.txt`

- [ ] **Step 1:** Write the blacklist file, one phrase per line:

```
izlediğiniz için teşekkür
altyazı
abone olmayı unutmayın
abone olun
beğenmeyi unutmayın
bir sonraki videoda
m.k.
```

- [ ] **Step 2:** Verify the blacklist against the rule already in SPEC §8.5 (D-73(f)); carry it into Phase 2 implementation/tests (Review Focus 1):
  - Normalize both the text and the phrases: map `İ→i` and `I→ı`, then apply `str.lower()`, then strip punctuation.
  - Match a phrase as a whole word sequence.
  - Bare "altyazı" ("subtitle") matches only in segments of ≤ 4 words, so real dialogue about subtitles survives.
  - Phase 2 tests: "İzlediğiniz için teşekkür ederim." is flagged; "Altyazıyı aç." is not.
- [ ] **Step 3:** Write `config/defaults.yaml`. List every §6.5 key with its value and a comment naming its source (`# D-63`, `# D-93`, `# remote Task 3`, `# provisional: Task 6`). Bind execution/device defaults to the remote profile; do not make Mac MPS or a local model cache a requirement.
  - **Already decided:**
    - separation `demucs_htdemucs`;
    - `cfg_weight` 0.5, with 0.3 as the per-voice fallback;
    - short lines 1.0 s / 1.5 / 0.3 s; guard 0.12; tempo 1.10 / 1.25;
    - budgets 0.95 / 0.9; rewrite rounds 2; `FIT_TERMINAL_POLICY=truncate`;
    - hallucination 0.6 / −1.0 / 2.4; pass 2 −0.8 / 0.5;
    - `keep_alive` 0; `num_predict` 160 / 100;
    - `MAX_VIDEO_MINUTES` 120; `TRUE_PEAK_TARGET_DBTP` −2.0.
    - loudness: match original integrated loudness clamped to −24…−14 LUFS; −16 LUFS fallback when unmeasurable or below `QUIET_LUFS` (−40 LUFS), with warning (D-68/D-79).
  - **From remote Task 3, S2 and Task 6:**
    - ASR size and backend; TTS backend;
    - `ASR_INPUT`, `DIARIZATION_INPUT`;
    - `TTS_MAX_CHARS`, exaggeration, `TTS_VC_LOCK`, reference length;
    - all identity, drift and separation thresholds.
- [ ] **Step 4:** Validate: `uv run --no-project --with pyyaml python -c "import yaml; yaml.safe_load(open('config/defaults.yaml'))"`
- [ ] **Step 5:** Commit:

```bash
git add config/defaults.yaml config/hallucination_blacklist.tr.txt docs/SPEC.md
git commit -m "Phase 0: defaults and Turkish blacklist"
```

### Task 11: Phase 0 report

**Files:**
- Modify: `docs/spikes.md`, `docs/feasibility.md`, `docs/OPEN_QUESTIONS.md`

- [ ] **Step 1:** Add a "Phase 0 summary" at the top of `docs/spikes.md`:
  - the chosen default per role (model, size, backend);
  - the combined Mac-coordination/private-one-T4 90-minute projection against §2 criterion 7, including local work, setup/model downloads, queues and transfers; exclude only human review in `PAUSED`, and label estimates and unmeasured intervals explicitly;
  - each §19 item with its outcome.
- [ ] **Step 2:** Mark the verdicts in §0 of `docs/feasibility.md` as superseded by `docs/spikes.md`.
- [ ] **Step 3:** Each item left in `docs/OPEN_QUESTIONS.md` names the phase that will answer it, with the owner's sign-off.
- [ ] **Step 4:** Commit:

```bash
git add docs/spikes.md docs/feasibility.md docs/OPEN_QUESTIONS.md
git commit -m "Phase 0: summary"
```

### Task 12: Cleanup and approval

- [ ] **Step 1:** Prepare the exact local/Kaggle material inventory for Q-46, then obtain explicit owner authorization before irreversible deletion. CC-film calibration cannot justify further Kaggle use contrary to D-85. Preserve permitted aggregate numbers and reports; follow `docs/footage.md` for use limits.
- [ ] **Step 2:** For GitHub (Q-34):
  - add `scripts/spikes/**/review_*.md` to `.gitignore`;
  - untrack the existing files with `git rm --cached`;
  - rewrite history only if the repository is public and the owner asks for it.
- [ ] **Step 3:** Commit with `git commit -m "Phase 0 complete"`. Push only with the owner's OK.
- [ ] **Step 4:** The owner approves Phase 1; then the Phase 1 plan is written.
