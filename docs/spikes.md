# Spike results

Measured results from Phase 0 spikes. Desk research lives in `docs/feasibility.md`. Defaults are not chosen yet; that needs S2 and S3.

## Q-50 CPU static collection (run November 23; verified November 24, 2026)

The single private CPU collection passed: three pinned wheels, **12,940,492
archive bytes**, **2.406 seconds** collector time, complete artifact/METADATA/
RECORD checks and reported scratch removal. All **2,263 returned files /
3,002,550 bytes** verified locally, including three delivered LICENSE files and
2,255 Python notice excerpts. CPU/GPU settings and saved source matched; no
candidate package install/import, model download/execution or voice input.
All 437 stdlib spike tests pass. This one authorization is consumed.

Initial notice review found Apache/MIT/BSD declarations and Apple original-term
references. Twenty-five additional public C/CUDA/Cython source texts matched
wheel member hashes; original/vendor notice mapping remains open. No blanket
license/runtime clearance. The future environment probe still needs a complete
coordinator/installed audit path and fresh scoped GCC/Triton decision.

The final resumed transfer took 196.563 seconds. API/transfer failures and an
overnight approval-service usage interruption made submission-to-local-retrieval
**19h10m17.902s**. Queue/setup are not independently bracketed; this is not TTS
timing or Q-19 acceptance. Hardware/measurement limits and retrieval issues are
in the [full report](audits/2026-11-24-qwen-static-wheels.md).

## Q-50 static audit/probe preparation (2026-11-23)

**Preparation only; no remote result.** The [staged proposal](proposals/2026-11-21-qwen-environment-probe.md)
and `scripts/spikes/kaggle_qwen_probe/` now contain a reviewed CPU ZIP collector,
inspector and packager for the three changed wheels, plus a disabled future
import/FP16 probe. The CPU scope is 12,940,492 archive bytes inside 16 MiB,
600 seconds, bounded JSON/notices only, no package import or model/voice input.
Main review required collection and human review of changed contents/notices
before considering the future Qwen runtime. No new policy decision was made.

All 429 stdlib spike tests pass, including 54 new tests with synthetic archives
and doubles. Source/profile/overlay hashes, byte accounting, generated-source
syntax and private CPU dry packaging passed. Collector failures keep unvalidated
evidence out of saved outputs; outer timeout cleanup owns downloaded scratch.
Static execution and runtime policy flags remain false. No wheel/model download,
install, target-package import or remote submission occurred. Q-50 and Phase 0
remain open; no performance or watermark qualification is claimed.

## Q-50 source checks and dependency preparation (2026-11-20)

**Model-free checks only; no Qwen benchmark.** The 12Hz overlay now requires
pinned snapshot validation before its model/processor/core/embedded-tokenizer
loads and rejects caller replacement/redirect options. The real-Perth wrapper
explicitly requests `round=False` and rejects malformed, non-finite or silent
floating-point mono input/output. Four modified upstream files retain their
notices and gain change headers. Raw generation/tokenizer algorithms are
unchanged; direct upstream generation/decode remains unwatermarked.

All **375 stdlib spike tests** pass, including 38 Qwen checks with synthetic
snapshots and provider doubles. Main-agent dry generation/hash checks passed;
208 preserved pinned-source/V3 runner/profile/result hashes match. The generated
receipt still records runtime/watermark qualification as false. Real loading,
sample-rate compatibility, saved-waveform/mix detection and hashing overhead
remain unmeasured. See the [entry-point boundary](../scripts/spikes/tts_qualification/README.md).

The [dependency preparation](audits/2026-11-20-qwen-runtime-preparation.md)
records a 62-package metadata projection with three changed/added packages and
Perth's undeclared imports. It is not a resolved lock or installed audit; Torch's
declared Triton requirement remains missing and no Qwen omission is approved.
Only source and public text metadata were read; no runtime binary/model download,
install or remote run. Next is a concrete bounded artifact-audit/probe proposal;
consented references and the remaining Q-50/Phase 0 gates stay open.

## D-98 V3 sustained timing (run November 18; verified November 19, 2026)

All eighty built-in-voice English lines completed on one visible Tesla T4:
183.6 s audio in 197.676 s generation, **RTF 1.0767**. Peak CUDA allocation
stayed at **3.139 GiB** across the measured batch. Full generation-loop wall
time was 200.533 s; whole runner 548.717 s. All eighty raw Perth readings were
finite (0.984459–1.0; 60 exactly 1.0), with zero network/compiler/hub/Cangjie/
pkuseg attempts. All returned notices/identities and seven sample WAVs verified;
source and runtime/model scratch cleanup reported complete. 364 local stdlib
checks passed before the single submission.

Queue/launch wait was **48m24s–48m55s**. Retrieval happened the next day, making
calendar submission-to-local-retrieval **14h32m17s**; that handoff gap is not
compute time and is not silently excluded from Q-19 accounting. This remains a
three-minute TTS sample, not whole-pipeline acceptance, cloning/voice consistency,
formal quality or production selection. D-98 is consumed. See the
[full report](audits/2026-11-19-d98-v3-longform.md).

## D-95 eager Nano without Triton (run 2026-11-11; verified 2026-11-15)

**Passed for the approved short built-in-voice English trial.** The private
one-visible-T4 run passed fixed-environment collection and a model-free
import/CUDA/SDPA probe before downloading the nine pinned model files. Nano
produced **7.08 s audio in 2.4141 s** after warmup (**RTF 0.34098**). All three
real Perth rounded results matched the earlier 1.0 baseline; local WAV hashes,
format and non-silence checks passed. Setup/probe/inference recorded zero hidden
network attempts and zero compiler attempts. Both workers recorded two benign
Triton absence checks. [Full result and pins](audits/2026-11-15-d95-eager-trial.md).

Remote elapsed was **258.537 s**, excluding queue/launch and result transfers.
Downloads totaled **5,006,742,623 bytes**, within 6 GiB. Verified 93 original
artifacts, 95 installed distributions, 25,459 RECORD entries, 319 native files,
186 delivered notice entries and six supplemental source notices. No excluded
packages or unexpected dependency conflicts were present; `pip check` correctly
reported the four approved omissions. Returned evidence/audio: 179 files,
12,666,216 bytes. Scratch and source cleanup were reported successful. Driver
580.178.04, Python 3.11.16, CUDA 12.4; two T4s were allocated, one visible/used.

Results were retrieved after a chat interruption; the November 11–15 gap is
not compute or queue time. Raw rounded Perth values are not confidence scores;
audio bytes differ from the older smoke, with no perceptual parity claimed.
The later local extraction-resource callback was not in the remote snapshot;
151 local stdlib tests pass. D-95’s one trial is complete and Q-51’s bounded
qualification is closed. Production selection/audit, V3/Qwen qualification,
consented/eligible footage, end-to-end speed/quality and Phase 0 exit remain.

## Q-51 static OpenMP provenance comparison (2026-11-07)

**Passed for the inspected sections; no model inference.** The private CPU-only
Kaggle audit verified the complete pinned Torch wheel and CentOS RPM, then
compared their OpenMP libraries as data. ELF identity, GNU build ID, all four
executable sections and `.rodata` match. Only `.dynamic`, `.dynstr` and `.dynsym`
have changed section contents; full library bytes differ. This supports the
recorded packaging-repair origin without claiming a reproduced build or RPM
signature check. [Full result and evidence](audits/2026-11-07-q51-static-comparison.md).

The audit downloaded 766,877,808 bytes in remote scratch and took 9.679 seconds,
excluding queue/launch/transfers. GPU/TPU were disabled; no package or inspected
binary was installed, loaded or executed. Only two JSON reports and one log
returned (33,169 bytes). Remote/source scratch cleanup was reported successful;
local verification matched the uploaded source, modules, pinned artifacts and
returned-file hashes. The host standard Python was used; this is not a provider
performance test or a Mac model result. All 112 stdlib spike tests pass.

The [exact Q-51 proposal](proposals/2026-11-07-eager-tts-trial.md), reviewed on
November 10, now requests four named GCC runtime components and one bounded
Nano trial without Triton. Its 93 retained runtime artifacts and nine model files
are pinned. Owner approval and runner/preflight qualification remain; no new
inference, spec amendment, model selection or Phase 0 completion is recorded.

## D-94 private environment audit (2026-11-04–06)

**Collection and local verification passed; full runtime clearance remains open
under Q-51.** The [November 6 report](audits/2026-11-06-tts-environment.md) records
version 2's 154.068 s execution, 94 original artifact SHA256 matches, 96 installed
distributions, 25,785 verified RECORD entries, 329 native files and 186 locally
verified notice entries. All 14 D-94 artifacts and 17 prior notice hashes match.
Returned JSON/text totals 12,411,905 bytes. There were no installed-file errors,
unrecorded native files, excluded packages, ML imports or inference. Two T4s were
allocated; only GPU 0 was visible to children. Driver 580.178.04, Python 3.11.16;
scratch cleanup was reported successful. Rounded GPU quota fell from 29.87 h to
29.82 h. These timings exclude queue/launch and local transfers.

The audit found additional GCC components in SciPy/scikit-learn, an unmapped
Torch OpenMP library and separately bundled NVIDIA tools/libraries in Triton.
Four missing top-level source notices were recovered at pinned commits, without
claiming that they clear every compiled dependency. Q-51 pauses new inference in
this environment pending component/provenance review and any necessary scoped
owner decision. Static qualification may continue. No production model was chosen.

The owner approved Q-49's narrow exception on 2026-11-03. D-94 was recorded
before applying the exact proposed SPEC §4.4 text. The policy covers the
recorded thirteen NVIDIA wheels and NumPy's exception-covered GCC runtime for
private remote use; full artifact and installed-environment review is still
required. No redistribution, driver installation or production selection follows.

The next experiment is in `scripts/spikes/kaggle_env_audit/PLAN.md`. It installs
and inventories the existing TTS dependency profile in private Kaggle scratch,
without standalone model weights, media or inference. Only bounded JSON and
license text may leave scratch. Local checks use stdlib and synthetic package
fixtures. Before submission, the live account reported **29.87 GPU hours**
remaining; all eight earlier VoxShift notebooks were terminal, and the new audit
notebook was absent from the owner's inventory. This is preparation, not a new
model benchmark or completed runtime clearance.

Version 1 on 2026-11-04 stopped at `gpu_inventory`: `nvidia-smi` returned 12
after 0.201 s; the complete audit runner lasted 0.204 s. NVIDIA documents this
as an NVML shared-library lookup/load failure in its
[nvidia-smi reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html).
The runner had dropped the host's `LD_LIBRARY_PATH`. Version 2, prepared on
2026-11-06, preserves that operational variable while still excluding secrets,
`LD_PRELOAD` and `PYTHONPATH`; no driver was installed or changed. A regression
failed before the fix and the full local stdlib suite passed **95 tests** after
it. Version 2 passed GPU preflight with the host library path preserved.

Version 1 downloaded zero package bytes, loaded no model and reported successful
environment/source scratch cleanup. Its returned identity hashes match the
independently pulled private notebook source. Evidence is under
`scripts/spikes/kaggle_env_audit/out/run1/`; version 2 has a separate submission
receipt and output directory. The pre-retry quota still showed 29.87 GPU hours.

## Runtime terms review — license text only (2026-11-02)

The [Q-49 review](audits/2026-11-02-runtime-terms.md) and evidence JSON cover all
13 NVIDIA wheels required by the current Torch 2.6.0 Linux pin and the NumPy
1.26.4 CPython 3.11/Linux wheel. Bounded HTTP range reads retrieved 287,248 bytes
of ZIP metadata/header and license-entry data, yielding 17 notice texts. Notice
SHA256s were computed; publisher full-wheel SHA256s remain unverified. No model,
executable/library payload, package installation, ML import or Kaggle run.

The exact notices distinguish NVIDIA component terms and web/metadata
discrepancies, GCC-exception-covered `libgfortran` and LGPL `libquadmath`. A
[concrete private-execution policy amendment](proposals/2026-11-02-runtime-license-policy.md)
was prepared for the owner; D-94 approved it on 2026-11-03 and amended SPEC §4.4.
Q-49 is closed. The amendment does not authorize redistribution or waive the
remaining environment audit. Existing
performance and watermark measurements are unaffected.

## TTS audit handoff — metadata only (2026-11-01)

[Audit and next experiment gates](audits/2026-11-01-tts.md), with accompanying
candidate/dependency JSON, verify the exact source/model pins for Chatterbox V3,
English, Turbo, Nano and Qwen3-TTS Base 0.6B/1.7B. This is source/license research,
not a new benchmark: no weights, package installs, ML imports or inference on
either host. Existing D-91/D-92 timing and watermark results are unchanged.

Findings: V3 needs an explicit selector and still uses `s3gen.pt`; its tokenizer
attempts an unpinned Cangjie lookup even on tr/en. Nano/Turbo ignore CFG and
exaggeration. Qwen needs qualified offline loading, minimal dependencies and
Perth integration. Model-card MIT/Apache-2.0 declarations do not clear complete
runtime environments. Q-49 records proprietary CUDA packages outside the current
runtime allowlist and pauses new GPU benchmarks pending a policy decision;
Q-50 records Qwen qualification. Full dependency/notice review and production
selection remain open. No model lock or SPEC amendment was made.

## Kaggle saved-checkpoint resume — Nano (2026-10-31)

**Outcome: passed for a controlled pause and fresh-notebook resume.** D-92
continued the successful smoke test with twelve self-authored English lines and
one built-in voice. Private notebooks
[voxshift-batch-start](https://www.kaggle.com/code/mohammadkaifsaiyad/voxshift-batch-start)
and [voxshift-batch-resume](https://www.kaggle.com/code/mohammadkaifsaiyad/voxshift-batch-resume),
both version 1, each had a 1,200-second limit. The start notebook had no inputs;
the resume notebook attached only the start notebook's synthetic output. Remote
privacy, attached sources and uploaded code checksums were verified for both.

| Measure | First session | Fresh resume session |
| --- | --- | --- |
| Result | Paused after six items | Completed all twelve items |
| Newly generated / reused | 6 / 0 | 6 / 6 |
| New audio | 15.96 s | 18.20 s |
| New generation time, after warm-up | 4.6778 s | 5.1252 s |
| Generation RTF | 0.29310 | 0.28161 |
| Environment/model setup | 78.15 s | 70.42 s |
| Model load | 7.41 s | 7.24 s |
| Warm-up, excluded from generation RTF | 13.51 s | 13.28 s |
| Script elapsed, including setup | 125.14 s | 117.42 s |
| Peak allocated CUDA bytes | 1,976,668,672 | 1,980,051,968 |
| Exported checkpoint | 610,200 bytes | 1,305,966 bytes |
| Inference network attempts | 0 | 0 |

Both sessions received two Tesla T4s (15,360 MiB each, driver 580.178.04), with
only GPU 0 visible to the worker. They used the same source pin
`5de7a54aa4e5e2baadb0182dde554908b48b85c2`, Nano model revision
`71ccd1d0081b430592cea481f4307e764e07bc64`, nine model-file hashes and recorded
package versions as the smoke test below. Fresh model loading restored the
same built-in `conds.pt` hash; a fixed seed is derived from job/speaker identity.
All three excluded optional modules remained blocked. Model weights stayed in
remote scratch; no film, reference recording or secret was attached.

The checkpoint binds to job hash
`b5df48ad02d50ab0924c763d4b6cc2c5d26d746a11a1f4d507e01eb7b36a13e9`.
The second submission required the independently verified first ZIP hash
`6ac545d320985a36756a1a9e8d62ba82804f82fa3230dcb194bf1c0f44dc8327`.
The final ZIP hash is
`ca390a3bb01c9fb9b6ff9f121077bfebaa995694312cfaaaedc6fe9aafde8f3b`.
Local stdlib validation checked complete archive/schema boundaries, hashes,
mono 24 kHz PCM16 format, non-silence and measured durations. All six original
result rows and WAV hashes are unchanged; only IDs `line_006`–`line_011` were
generated in the new session. All twelve raw Perth scores are 1.0.

Total generated audio is **34.16 s**, with **9.803 s** of measured generation.
The two scripts used **242.56 s** combined; these script timings exclude Kaggle
queue/launch time and local transfers. The resume notebook was observed queued
before running. This is not an end-to-end speed result. Live GPU quota moved
from 29.94 h before the experiment to 29.90 h after the first run and **29.87 h**
after the second; displayed readings are rounded.

Code and reproduction steps: `scripts/spikes/kaggle_batch/`. Evidence:
`out/run1-start/audit.json`, `out/run1-resume/audit.json`, their `voxshift-batch/`
reports, and `out/*-submission.json` under that directory. Main-agent review
verified the implementation, remote metadata and returned artifacts. All
**56 stdlib spike tests** pass (26 new checkpoint/runner/package checks).

**Limits:** deliberate saved-output pause, not a `kill -9` or lost-session test.
Unsaved Kaggle outputs may be lost. This verifies exact conditioning identity
and reuse, not perceptual voice consistency, multi-actor state, restored drift
centroids, cast/translation review or full dubbing. The experimental snapshot
rejects the whole checkpoint after any input change; it is not the future
DB-backed selective invalidation engine. Nano remains a candidate, the release
architecture/reference remains Q-43, and Phase 0's license/defaults/footage
exit files remain unfinished.

## Kaggle execution smoke test — Nano (2026-10-31)

**Outcome: passed for short GPU inference and artifact transfer.** Authorized
by D-91 after the owner chose to skip local model execution (D-90). The private
notebook [voxshift-smoke](https://www.kaggle.com/code/mohammadkaifsaiyad/voxshift-smoke),
version 1, ran `scripts/spikes/kaggle_smoke/run_smoke.py` with a 1,200-second
limit. Pulling remote metadata verified private visibility, empty data-source
lists, and an exact source checksum match. No film, contributor reference, or
secret was attached. The pre-run account quota reported 30 GPU hours available;
the post-run counter reported 0.06 h used and 29.94 h remaining.

| Measure | Result |
| --- | --- |
| Allocated hardware | 2 × Tesla T4, 15,360 MiB each; only visible GPU 0 used |
| GPU driver | 580.178.04 |
| Source pin | `5de7a54aa4e5e2baadb0182dde554908b48b85c2` |
| Model | `ResembleAI/chatterbox-nano`, `71ccd1d0081b430592cea481f4307e764e07bc64` |
| Model download | Nine checked files, 1,942,099,748 bytes; weights stayed in Kaggle scratch |
| Voice/input | Built-in voice; three self-authored English sentences; no cloning |
| Setup | 164.77 s |
| Model load | 7.30 s |
| Warm-up, excluded | 13.22 s generation for 2.72 s audio |
| Timed generation | 2.1289532 s for 7.08 s audio |
| Aggregate RTF | 0.3006996, about 3.33× realtime generation |
| Peak CUDA allocation | 1,967,828,992 bytes (1.83 GiB) |
| Whole smoke-test elapsed | 209.12 s |
| Raw Perth scores | 1.0 on all three outputs |
| Inference network attempts | 0 |
| Excluded modules | `pykakasi`, `gradio`, `spacy_pkuseg` all blocked |

Evidence: `scripts/spikes/kaggle_smoke/out/run1/voxshift-smoke/results.json`,
`worker.json`, and `model-manifest.json`. The worker records source-file hashes,
exact installed versions, every downloaded artifact hash/size and upstream ETag,
and synchronized per-line timings. Warm-up, load, setup, detector work, and export
are excluded from the generation RTF; the whole-run elapsed includes them.

The returned 267,471-byte bundle passed manifest/checksum validation. Its result
JSON matches the separately fetched result. WAVs were independently checked on
the Mac using only stdlib: mono 24 kHz PCM16, non-silent, with durations
2.60 / 2.44 / 2.04 s matching the report. Both main-agent and independent
subagent recomputations agree. Thirty model-free spike checks pass, including
twelve new smoke-test checks. No ML ran on the Mac.

**Limits:** one short built-in-voice experiment. It establishes a working
Kaggle GPU/dependency/offline-inference/result-transfer path. Voice similarity,
Turkish-reference accent, intelligibility/WER, cast review across notebook runs,
full fitting/mixing/rendering, long-job checkpoints/recovery, watermark survival
after processing, and end-to-end ≤ 3× acceptance remain unmeasured. Do not use
the warm short-clip RTF as a 90-minute pipeline result or silently adopt Nano as
the production TTS default. Q-43 and the Phase 0 exit files remain open.

## Reference machine (2026-10-07)

The owner's Mac (SPEC §18.1), checked after `brew install ffmpeg`. FFmpeg checks cover SPEC §19 item 11 and Q-08. Test media were synthetic (`testsrc`) and lived in a `mktemp -d` dir that was deleted afterwards.

| Item | Value |
| --- | --- |
| Chip | Apple M1 Pro (8 performance + 2 efficiency cores), arm64 |
| RAM | 16 GB |
| macOS | 27.0.1 |
| Free disk (home volume) | 57 GiB of 460 GiB |
| Tools on PATH | `uv` 0.12.10; `ollama` 0.19.0 (server not running at check time); `ffmpeg`/`ffprobe` 9.0.2 (Homebrew). `deno` absent |

### FFmpeg

- **Version:** `ffmpeg version 9.0.2` and `ffprobe version 9.0.2`, Homebrew (`/opt/homebrew/bin`), built with Apple clang 21.0.0.
- **License flags:** `--enable-gpl` and `--enable-version3` are set, so this is a GPLv3 build. `--enable-nonfree` and any `libfdk` are absent. SPEC §4.4 allows a GPL build here because FFmpeg is installed by the user, run as an executable and not redistributed.
- **External libraries:** libsvtav1, libopus, libx264, libmp3lame, libdav1d, libvmaf, libvpx, libx265, openssl, videotoolbox, audiotoolbox.

| Filter | Present |
| --- | --- |
| `loudnorm` | yes |
| `sidechaincompress` | yes |
| `atempo` | yes |
| `ebur128` | yes |
| `alimiter` | yes |
| `pan` | yes |

`rubberband` (GPL-only; SPEC §4.4 forbids depending on it) is not in this build.

**Encoders:** native `aac` present (`aac_at`, AudioToolbox, also present; SPEC §11 uses native `aac`). `mov_text` present. `libfdk_aac` absent.

### MP4 stream copy (Q-08)

Method: a 3 s `testsrc` 320×240 clip encoded to MKV (WebM for VP9), then `ffmpeg -i in -i t.srt -map 0 -map 1 -c copy -c:s mov_text -movflags +faststart out.mp4` with a one-cue SRT, checked with `ffprobe`.

| Codec | Encoder used | MP4 stream copy (tag) | `mov_text` (tag) | Notes |
| --- | --- | --- | --- | --- |
| h264 | `libx264` | ok (`avc1`) | ok (`tx3g`) | — |
| hevc | `libx265` | ok (`hev1`) | ok (`tx3g`) | `-tag:v hvc1` not needed for the remux; with it the tag is `hvc1`. Playback in Apple players (often reported to need `hvc1`) not tested |
| vp9 | `libvpx-vp9` (WebM input) | ok (`vp09`) | ok (`tx3g`) | No `-strict experimental` needed |
| av1 | `libsvtav1` | ok (`av01`) | ok (`tx3g`) | `libaom-av1` and `librav1e` not in this build |

- Every output lasts 3.000 s and has `moov` before `mdat` (faststart applied).
- Every remux printed one harmless warning: the later `-c:s mov_text` overrides `-c copy` for the subtitle stream.
- Result: all four codecs in the default `MP4_COPY_CODECS` stream-copy into MP4 with `mov_text` subtitles on this build. Synthetic 8-bit clips only; real files (10-bit, HDR, unusual profiles) not tested.

**Deferred:** MPS availability needs torch → spike S4. (S4a shows MPS is available and works with torch 2.6.0.)

## S4a — Chatterbox TTS on the Mac (2026-10-07)

**Model identity clarified on 2026-10-31:** this experiment used multilingual
**V2**, not V3. `out/s4a/fetch.json` records
`t3_mtl23ls_v2.safetensors` at revision
`5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`, and the installed loader explicitly
loads that filename. The measurements below remain valid for that recorded V2
baseline; they do not measure the spec's V3 candidate. See Q-18 and S4b below.

- **Scope:** only Chatterbox Multilingual (D-66). No other model was downloaded.
- **Code:** `scripts/spikes/mac_s4/run_s4a.py`. Results: `scripts/spikes/mac_s4/out/s4a/run1/results.json`. Logs hold indices and character counts only. Audio is git-ignored.
- **Setup:**
  - `chatterbox-tts` 0.1.7, torch 2.6.0, transformers 5.2.0, Python 3.11.16.
  - Model `ResembleAI/chatterbox` at revision `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`.
  - Settings as in S3d: `cfg_weight` 0.5, exaggeration 0.5, seed 1000 + line, one warm-up generation excluded.
- **Input:**
  - Reference: 11.8 s of ISLIK `SPEAKER_01` (165.4–177.2 s, one continuous stretch, original mix).
  - Text: the 16 English lines that S3d produced for ISLIK (6–78 characters each).
  - 3 Turkish sentences of our own, for the import check.
- **Process:** the subagent that ran S4a stalled while starting a repeat run. The main agent reviewed run 1 and wrote this section.

| | CPU | MPS |
| --- | --- | --- |
| Load + conditioning | 12.2 s + 12.3 s | 15.4 s + 10.6 s |
| Generation, 16 lines | 290 s for 40.1 s of audio | 276 s for 41.2 s of audio |
| **RTF** (generation ÷ audio) | **7.24** | **6.71** |
| Per-line RTF | 6.5–9.0 | 5.0–9.5 |
| Peak memory | RSS 5.3 GB | RSS 4.8 GB; MPS driver allocation grew from 3.7 to **13.1 GB**; peak process footprint 19.7 GB (on 16 GB, so swapping) |
| Turkish check, 3 sentences | RTF 6.3–6.9 | RTF 11.8–16.7 |
| Ops falling back to CPU | — | none logged |
| Offline (`HF_HUB_OFFLINE=1`, network blocked) | OK | OK |

For comparison, the Kaggle T4 ran the same model on the same film's lines at RTF 1.43–1.60 (S3d) and 1.22–1.30 (S1). The Mac is about 4.5× slower.

**Disk:** venv 1.16 GB (torch 358 MB is the largest package); model 3.2 GB (`t3_mtl23ls_v2.safetensors` 2.14 GB, `s3gen.pt` 1.06 GB); uv cache 1.19 GB (APFS clones shared with the venv). Free disk afterwards: 50 GB.

### Findings

1. **Chatterbox on the M1 Pro is about 7× slower than real time, and MPS barely helps** (RTF 6.7 vs 7.2). Generation is an autoregressive token loop at batch size 1, so the GPU adds little.
2. **90-minute projection (estimate):** 55 min of English speech × 1.3 × RTF 6.71 ≈ **480 min (8 h) for TTS alone**. The whole pipeline's 3× budget is 270 min. This is clearly over the target, which per D-66 means the reference machine must be revisited. Even if a clean rerun halved the RTF, TTS alone would take about 240 min.
3. **MPS memory grows without bound.** The driver allocation rose from 3.7 GB to 13.1 GB over 16 lines, and the process footprint peaked at 19.7 GB on a 16 GB machine. A real provider must free the MPS cache (for example `torch.mps.empty_cache()` per item) or cap it (`PYTORCH_MPS_HIGH_WATERMARK_RATIO`). The swapping may have slowed the MPS run, especially the Turkish check.
4. **Q-33: `pykakasi` and `gradio` are not needed for English or Turkish.**
   - Neither is imported at module import or after English and Turkish generation.
   - With both blocked (`sys.modules[...] = None`), loading the model and generating English and Turkish still work.
   - `pykakasi` is imported only on the Japanese path (`chatterbox/models/tokenizers/tokenizer.py:81`, guarded, with a warning if missing).
   - Not yet tested: installing without them (`--no-deps` with an explicit dependency list). That gets tested when the TTS provider venv is built.
5. **New: a hidden download on every model load.** Chatterbox's multilingual tokenizer imports `spacy_pkuseg` (`tokenizer.py:193`), which downloads `spacy_ontonotes.zip` from GitHub on every load, whatever the language. That bypasses the license gate and offline rule (SPEC §4.2). With `spacy_pkuseg` blocked, only Chinese segmentation is skipped. The TTS environment should exclude `spacy-pkuseg` as well (Q-44).
6. **Forced stops are normal for this model.** Chatterbox's "forced EOS" warning appeared on 10 of 16 lines on CPU and 14 of 16 on MPS, and on 61 of 68 lines on the T4 in S3d. No line had a suspicious duration.

### Caveats

- **Not a clean benchmark:**
  - the Mac ran on battery (90% → 81%);
  - load average was about 10 on 10 cores, from other apps and parallel research subagents;
  - the Mac slept twice during the MPS run (idle sleep 20:33–20:38, lid closed 20:38–20:40).
- **Sleep and timing:** the timer (`time.perf_counter`) does not advance during sleep, so per-line times exclude it, but memory pressure after waking may have slowed some lines.
- **Next step:** a clean rerun (AC power, lid open, `caffeinate`, nothing else running, MPS cache freed per line) would give fairer numbers. It needs no downloads, because the model and venv are kept.
- **Lines:** 16 short dub lines (median about 30 characters), not 20. Short lines carry fixed per-call overhead.

### Run 2 — clean rerun (2026-10-08)

- **Why:** D-87. Same script and venv, same model revision, no downloads. Results: `scripts/spikes/mac_s4/out/s4a/run2/results.json`. How to run: `scripts/spikes/mac_s4/README.md`.
- **Same as run 1:**
  - the 16 English lines and 3 Turkish sentences;
  - `cfg_weight` 0.5, exaggeration 0.5, seed 1000 + line;
  - one warm-up generation, excluded;
  - `HF_HUB_OFFLINE=1` with the socket guard allowing no hosts. No host was attempted.
- **Different from run 1:**
  - **Voice:** Chatterbox's built-in default voice (`model.conds` from the repo's `conds.pt`; `prepare_conditionals` not called), not a cloned film voice (D-84).
  - `pykakasi`, `gradio` and `spacy_pkuseg` are blocked in the model process (D-77, D-88).
  - Memory is freed after every generation, untimed. On MPS: `synchronize`, `gc.collect`, `empty_cache`. On CPU: `gc.collect`.
  - Each run is wrapped in `caffeinate -dimsu`.
- **Process:** a subagent ran run 2 and wrote this subsection. The main agent reviewed it and recomputed the RTFs, the MPS memory peak and the voice and blocking settings from `results.json`.

| Conditions | CPU (09:58–10:04) | MPS (10:06–10:14) |
| --- | --- | --- |
| Power | AC, charging (83% → 86%) | AC, charging (87% → 91%) |
| 1-min load, before → after | 3.12 → 9.66 | 3.42 → 11.16 |
| Lid | open before and after | open before and after |
| Sleep (`pmset -g log`) | No sleep. One 5 s clamshell DarkWake (10:02:08–10:02:13, lid closed briefly) during line 09 | none |
| Process clock lost to sleep | 0 s | 0 s |
| `caffeinate` assertions | held for the whole run (from `pmset -g log`) | held for the whole run |
| Top CPU before | Brave Browser Helper 23%, WindowServer 16%, iTerm2 10%, kernel_task 10%, top 9% | WindowServer 24%, loginwindow 19%, WallpaperAerials 10%, kernel_task 10%, claude.exe 7% |
| Voice | built-in | built-in |

No load wait was needed (load was below 4 at both starts). The "after" loads include the benchmark's own threads.

| | CPU | MPS |
| --- | --- | --- |
| Load | 13.9 s | 15.3 s |
| Warm-up (excluded) | 16.7 s for 3.0 s of audio | 34.7 s for 6.4 s of audio |
| Generation, 16 lines | 238 s for 43.6 s of audio | 322 s for 49.8 s of audio |
| **RTF** (generation ÷ audio) | **5.45** | **6.47** (5.64 without line 03) |
| Per-line RTF | 4.98–8.08 (median 5.46) | 4.12–12.33 (median 5.74) |
| T3 speed (speech tokens per second) | 6.0 overall (5.7–6.2 per line) | 5.4 overall (6.8–9.2 per line, except 3.3 and 3.7 on lines 03–04) |
| Time in T3 / S3Gen | 183 s / 55 s | 233 s / 88 s |
| Peak RSS (`/usr/bin/time -l`) | 5.9 GB | 4.8 GB |
| Peak process footprint | 5.0 GB | **27.3 GB** (on 16 GB) |
| MPS driver allocation | — | 3.7 GB after load. Peak 19.4 GB right after a generation. After cleanup: about 4.9 GB through line 02, then 15.6–16.4 GB from line 03 on |
| Turkish check, 3 sentences | RTF 4.99 (5.00, 4.98, 5.00) | RTF 7.86 (5.45, 4.68, 13.13) |
| Forced-EOS / repetition warnings | 15 / 4 of 16 lines | 12 / 3 of 16 lines |
| Cleanup time (not in RTF) | 1.6 s | 4.0 s |
| Ops falling back to CPU | — | none logged |

| Run 1 vs run 2 | Run 1 | Run 2 |
| --- | --- | --- |
| CPU RTF | 7.24 | **5.45** (−25%) |
| CPU per-line RTF | 6.5–9.0 | 5.0–8.1 |
| MPS RTF | 6.71 | 6.47 (−4%); 5.64 without line 03 |
| MPS per-line RTF | 5.0–9.5 | 4.1–12.3 |
| Turkish RTF, CPU / MPS | 6.6 / 13.6 | 5.0 / 7.9 |
| MPS peak driver allocation | 13.1 GB | 19.4 GB |
| MPS peak process footprint | 19.7 GB | 27.3 GB |
| Load (CPU / MPS) | 12.2 s / 15.4 s | 13.9 s / 15.3 s |

**90-minute projection (estimate):**

- 55 min of English speech × 1.3 = 71.5 min of audio to generate.
- On CPU (the faster device): 71.5 × RTF 5.45 ≈ **390 min (6.5 h) for TTS alone**.
- On MPS: 463 min, or 403 min without the run-on line.
- The whole pipeline's 3× budget is 270 min, so TTS alone takes 1.44× the whole budget (run 1's estimate was 480 min).
- To fit TTS alone into 270 min would need an RTF of 3.78 or less. The rest of the pipeline would then have no time left.

#### Findings

1. **Clean conditions made CPU 25% faster (RTF 7.24 → 5.45), but it is still about 5.5× slower than real time.** CPU is the faster device on this Mac. The 90-minute target is still missed by a wide margin (projection above).
2. **MPS is not faster than CPU overall.**
   - On most lines its T3 loop is faster per token (6.8–9.2 vs 5.7–6.2 tokens/s).
   - Its S3Gen stage took longer per audio second (1.76 s vs 1.26 s).
   - One run-on line and memory pressure dominated its total.
3. **Freeing the MPS cache after every line did not keep memory bounded.**
   - Live tensors stayed at 3.25 GB throughout.
   - After the warm-up and lines 00–02, `empty_cache` brought the driver allocation back to about 4.9 GB.
   - After the 378-token line 03 it stayed at 15.6–16.4 GB to the end of the run, and the process footprint peaked at 27.3 GB on a 16 GB machine. A manual `sysctl vm.swapusage` right after the run showed 2.4 GB of swap in use.
   - Cause not investigated. `PYTORCH_MPS_HIGH_WATERMARK_RATIO` was not tested.
4. **MPS line 03 ran on.**
   - It produced 15.1 s of audio (13.2 s non-silent) for a 78-character line. The same line gave 5.7 s on CPU.
   - T3 generated 378 tokens at 3.3 tokens/s, so the line took 127 s, which is 39% of the MPS generation time.
   - The crude length check (characters ÷ 5 + 1.5 s = 17.1 s) did not flag it. Nobody has listened to it. The third MPS Turkish sentence (RTF 13.1) ran later, under the same memory pressure.
5. **The built-in voice works offline, and English and Turkish generate with `pykakasi`, `gradio` and `spacy_pkuseg` blocked** (none were loaded after the Turkish pass).
6. **Forced stops remain the norm** (15 of 16 lines on CPU, 12 of 16 on MPS), as in run 1.

#### Caveats

- **Voice differs from run 1** (built-in vs cloned).
  - Assumption: speed per audio second does not depend on the voice.
  - Chatterbox emits 25 speech tokens per second of audio, so RTF is set by the time per token.
  - Both voices give T3 a 150-token speech prompt.
  - This is not tested beyond that.
  - The voice does change the speech rate, so audio lengths differ between runs.
- **Single run per device.** Sampling differs between devices, so the same lines gave 43.6 s of audio on CPU and 49.8 s on MPS.
- **Lid closed for about 5 s during the CPU run (line 09):**
  - the Mac went to DarkWake, not sleep, and the process clock lost no time;
  - line 09's RTF (5.50) and token rate (5.7/s) match its neighbours.
- **CPU caffeinate check:** the script's live caffeinate check recorded nothing on the CPU run (it matched the wrong PID). It was fixed before the MPS run, and `pmset -g log` confirms the CPU run's assertions were held from 09:58:53 to 10:04:32.

## S4b — faster local TTS preparation (2026-10-31; not benchmarked)

**Direction:** D-89. The owner chose to investigate faster TTS on the Mac after
the clean S4a rerun. The Mac reference, 3× whole-pipeline target, production
defaults, and consent/license/watermark rules are unchanged.

**Existing evidence reviewed:** recomputing S4a run 2 from its recorded totals
gives CPU RTF `237.98 / 43.64 = 5.4533` and MPS RTF
`322.37 / 49.84 = 6.4681`. The earlier assumption of 55 min speech × 1.3 projects
389.9 min CPU / 462.5 min MPS for TTS, against 270 min for the whole pipeline.
These are estimates from a short experiment, not measured 90-minute jobs.

**First candidate:** official Chatterbox Nano, English output. Its
[model card](https://huggingface.co/ResembleAI/chatterbox-nano) declares MIT and
advertises CPU inference; its speed claim is not an M1 Pro measurement. The
[model metadata](https://huggingface.co/api/models/ResembleAI/chatterbox-nano)
reports an ungated model at revision
`71ccd1d0081b430592cea481f4307e764e07bc64`.

The three required weight files total **1,940,470,024 bytes (1.81 GiB)**:

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `t3_nano_v1.safetensors` | 869,899,204 | `72b110185087d945dbdf54dee4e333848e1811bdd5fd6cb16ceb8da50006f0c9` |
| `s3gen_meanflow.safetensors` | 1,064,875,036 | `d65cb687a2ed581ee6cc297e919ffefa63386944f42364ae13b78a594945514f` |
| `ve.safetensors` | 5,695,784 | `f0921cab452fa278bc25cd23ffd59d36f816d7dc5181dd1bef9751a7fb61f63c` |

Sources: upstream LFS pointers for
[T3](https://huggingface.co/ResembleAI/chatterbox-nano/raw/main/t3_nano_v1.safetensors),
[MeanFlow](https://huggingface.co/ResembleAI/chatterbox-nano/raw/main/s3gen_meanflow.safetensors),
and [voice encoder](https://huggingface.co/ResembleAI/chatterbox-nano/raw/main/ve.safetensors),
checked alongside the model revision above. Required built-in conditioning and
tokenizer files add roughly 2 MB. Fetch explicit files at the pinned revision;
the generic upstream downloader also matches an unused additional vocoder of
about 1.06 GB. Complete independently checked tokenizer/conditioning hashes are
still needed before a run.

**Source compatibility:** the installed `chatterbox-tts` 0.1.7 lacks Nano support.
Upstream source commit `5de7a54aa4e5e2baadb0182dde554908b48b85c2` provides
`ChatterboxTurboTTS.from_local(path, device="cpu", nano=True)` but also reports
version 0.1.7. Pin source identity, not the version string alone. Its
[loader](https://raw.githubusercontent.com/resemble-ai/chatterbox/5de7a54aa4e5e2baadb0182dde554908b48b85c2/src/chatterbox/tts_turbo.py)
loads `conds.pt` and applies Perth. Nano/Turbo ignore the multilingual CFG and
exaggeration controls. The pinned source has an
[MIT code license](https://raw.githubusercontent.com/resemble-ai/chatterbox/5de7a54aa4e5e2baadb0182dde554908b48b85c2/LICENSE);
the full provider/dependency license audit remains unfinished.

The installed official S3Gen constructor embeds the S3Tokenizer architecture
directly; inspection of `s3tokenizer` 0.3.0's `S3TokenizerV2.__init__` found no
download call in that path. This static check does not replace the real offline
load. Other MLX/Flash implementations still need their watermark and tokenizer
license paths verified before they satisfy the current project requirements.

**Prepared:** `scripts/spikes/mac_s4b/run_s4b.py` and its README. The runner uses
local, pinned, hash-checked snapshots; a built-in voice; twelve self-authored
English sentences; CPU first; no reference audio or downloader. It rejects
unsupported Nano loaders, hidden network attempts, missing hashes/conditioning,
and reused output directories. It excludes warm-up, export, cleanup, and detector
work from synchronized generation timing, and records memory, package/source
identity, per-line durations/RTF, and raw watermark scores. The 18 stdlib checks
in `tests/spikes/test_mac_s4b.py` pass; no application/provider implementation is
introduced.

**Blocked before download/run:** the initial Mac check found about 17.5 GiB free,
below the plan's 25 GiB download threshold. Free space is volatile and must be
rechecked immediately before a fetch. No new weights/source were downloaded,
packages installed, or TTS models run for this preparation. Resolve storage (or
obtain a concrete, narrower owner-approved exception), prepare a complete
manifest and compatible isolated source environment, then run CPU under
`caffeinate` and review timing, memory, and watermark results. Turkish-reference
accent/identity/intelligibility testing still requires consented voices later;
a built-in-voice speed pass alone cannot approve a production substitution.

## S1 — model families on Kaggle (run v4, 2026-10-05)

- **Setup:** Kaggle, 2× Tesla T4 (16 GB each; benchmarks used GPU 0 only), 33 GB RAM. Every model family ran in its own uv venv (Python 3.11).
- **Code:** `scripts/spikes/kaggle_s1/run_s1.py`. Raw output: `scripts/spikes/kaggle_s1/out/s1/` (`results.json`, `logs/`, `audio_samples/`).
- **Run time:** 27 minutes, including all installs and downloads.
- **Test audio:** fully synthetic, so no personal data was used:
  - Chatterbox's built-in voice reading 12 Turkish sentences, plus a pitch-shifted copy as a second speaker;
  - sine-tone "music" mixed 12 dB below the dialogue;
  - one 86 s clip and one 426 s clip.

### Results

| Family | Load s | Speed on T4 | 90-min projection (1× T4) | Peak GPU | Quality signal |
| --- | --- | --- | --- | --- | --- |
| Silero VAD (CPU) | <0.1 | 58–63× real time | 1.4 min | — | Recall metric not usable (see caveats) |
| faster-whisper large-v3-turbo (fp16) | 19 | 16–37× | 2.4 min | 4.1 GB | Turkish WER 20–26% (TTS + ASR combined, see caveats); language ID `tr` p = 0.999 |
| faster-whisper large-v3 (fp16) | 21 | 12–13× | 7.1 min | 4.1 GB | Turkish WER 16–31% |
| WhisperX alignment (Turkish) | 5.6 | 4.9× on speech | 11 min | 1.9 GB | Default model is `mpoyraz/wav2vec2-xls-r-300m-cv7-turkish`; 123 of 123 words timed, digits included |
| pyannote community-1 (4.0.7, run v5) | 4.8 | 19–24× | 3.7 min | 1.6 GB | Found **1 speaker instead of 2**: the synthetic speaker B is only a pitch-shifted copy of A (see caveats). Output exposes `speaker_embeddings` (per speaker, 256-d) and `exclusive_speaker_diarization` |
| TIGER-DnR | 1.7 | **1.2×** (slow) | **73 min** | 2.0 GB | Synthetic mix not informative (see caveats) |
| Demucs htdemucs | 2.8 | 13–20× | 4.5 min | 0.6 GB | Synthetic mix not informative |
| AST tagger | 3.9 | 38–62× | — | 0.6 GB | Labels Speech, Music (4 of 9 windows), and "Speech synthesizer" |
| opus-mt tr→en | 8.9 | 12 sentences in 0.9 s | <1 min | 0.7 GB | chrF 73.3 vs reference |
| TranslateGemma 4B (Ollama) | 88 (first call) | 56 tok/s; 0.46 s per sentence | 9 min | 3.7 GB | chrF 74.7 |
| TranslateGemma 12B (Ollama) | — | 18 tok/s; 1.42 s per sentence | ~28 min | 8.8 GB | chrF 74.6 (no better than 4B here) |
| Chatterbox Multilingual (0.1.7), Turkish | 39 | RTF 1.18 (0.85× real time) | — | 3.7 GB | — |
| Chatterbox Multilingual, English, cloned | — | RTF 1.22–1.30 | **87 min** (≈ 44 min on 2 GPUs) | 3.7 GB | English WER 1.2–2.3% (very intelligible) |
| Chatterbox Turbo, English, cloned | 39 | RTF 0.49 (2× real time) | 35 min | 3.3 GB | Not measured |

The TTS projection assumes ~55 min of English speech × 1.3 for audition, drift-gate regenerations and rewrites.

**90-minute estimate on Kaggle T4** (all stages measured, plus ~15 min for mix, render and validation and ~10 min session setup):
- With Demucs and the Multilingual TTS on one GPU: **≈ 2.4 h (1.6× video length)**; ≈ 1.7 h if TTS uses both T4s. This is within the ≤ 3× target (SPEC §2).
- With TIGER-DnR instead of Demucs: ≈ 3.5 h (2.4×).
- These are Kaggle T4 numbers. **The Mac has not been measured.**

### Findings

1. **Q1, the models work together:** all 9 families install and run side by side in separate venvs (1–43 s each from a warm cache; 2.7–8.8 GB per venv with CUDA torch). Fixes needed along the way:
   - every venv needs `setuptools<81`, because Perth and Lightning import `pkg_resources`;
   - benchmark files must not shadow library names;
   - Ollama's installer needs `zstd`.
2. **`cfg_weight=0` makes cloned English clips 28% longer** than `cfg_weight=0.5` (69.7 s vs 54.3 s for the same 12 sentences). The hypothesis in D-32 holds on this voice. It matters for fitting (SPEC §9): `cfg_weight=0` would push many more segments into rewrites or `atempo`. S2 must weigh accent against length.
3. **The Perth watermark survives:** detected (1.0) on the raw clip, after `atempo=1.2`, after AAC 128k, and after both. SPEC §19.7 is answered for these transforms; mixing is not yet tested.
4. **TranslateGemma 4B matches 12B** on these sentences (chrF 74.7 vs 74.6) at 3× the speed and less than half the memory. opus-mt is close behind (73.3) and much faster.
5. **`keep_alive=0` works:** Ollama's GPU memory went from 3.7 GB / 8.8 GB to 0 after unload (SPEC §19.10).
6. **TIGER-DnR is slow:** 1.2× real time on a T4, about 15× slower than Demucs, despite its tiny parameter count.
7. **Chatterbox Turbo is 2.5× faster** than Multilingual. Its cross-lingual accent from a Turkish reference is unknown (S2).
8. **ASR exposes `avg_logprob`, `no_speech_prob` and `compression_ratio`** (SPEC §19.4, faster-whisper path).
9. **Kaggle secrets are unavailable in CLI-started runs** (`ConnectionError` from the secrets service). Gated models need a run started from the Kaggle editor (**Save & Run All**), which worked in run v5.
10. **The pyannote pipeline returns per-speaker embeddings** (256-d) and exclusive diarization (SPEC §19.3). Per-segment embeddings for the identity second pass (SPEC §3.1) still need the embedding model, which can run in the same venv.
11. **Similar voices can merge:** a pitch-shifted copy of the same synthetic voice was not separated from the original. This is not a fair test of distinct real speakers, but it supports the mandatory cast review (split action, edge case 12).

### Caveats

- **Synthetic audio.** The quality columns say little about real Turkish drama; S2 and S3 answer that.
- **Turkish WER (16–31%) mixes TTS errors with ASR errors.** Chatterbox may skip or misread words, and the reference text has digits ("1990", "3"). A clean ASR measure needs real speech with human transcripts (S3).
- **VAD recall (71%) is a measurement artifact.** The ground truth treats each whole generated clip, including its leading and trailing silence, as speech. The same metric was 95% on tighter espeak clips in run v3.
- **Separation SI-SDR is uninformative.** Dialogue scored 16.5 dB for both separators, the same as the unprocessed mix (16.8 dB); background scored −1 to −2 dB. Sine tones and white noise are not film music. Only the speed numbers are usable.
- **Diarization accuracy is untested.** The two test "speakers" are one synthetic voice and its pitch-shifted copy, so finding one speaker says nothing about real actors. Speed and output format are the usable results. A fair test needs genuinely different voices: S3 (real clip), or an optional extra run with several distinct synthetic voices.
- **One run per stage, one GPU type.** Not the reference Mac (open question Q-23).
- **Chatterbox version.** `chatterbox-tts` 0.1.7 loaded the multilingual model from `ResembleAI/chatterbox`; whether those weights are the V3 release is not confirmed (Q-18 stays open).

## S3 — rough end-to-end dub of three CC-BY Turkish short films (run v3, 2026-10-06)

- **Setup:** Kaggle T4. Clips: ISLIK (7:18, 3 credited actors), Teneke (8:36, 2 main characters + street music), Hediye (8:25, 2 main characters + sound effects). Sources and use limits: `docs/footage.md`.
- **Code:** `scripts/spikes/kaggle_s3/run_s3.py`. Output: `scripts/spikes/kaggle_s3/out/s3/`:
  - `review_<clip>.md`: Turkish, English and fit for each segment;
  - `audio/`: dubbed mixes and stems (git-ignored);
  - `results.json`.
- **Run time:** about 40 min of GPU time for all three films.
- **Not a real dub:** the pipeline was naive on purpose. It had no translation budget, no rewrite rounds, no TTS silence trimming, no cast review and no bank voices, so it shows the raw behaviour that SPEC §3, §8 and §9 are meant to correct.
- **Bug:** the final English re-transcription stage did not run (a stage-name bug in the spike, now fixed).

### Results

| | ISLIK | Teneke | Hediye |
| --- | --- | --- | --- |
| Speech in the film (after segmenting) | 31 s | 31 s | 55 s |
| Diarization speakers (dialogue stem / original) vs real | **7 / 7 vs 3** | **4 / 3 vs 2** | **6 / 5 vs 2** |
| ASR words (dialogue stem / original) | 69 / 62 | 88 / 55 | 146 / 84 |
| Segments; speakers with < 2 s of clean speech (default voice) | 15; 2 of 6 | 33; 1 of 3 | 38; 1 of 6 |
| Reference length per cloned speaker | 3.4–6.2 s | 2.8–4.9 s | 2.2–10.5 s |
| TTS RTF (cfg 0.5) | 1.27 | 1.39 | 1.49 |
| Median TTS length ÷ available slot | 1.17 (cfg 0: **1.64**) | **2.07** | **1.79** |
| Segments needing tempo > 1.10× (SPEC target ≤ 15%) | **64%** (cfg 0: 79%) | **93%** | **89%** |
| Segments truncated | 21% (cfg 0: 43%) | 47% | 43% |
| Voice consistency within a speaker (cosine to own centroid; mean, speakers with ≥ 4 clips) | 0.81–0.84 | 0.68 | 0.73–0.85 |
| Similarity between different speakers' voices | 0.02–0.46 | −0.09–0.19 | −0.03–0.50 |
| Similarity of the English output to the Turkish reference | 0.47–0.69 | 0.41–0.52 | 0.39–0.63 |

**Speed:** Demucs ran at 21× real time and TIGER-DnR at 1.3×. ASR ran at 49–114× real time (Silero gating skips non-speech), diarization at 20–23×, and translation took 6–10 s per film once loaded.

### Findings

1. **Speaker identity is not stable without review.** Diarization found 2–3.5× more speakers than the films have, in both the dialogue stem and the original, and some sentences flip speaker mid-way. Splitting one actor into several labels is the dominant error. The mandatory cast review (SPEC §3.1) is essential. A "set number of speakers" action that reruns diarization with `num_speakers` would fix most of it.
2. **Fitting fails without the spec's timing machinery.** 64–93% of segments needed tempo > 1.10× (target ≤ 15%), and 21–47% were truncated. Causes:
   - segments of one or two words ("Aç", "Bak", "canım");
   - leading and trailing silence in TTS clips (not trimmed);
   - verbose translations;
   - no rewrite rounds.
   The translation budget and rewrite rounds (SPEC §8.14, §9) are required, not optional. TTS silence trimming and merging of very short fragments must be added.
3. **The translation model sometimes explains instead of translating.** On one garbled line, TranslateGemma returned a paragraph of alternatives ("This phrase is difficult to translate directly… It could mean: …"). Validation must reject commentary (multiple lines, bullets, length > ~2× the source) and fall back. Ordinary lines translated well, idioms and profanity included.
4. **The hallucination filters missed a garbled opening.** Hediye's first 20 s (probably a background announcer or music) was transcribed as nonsense with good confidence, and 0 segments were flagged. Per-segment checks (audio-event tagging, word probability, language ID) are needed on top of Whisper's scores.
5. **Voices stay distinct and fairly consistent once cloned.** Within a speaker, voices score 0.68–0.93; between speakers, mostly < 0.35. But the 10th-percentile score within a speaker is 0.57–0.69, so some segments drift; the drift gate (SPEC §3.2.7) is justified. Two speakers who both fell back to the single default voice scored 0.86 against each other, i.e. sounded the same, which confirms the need for **distinct** bank voices per actor (SPEC §3.3).
6. **The Turkish reference is a poor yardstick for the English output** (cosine 0.39–0.69). This confirms D-08: gate drift against the TTS centroid, not the reference.
7. **`cfg_weight=0` vs 0.5 (ISLIK):** cfg 0 scored slightly higher against the reference (+0.04 to +0.11 for 3 of 4 speakers) and on consistency (+0.02), but produced 9% more audio and twice as many truncations. Listening must decide whether the accent gain is worth it.
8. **References are short in short films:** 2–6 s for most speakers, against the 10–15 s target (SPEC §3.2.2). Features will have more speech per actor, and merging over-split speakers adds more.
9. **ASR on the dialogue stem finds 11–75% more words** than on the original, but whether those words are real or hallucinated needs a human check of `review_*.md`. `ASR_INPUT` is still open (SPEC §19.13).
10. **Chatterbox warnings:** 17 forced stops for token repetition and 5 failed generations, mostly on very short texts. More evidence that tiny segments should be merged before TTS.

### Caveats

- Short films with little dialogue (31–55 s per film), so speaker statistics rest on few segments.
- No ground-truth transcript or speaker labels. Speaker counts are compared with the film credits, which may omit minor voices.
- Naive pipeline: these numbers are the baseline the spec's mechanisms must improve. They are not the expected final quality.

## S3b — S3 with the spec's mechanisms (run v2, 2026-10-06)

- **Code:** `scripts/spikes/kaggle_s3b/run_s3b.py`. Output: `scripts/spikes/kaggle_s3b/out/s3b/` (`summary.md`, `review_<clip>.md`, `audio/<clip>_dub.m4a`).
- **Same films and decided models** (D-62, D-63, D-64), plus every mechanism listed in `scripts/spikes/kaggle_s3b/README.md`.
- **Run time:** 2 h 52 min, of which 2 h 32 min was the Qwen3 bug (finding 1). The rest of the pipeline took about 20 min for all three films.

| | ISLIK | Teneke | Hediye |
| --- | --- | --- | --- |
| Speakers: auto → fixed count | 7 → 3 | 4 → 2 | 5 → 2 |
| Segments; under 1 s; median length | 9; 0; 2.1 s | 26; 11; 1.2 s | 29; 2; 1.9 s |
| Lines needing tempo > 1.10×, S3 → S3b | 64% → **67%** | 93% → **54%** | 89% → **50%** |
| Lines truncated, S3 → S3b | 21% → 22% | 47% → **17%** | 43% → **19%** |
| Lines overflowing into following silence | 33% | 29% | 15% |
| Voice chars/s from audition (per speaker) | 14.3, 15.3 | 18.0, 9.4 | 17.5, 19.4 |
| Voice consistency within a speaker (mean; p10) | 0.78–0.82; 0.69–0.80 | 0.70–0.74; 0.65–0.71 | 0.71–0.78; 0.65–0.72 |
| Similarity between speakers' voices | 0.34 | 0.13 | 0.22 |
| English re-transcription of the dub | **detected Turkish** (p 0.62) | English 0.91, WER 27% | English 0.84, WER 13% |
| Diarized speech vs speech inside dubbed segments | 49.8 s vs 30.0 s | 84.0 s vs 34.2 s | 85.4 s vs 58.0 s |

### Findings

1. **Qwen3 failed completely, through a bug in the spike.** Every reply was a long reasoning trace (~15,000 characters, ~1.5 min per call), so all 61 translations were rejected as multi-line and all 32 rewrites failed. The `think: false` switch did not take effect; the `qwen3:4b` tag probably points at a thinking-only release. As a result the **rewrite rounds were never actually tested**, and that model step cost 2.5 h of GPU. Fix: use an explicit non-thinking instruct tag and strip everything up to `</think>`; also cap `num_predict`.
2. **The mechanisms that did work halved the timing misses** on Teneke and Hediye (93% → 54%, 89% → 50%) and cut truncation by more than half. Contributing changes:
   - the fixed speaker count;
   - flip smoothing;
   - fragment merging;
   - TTS silence trimming (0.1 s per line);
   - TranslateGemma's budget (57% of lines within budget, 4.6 characters over on average, no commentary).
   ISLIK did not improve (9 lines only). This is still far from the ≤ 15% target. The missing pieces are working rewrite rounds and better budget compliance.
3. **A fixed speaker count fixes over-splitting** (7 → 3, 4 → 2, 5 → 2), and voices stay distinct (between-speaker 0.13–0.34) and consistent (within-speaker 0.70–0.82; at most one line per speaker below 0.6). This supports cast review with a "number of speakers" action.
4. **New risk: untranscribed Turkish leaks into the dub.** Diarization hears much more speech than ends up in dubbed segments (for example ISLIK 49.8 s vs 30.0 s). SPEC §10.2's non-verbal lay-back puts everything outside dubbed spans back at −6 dB, including Turkish speech that ASR missed. On ISLIK, Whisper then identified the whole dub as Turkish. Required changes:
   - lay back only non-speech (VAD- and tagger-aware);
   - add a **speech coverage** metric (dubbed ÷ detected speech) with `needs_review`;
   - add a second ASR pass on detected speech that no segment covers.
5. **ASR is not stable on hard audio:** ISLIK gave 44 words this run vs 69 in S3, with the same model and input. faster-whisper's temperature fallback samples randomly. Make decoding deterministic (temperature 0 only, or a seeded fallback) and rely on the coverage pass.
6. **No singing in these films** (maximum AST singing probability 0.03–0.09 on the dialogue stems), so Q-24 is still untested on real singing.
7. **Voice speaking rates differ by 2×** (9.4–19.4 chars/s). Budgets must be per voice, as SPEC §8.14 says; one global rate would be wrong.

## S3c — S3b with its failures fixed (run v2, 2026-10-06)

- **Code:** `scripts/spikes/kaggle_s3c/run_s3c.py`. Output: `scripts/spikes/kaggle_s3c/out/s3c/`.
- **Run time:** 33 min including installs; about 25 min of processing for 22 min of film audio.
- **Fixes:**
  - Qwen3-4B-Instruct-2507 (no thinking mode);
  - speech-aware lay-back with a coverage metric;
  - deterministic ASR plus a second pass on missed speech.

| | ISLIK | Teneke | Hediye |
| --- | --- | --- | --- |
| Lines needing tempo > 1.10×, S3 → S3b → S3c | 64% → 67% → **42%** | 93% → 54% → **54%** | 89% → 50% → **39%** |
| Truncated, S3 → S3b → S3c | 21% → 22% → **5%** | 47% → 17% → **21%** | 43% → 19% → **14%** |
| Of which overflow into silence (no speed-up beyond 1.25×) | 37% | 17% | 22% |
| Median TTS length ÷ slot | 1.00 | 1.15 | 0.92 |
| Segments; under 1 s | 19; 2 | 25; 9 | 40; 7 |
| Speech coverage (dubbed + kept + non-verbal ÷ VAD speech) | 77% | 86% | 79% |
| Untranscribed speech muted | 8.8 s | 3.7 s | 11.4 s |
| English re-transcription of the dub (language; WER) | **en**; 12% | **en**; 43% | **en**; 21% |
| ASR second pass: missed VAD regions → words added | 5 → 13 | 1 → 2 | 9 → 14 |
| Rewrite rounds 1 / 2: rewritten of those over 1.10× | 6/11, 0/8 | 6/14, 0/13 | 12/21, 3/14 |
| Voice consistency within main speakers (mean; lines < 0.6) | 0.72–0.74; 0 | 0.67–0.69; 5 | 0.66–0.74; 5 |

### Findings

1. **The spec's mechanisms stack.** From the naive S3 to S3c:
   - lines needing > 1.10× fell from 64–93% to 39–54%;
   - truncation fell from 21–47% to 5–21%;
   - the median line now fits its slot;
   - every dub is recognized as English.
   The target of ≤ 15% (SPEC §2) is **not reached** on these clips.
2. **What's left is mostly very short lines in rapid exchanges.** "bak." gave 4.5× its slot, "Oğlum" 1.6×, "Darbuka." 2.5×: English TTS needs ~0.6–1 s, and these sources give 0.3–0.5 s with no silence to overflow into. Teneke has 9 of 25 segments under 1 s. Needs a short-utterance policy (an owner decision):
   - a higher tempo cap for clips under 1 s;
   - pre-roll into preceding silence;
   - or keeping the original for one-word interjections.
   Feature films with longer speeches may behave better; unmeasured.
3. **Qwen3-4B-Instruct: fast and budget-compliant, but weaker on meaning.**
   - **Speed and compliance:** 0.67 s per call, 78% of lines within budget (TranslateGemma: 57% in S3b), no commentary.
   - **Meaning errors on idioms and slang**, for example "Adam mı yiyorsun sen?" → "Are you eating a man?" (TranslateGemma in S3: "Are you out of your mind?"), "Aç mısın oğlum?" → "Open up, buddy?".
   - **Turkish left in output:** "Aç siktir lan." returned unchanged; one rewrite gave "Son, buraya yaklaş.".
   This favours the spec's split: TranslateGemma translates, an instruct model only shortens. Validation must also reject output that equals the source or contains Turkish-only letters (ç ğ ı ö ş ü).
4. **TranslateGemma was not fairly tested in S3c** (spike bug). The latency guard averaged in a ~90 s model reload on its first call and dropped it after 4 lines. The guard must exclude the first call after a load.
5. **Whisper's classic Turkish phantom lines appeared:** "İzlediğiniz için teşekkür ederim" and "Altyazı M.K.", most likely from the second pass, which runs without VAD gating. This validates SPEC §8.5's blacklist file, which S3c did not implement. The second pass needs the same filters plus the blacklist.
6. **Speech-aware lay-back stopped the Turkish leak** (all dubs detected as English). Coverage is 77–86%. Whether the muted 3.7–11.4 s is missed dialogue or vocal noise needs listening.
7. **Rewrite round 2 adds little** (0–3 lines): once a line is near its budget, the 4B model cannot shorten it further without losing meaning. A larger rewrite model, or the short-utterance policy, is the next lever, not more rounds.
8. **Voices are distinct and fairly consistent.** Between speakers 0.07–0.41. Within a speaker, up to 4–5 of 14–22 lines fall below 0.6 cosine, so the drift gate (SPEC §3.2.7) would regenerate about 10–25% of a main actor's lines. That cost belongs in the speed estimate.

## S3d — translation split and short-line rule (run v2, 2026-10-07)

- **Code:** `scripts/spikes/kaggle_s3d/run_s3d.py`. Output: `scripts/spikes/kaggle_s3d/out/s3d/`. `review_<clip>.md` shows TranslateGemma and Qwen3 side by side.
- **Run time:** 34 min.
- **Changes from S3c:**
  - TranslateGemma translates; Qwen3-4B-Instruct only shortens (and is the fallback);
  - validation rejects untranslated and half-Turkish output;
  - phantom-line blacklist;
  - D-65 short-line rule.

| | ISLIK | Teneke | Hediye |
| --- | --- | --- | --- |
| Lines needing tempo > 1.10×, S3 → S3b → S3c → S3d | 64 → 67 → 42 → **38%** | 93 → 54 → 54 → **32%** | 89 → 50 → 39 → **45%** |
| Truncated, S3 → S3b → S3c → S3d | 21 → 22 → 5 → **19%** | 47 → 17 → 21 → **9%** | 43 → 19 → 14 → **28%** |
| Short lines (< 1 s): count; pre-roll used; tempo > 1.25 | 1; 1; 1 | 5; 2; 2 | 4; 2; 1 |
| English re-transcription (language; WER) | en; **7%** | en; 43% | en; **16%** |
| Speech coverage; untranscribed muted | 67%; 12.5 s | 83%; 4.6 s | 80%; 11.0 s |
| ASR segments dropped: blacklist; strict pass 2 | 1; 1 | 0; 0 | 0; 5 |

**Translators on the same 68 lines:**

| | Within budget | Mean chars over budget | Generation time per line | Rejected |
| --- | --- | --- | --- | --- |
| TranslateGemma 4B | 52% | 5.3 | 0.81 s | 1 commentary |
| Qwen3-4B-Instruct | 66% | 1.7 | 0.47 s | 1 commentary |

### Findings

1. **TranslateGemma is clearly the better translator; Qwen3 is the better shortener.** Side by side on idioms and slang:

   | Turkish | TranslateGemma | Qwen3 |
   | --- | --- | --- |
   | "Adam mı yiyorsun sen?" | "Are you serious?" | "Are you eating a man?" |
   | "Aç mısın oğlum?" | "Hungry, son?" | "Ach, son?" |
   | "Bak" | "Look." | "Bak" (untranslated) |

   This confirms the spec's split: TranslateGemma translates, an instruct model rewrites. Qwen3's rewrites save time but can turn telegraphic ("History vis. below", "Yes, different game."). A larger rewrite model is the obvious next lever.
2. **The split costs timing on two films.** TranslateGemma's longer lines raised truncation on ISLIK (5 → 19%) and Hediye (14 → 28%), even though rewrite round 1 now shortens 64–82% of the over-long lines. Teneke improved (truncation 21 → 9%, over 1.10× 54 → 32%), helped by the short-line rule and better translations.
3. **The short-line rule works where it applies.** 10 short lines; pre-roll used on 5, tempo above 1.25 on 4. The worst S3c case, "bak." (4.5× its slot), now overflows briefly into silence instead of being truncated.
4. **Intelligibility of the final dub improved** (WER 7% ISLIK, 16% Hediye; 43% Teneke, which has rapid slang exchanges). All dubs are detected as English with p 0.80–0.97.
5. **The blacklist and strict second pass removed phantom lines** (7 ASR segments dropped), at a cost in coverage on ISLIK (77 → 67%). Hediye's opening announcer lines (garbled ASR) still get dubbed and truncated, inflating its numbers. Cast review's "ignore" action is the remedy.
6. **The target (SPEC §2: ≤ 15% of lines over 1.10×) is still not met** on these short films (32–45%; truncation 9–28%). The per-line greedy fitting of SPEC §9 has reached its limits on rapid exchanges. Remaining levers:
   - a **timeline solver** that may delay the next line by a fraction of a second when it has slack ("ripple"), instead of truncating the current one;
   - a larger rewrite model;
   - reconsidering whether SC2–SC4 thresholds suit drama dialogue (owner decision after golden clips, Phase 11).
7. **The blacklist cannot match a capital "İ" (spike bug, found afterwards).** Python's `"İ".lower()` returns `"i̇"` (two code points), so "İzlediğiniz için teşekkür ederim" never matches "izlediğiniz için teşekkür". The phantom line did not appear in S3d only because the stricter pass-2 scores removed it. The real implementation must casefold Turkish first (`İ→i`, `I→ı`).

### Still to do

- **Listen** to `scripts/spikes/kaggle_s3/out/s3/audio/`:
  - `*_cfg05_separated` vs `*_ducked`;
  - `QJH3CCrjda4_cfg05_*` vs `QJH3CCrjda4_cfg00_*` (accent);
  - `QJH3CCrjda4_demucs_dialogue` vs `QJH3CCrjda4_tiger_dialogue` (separation).
- **S3b:** rerun with silence trimming, fragment merging, budgeted translation with validation, rewrite rounds and a fixed speaker count, to measure how far the spec's mechanisms close the gap.
- **S2 (voice cloning)** and **S3 (real clip)**: need consented Turkish voices and rights-cleared footage.
- **Listen** to `out/s1/audio_samples/`: `en_clone_cfg00` vs `en_clone_cfg05` (accent and pacing), and `tiger_dialogue_60s`.

## D-96/D-97 — Chatterbox Multilingual V3 offline on Kaggle (2026-11-15/16)

One Tesla T4 (15 GiB), Python 3.11.16, Torch 2.6.0 without Triton, Chatterbox
source `5de7a54a`, model `ResembleAI/chatterbox@5bb1f6ee` with
`t3_mtl23ls_v3.safetensors`, tr/en tokenizer overlay, built-in voice, pinned
source defaults (cfg 0.5, exaggeration 0.5, temperature 0.8). Reports:
`docs/audits/2026-11-15-d96-v3-trial.md` and `2026-11-16-d97-v3-trial-rerun.md`.

- **Result:** run 2 passed in 286 s. Six short clips, 16.12 s audio in 16.61 s:
  RTF 1.03 (English 1.09, Turkish 0.99); warmup 17.9 s; model load 13.4 s; peak
  3.14 GiB. Perth detector 1.0 on all six. Nano on the same runtime was RTF 0.34.
- **Surprise 1:** run 1 failed on our own audit comparison, which treated a path
  recorded by several wheels (`nvidia/__init__.py`, twelve NVIDIA wheels) as an
  error. Synthetic test reports had no shared path. Fixed, with a regression test.
- **Surprise 2:** run 1 waited about 102 minutes in Kaggle's queue; run 2 started
  within seconds. Queue time counts toward Q-19 and is not predictable.
- **Limits:** six sentences, built-in voice, nobody has listened yet. Not a
  long-form, cloning or whole-pipeline result.

## D-99 — Qwen environment-only probe on Kaggle (2026-11-27)

One Tesla T4 (two allocated, one visible), Python 3.11.16, the 63-distribution
Qwen candidate (Transformers 4.57.3, Accelerate 1.12.0, huggingface_hub 0.36.0,
Torch 2.6.0 without Triton). Report: `docs/audits/2026-11-27-d99-qwen-environment-run1.md`.

- **Result:** failed after 150 s, before any import. Download of 3.03 GB and
  offline install took 63.7 s; the installed audit (19.0 s, 22,506 RECORD rows)
  passed against the baseline.
- **Surprise:** numpy 1.26.4's wheel ships a `.pyc` in its own RECORD. A new
  "no bytecode in site-packages" rule rejected it. Synthetic test sites did not
  contain one. Second runner-only failure in a new trial (after D-96), both from
  checks stricter than the real environment; fixtures should come from a real
  installed audit where one exists.
- **Queue:** none observed; the run started within seconds.
- **Run 2 (D-100):** every environment check passed on the real T4 host
  (install 62.1 s, audit 18.8 s, 22,534-file tree scan, dependencies 1.2 s). The
  import probe then failed after 13.2 s: our guard raised a non-`ImportError` on
  Transformers' optional `kernels` import, breaking its `except ImportError`
  fallback. Guards must make excluded packages *absent*, not raise custom errors.
  The probe's own result was deleted with its directory; failed probes now return it.
- **Run 3 (D-101):** environment passed again; the returned probe report read
  `compiler_execution_attempt` with one denied guarded call during imports, after
  Transformers' optional `kernels` check. Lesson: a guard should name what it
  blocked from the first run; counting alone cost a run. Now fixed.
- **Run 4 (D-102, diagnostic):** the blocked call is NumPy 1.26.4's import-time
  `subprocess.run('lscpu')` SVE check in `numpy.testing`. Harmless, and it ran
  unguarded in every earlier environment. Queue this time: about 16.5 minutes.
- **Run 5 (D-103): passed.** Install 66.3 s, audit 18.4 s, dependencies 0.8 s,
  import and CUDA probe 22.2 s (imports about 20 s); 150 s runner, about 18 min
  queued. Zero denied calls; 5 excluded-package and 4 Triton absence checks, 1
  NumPy `lscpu` absence. FP16 math SDPA on T4 finite. Five runs and 0.21 GPU-h to
  get here, every failure in our own runner/probe code.

## Phase 1 pass-through acceptance (D-104) (2026-11-30)

Apple M1 Pro Mac. API and worker run headless on 127.0.0.1, default `data/`, no ML,
nothing uploaded anywhere. Input: a 60-minute H.264 1080p chunk of the owner's sample
episode (3600.04 s, 771 MB; no title). Job `a28aecdef82a41ffabc016e296f7733e`.

- **Upload (curl, streaming multipart, loopback):** 1 s.
- **Stages:** INGESTING 0.55 s (link, no copy), EXTRACTING_AUDIO 9.4 s, RENDERING_VIDEO
  48.4 s (stream copy plus 192 kb/s AAC mix). Total job wall time 58.4 s (queued to
  COMPLETED); with upload about one minute.
- **Output:** `output/dubbed.1706f9235860.mp4`, 859,224,998 bytes (819 MiB), h264,
  3600.04 s; audio track 0 AAC stereo `eng` (default), track 1 AAC stereo `tur`.
  `Range: bytes=0-99` on `/download` returned 206.
- **Disk under `data/jobs/<id>`:** 2.9 GB (audio 1.4 GB, output 832 MB, source 745 MB).
  The audio intermediates (48 kHz stereo plus 16 kHz WAVs) are the biggest cost.
- **Cancel/retry:** a 5-minute job cancelled while queued (CANCELLED), retried (QUEUED),
  completed in about 5 s.
- **5-minute long test** (`tests/integration/test_long_passthrough.py`, real CLI path,
  tmp data dir): passed in 5.3 s wall. Codec, duration (0.1 s), tracks, languages and
  per-track durations (0.5 s) all checked.
- **Gates:** 233 unit/integration passed, ruff and mypy clean, 484 spike tests OK,
  16 frontend tests passed, frontend build OK.
- **Surprises:** none in the pipeline. `dubber doctor` warns yt-dlp is not installed
  (optional). The owner's browser click-through and player track-switching were not done
  here (R33); the UI was only checked to serve `index.html` at `/`.

## Kaggle CLI capability probe (2026-12-07)

`uvx --python 3.12 --from kaggle==2.2.5 kaggle <group> --help` only; no command that talks to
Kaggle was run, and no `~/.kaggle` file was read.

- **Surprise: the pinned CLI does not start as published.** Plain
  `uvx --from kaggle==2.2.5 kaggle ...` fails with `ModuleNotFoundError: No module named 'six'`
  (`kaggle/models/upload_file.py` imports it; it is not a declared dependency). Adding
  `--with six` made every `--help` below work. `Settings.kaggle_cli` is unchanged; the owner or
  controller must decide how to supply it before Task 11 (the wrapper's `check()` reports
  `cli_ok=False` while it is broken).
- **Exist (flags):**
  - `datasets create [-p FOLDER] [-u/--public] [-q] [-t] [-r skip|zip|tar] [--ignore-patterns]`
    (private by default; metadata file is `dataset-metadata.json`).
  - `datasets version -m MSG [-p FOLDER] [-q] [-t] [-r] [-d] [--ignore-patterns]`.
  - `datasets delete [-y] <owner>/<slug>`.
  - `datasets status [--format FORMAT] [dataset]` (plain text status, or json).
  - `kernels push [-p FOLDER] [-t TIMEOUT] [--accelerator ACC] [--no-run]` (alias `update`).
  - `kernels status <owner>/<slug>[/<version>]`.
  - `kernels output <kernel> [-p PATH] [-w] [-o/--force] [-q] [--file-pattern] [--page-size] [--page-token]`:
    downloads the kernel's output files into the directory PATH and also writes `<slug>.log`
    there. It does not produce a zip itself.
  - `kernels delete [-y] <kernel>` (whole kernel only; versions are refused).
  - `config view` (also `set`, `unset`): prints `Configuration values from <dir>` then
    `- username: <name or None>` and other keys.
- **`kernels status` output (from source):** `<ref> has status "<enum>"`, where the enum prints as
  `KernelWorkerStatus.<NAME>`; names are QUEUED, RUNNING, COMPLETE, ERROR, CANCEL_REQUESTED,
  CANCEL_ACKNOWLEDGED, NEW_SCRIPT. Errors add `Failure message: "..."`. The wrapper takes the text
  after the last `.`, maps cancel-* to CANCELLED and NEW_SCRIPT to QUEUED, and anything else to UNKNOWN.
- **Session duration:** no command reports it; `session_seconds()` returns None.
- **Stdout errors:** `push` and `create` print `Kernel push error: ...` / `Dataset creation error: ...`
  on stdout; the wrapper treats those as failures even at exit 0.
- **Dataset creation is asynchronous** on Kaggle; `datasets status` exists for polling readiness
  (wrapper: `dataset_status`).

## Demo slice: first real Kaggle dubs (D-105–D-108) (2026-12-22)

The slice pipeline (INGESTING, EXTRACTING_AUDIO, GENERATING_TTS on one private Kaggle T4 run,
FIT_AND_PLACE, MIXING_AUDIO, RENDERING_VIDEO) on the owner's episode cuts, through
`uv run dubber run --input ... --confirm-consent` on the default `data/`. Only the 16 kHz mono
audio was uploaded, as a private dataset (D-106). Remote pins as in `providers/kaggle_slice/pins.json`
(exclude-newer 2026-11-23): faster-whisper large-v3, opus-mt-tr-en and Chatterbox Multilingual 0.1.7
with its built-in voice. All numbers below come from timestamps, counts, the runner's text-free
report and its kernel log; no transcript or translation text was read.

### Runs and GPU budget (D-107: 10 h)

| Run | Input | Outcome | GPU time charged |
|---|---|---|---|
| 1 | 5 min | Kernel failed 3 s after start: input verification (see fix 1) | 0.75 h (FAILED: submit to noticed finish, capped by the 45 min timeout) |
| 2 | 5 min | COMPLETED (job retried) | 0.168 h (`runner_elapsed_s` 606.1) |
| 3 | 60 min | Failed before any push: `datasets status` answered 403 (see fix 2) | 0 |
| 4 | 60 min | Kernel failed 30.7 min into its session: the TTS environment install hit the 1800 s per-command limit (see below) | 1.15 h (FAILED: submit to error, including 37.9 min of queue) |

**Total: 2.07 of 10 GPU-hours used**; 0.17 h of it produced the one dub. Every run's Kaggle dataset
and kernel were deleted (all RemoteCopy rows DELETED). Run 3 left its dataset in place (a set-up
failure keeps the batch open), and run 4 adopted and reused it, with no second upload, then
deleted it. Run 4 was the third failed real run, so the 60-minute chunk was not tried again (stop
rule for this task).

### Fixes found by the real runs

1. **Kaggle unpacks an uploaded `input.zip` into `input/`.** It keeps no zip, so the audio was at
   `input/inputs/source_16k_mono`, where the runner did not look. kaggle 2.2.5 round-trips folders
   the same way (`make_archive` of the folder's contents). The runner now also looks one folder
   down, still checking bytes and sha256. A failed verification now logs the dataset layout
   (file names and sizes only).
2. **A new private dataset answers 403 for a while.** Right after `datasets create` of the
   60-minute audio (about 115 MB), `datasets status` answered "403 Forbidden ... You don't have
   access to this resource". It was "ready" minutes later. The readiness wait now polls through a
   bare 403 as it did a 404; elsewhere a 403 is still a set-up failure.
3. **The pinned CLI prints an upgrade warning on stdout.** Once kaggle 2.2.6 was out, 2.2.5 printed
   "Warning: Looks like you're using an outdated `kaggle` version ..." before every answer, so the
   dataset status was never read as "ready". It is now read from the last non-warning line. The
   pin stays (D-108).

### 5-minute clip (300.08 s; job `135b3659148647319804b9dcddcb3b3e`, batch `70558f6f…`)

- **Queue wait (submit to first RUNNING):** 35 min 17 s.
- **Remote (one T4 session, report.json):** install 376.3 s (uv 2.9 s; ASR venv, 27 packages,
  262.1 s including the Python 3.11 download; TTS venv, 127 packages, 111.3 s); ASR 35.5 s
  (including the model download and load); MT 26.5 s; TTS 165.8 s; `runner_elapsed_s` 606.1.
  Install is 62% of the session.
- **Mac:** export and upload 22.3 s; download and import 6.3 s (download 6.2 s, result.zip 4.1 MB);
  Kaggle cleanup 5.4 s; FIT_AND_PLACE 1.2 s; MIXING_AUDIO 0.8 s; RENDERING_VIDEO 13.1 s.
- **Total wall time** (retry start to COMPLETED): 46 min 39 s, of which 35 min was queue.
- **Segments:** 23 raw ASR segments, 19 after filter and merge; 19 dubbed, 0 kept original
  (no `skip_reason`).
- **Fit:** 19 placed, 8 sped up by more than 1.10×, 7 truncated. **Mix:** `dub_gain_db` 3.89
  (source −19.6 LUFS).
- **Output:** `dubbed.7a898d08f9c5.mp4`, 300.100 s (source 300.080 s); audio track 0
  "English (rough dub)", default, AAC 48 kHz, `eng`; track 1 "Original", `tur`.
- **Text-leak check:** none of the 38 segment texts (8+ characters) appears in any log (kernel log,
  `stderr.log`, `kaggle.log`, the `dubber run` output): 0 matches.
- **Quality, from numbers only:**
  - ASR coverage is thin: 644 source characters over 264 s of segment spans. Two segments span
    101.7 s and 70.0 s with 40 and 12 characters.
  - One 4-word line got a 94-word translation (469 characters, an opus-mt repetition loop) and a
    35 s TTS clip, which fit then cut to its slot. `valid_translation` has no length-ratio check.
  - Two 2–3-word lines gave about 5 s of speech each (Chatterbox runs on after short texts, as in S3).

### 60-minute chunk (3600.04 s; job `07e040637ced49bb9ca436bf7363d511`, batch `c219796d…`)

- **Mac:** INGESTING 0.5 s, EXTRACTING_AUDIO 9.2 s; input.zip 115.2 MB (16 kHz mono); job folder
  3.6 GB.
- **Queue wait (run 4):** 37 min 52 s.
- **Remote:** inputs verified at 3.8 s (fix 1 works on the real mount); uv 2.6 s; ASR venv 33.4 s.
  The TTS venv's `uv pip install` (chatterbox-tts and torch 2.6.0 with its CUDA wheels, 127
  packages) then ran for the full 1800 s `INSTALL_TIMEOUT_S` and was killed. The runner stopped at
  1840 s with "An install command timed out" and wrote nothing to `/kaggle/working`. The same pins
  installed in 111 s in run 2, so this looks like a download stall on that machine. The runner
  prints the install log's tail only when a command exits non-zero, not when it times out, so the
  stalled package is not known.
- **No ASR, MT or TTS ran**, so there are no 60-minute speed numbers and no transcript existed. The
  kernel log holds only `[vs]` lines plus the generic traceback and nbconvert lines (identical to
  run 1's except nbconvert's byte count).
- **Projection kept for the next try:** 12 × the 5-minute session (606 s) is 2.0 h. Install is
  fixed (about 6 min), so steps-only scaling gives about 52 min.

### Next steps (not done here)

- Print the install log tail on an install timeout too (package names and versions only; installs
  run before any transcript exists). Bound stalls with a shorter per-command limit and one retry of
  the install, so a stalled download costs minutes, not 30.
- A failed run is charged its queue time, and here also the time the Mac slept (run 1: 0.75 h for
  a 3 s kernel). Keep the Mac awake during runs (`caffeinate -i`); the lid still sleeps it.
- Quality: a length-ratio check in `valid_translation` against opus-mt repetition loops; a review
  of ASR coverage (long, nearly empty segments) and of the short-line TTS overrun.
