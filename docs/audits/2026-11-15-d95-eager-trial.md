# D-95 eager Nano trial — result verified 2026-11-15

**Passed for the approved short English built-in-voice path.** Nano generated
three clips without Triton, after the fixed environment audit and model-free
CUDA/SDPA probe passed. This completes the single D-95 qualification experiment;
it does not select a production TTS model or expand the exception to other runs.

The private [Kaggle notebook](https://www.kaggle.com/code/mohammadkaifsaiyad/voxshift-eager-trial)
ran as version 1 on **November 11**. Result retrieval and local verification
resumed on **November 15**. That interruption is not measured compute or queue
time. The remote source was pulled again and still matched the approved source
hash; privacy, GPU/TPU flags and empty input lists were reverified. No retry was
submitted.

## Environment and identity

- Source: `resemble-ai/chatterbox@5de7a54aa4e5e2baadb0182dde554908b48b85c2`.
- Model: `ResembleAI/chatterbox-nano@71ccd1d0081b430592cea481f4307e764e07bc64`;
  all nine files matched their full hashes and sizes.
- Python 3.11.16; the pinned official interpreter archive and the earlier-audited
  executable hash both passed before execution. CUDA runtime 12.4; host driver
  580.178.04. No driver changes or local ML/model downloads.
- Kaggle allocated two Tesla T4s, 15,360 MiB each; only GPU 0 was visible to
  the subprocesses, which verified one visible T4. Peak allocated CUDA memory
  during Nano was 1,967,116,288 bytes.
- 93 original runtime artifacts verified; 95 installed distributions including
  pip and Chatterbox. Triton, Gradio, pykakasi and spacy-pkuseg were absent.
- The installed audit verified 25,459 RECORD entries, inventoried 319 native
  files and found no errors or unrecorded native files. All four D-95 native
  identities matched. All 186 delivered notice entries and six supplemental
  source notices matched their returned bytes and hashes locally.
- `pip check` returned 1 for exactly the four approved missing requirements.
  The separate metadata check found no unexpected conflicts or invalid entries.
  The original metadata was retained; this is not a clean `pip check` claim.

## Measurements

| Measure | Result |
| --- | ---: |
| Remote setup/audit/probe/inference/cleanup | 258.537 s |
| Model-free probe subprocess | 23.427 s |
| Nano load | 7.970 s |
| Warmup, excluded from generation RTF | 21.140 s |
| Measured generation | 2.4141 s |
| Measured audio | 7.08 s |
| Generation RTF | 0.34098 |
| Explicit downloaded bytes, including interpreter | 5,006,742,623 (below 6 GiB) |
| Returned files | 179; 12,666,216 bytes |

| Clip | Seed | Audio | Generation | Perth raw result |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1001 | 2.60 s | 0.8667 s | 1.0 |
| 1 | 1002 | 2.44 s | 0.7782 s | 1.0 |
| 2 | 1003 | 2.04 s | 0.7692 s | 1.0 |

Warmup seed was 1000. The original self-authored English fixture hash is
`1a3aa095426500ffd73960b97df5bf286bb7cfe625e9b2ff1c98a22d95196a31`.
Built-in conditioning was used; no reference voice or film was uploaded.
Effective generation defaults were temperature 0.8, top-p 0.95, top-k 1000,
repetition penalty 1.2, min-p 0, normalized loudness enabled, CFG 0 and
exaggeration 0. These are this Nano source's defaults, not a change to the
multilingual production candidate's settings.

The real `PerthImplicitWatermarker` class was verified. All three detector
results matched the earlier rounded baseline; Perth's default rounding means
these are **not confidence scores** or a production threshold calibration.
The saved WAVs passed local SHA256, size, 24 kHz/mono/PCM16, frame-count and
non-silence checks. Their bytes differ from the earlier smoke's WAVs; no
perceptual equivalence or deterministic-audio guarantee is claimed.

## Guards and cleanup

Setup network-attempt count was zero. Both the probe and inference worker
recorded zero hidden network attempts and zero compiler-execution attempts.
Each encountered two benign Triton absence checks. The probe passed before any
model download. Package/model/source archives stayed in scratch; only reports,
notices and the three synthetic WAVs returned. Runtime/model and launcher-source
scratch cleanup were both reported successful. This does not prove immediate
erasure of platform-managed copies.

Python-level guards and fixed artifact hashes cover the exercised paths; they
are not an operating-system network sandbox. Host driver/system libraries and
production compiled-dependency/release coverage remain outside this proof.

## Verification and evidence

- [Submission receipt](../../scripts/spikes/kaggle_eager_trial/out/run1-submission.json)
  and [launcher result](../../scripts/spikes/kaggle_eager_trial/out/run1/voxshift-eager-trial/launcher.json):
  source SHA256 `27e2e639b95cce707ef24cba89e1578b44730f12ba2a0458cfb52a318f518615`.
- [Run report](../../scripts/spikes/kaggle_eager_trial/out/run1/voxshift-eager-trial/run.json),
  [probe](../../scripts/spikes/kaggle_eager_trial/out/run1/voxshift-eager-trial/probe.json),
  [worker](../../scripts/spikes/kaggle_eager_trial/out/run1/voxshift-eager-trial/worker.json)
  and [local verification](../../scripts/spikes/kaggle_eager_trial/out/run1-verification.json)
  retain identities, settings, measurements and all returned-file hashes.
- Run 1 used the reviewed 150-test snapshot. A subsequent local patch added
  resource checks within already-bounded interpreter extraction and one test.
  All **151 local stdlib tests pass**; that additional callback was not executed
  by run 1. The receipt records both hashes, and the
  [exact run-1 runner](../../scripts/spikes/kaggle_eager_trial/out/run1-runner-snapshot.py)
  is retained. No additional remote run was made for that change.
- JSON, notice/artifact/source hashes, relevant Markdown links and
  `git diff --check` passed. No application test suite exists yet.

Queue/launch and result-transfer costs were not fully timed, so the 258.537 s
figure is not an end-to-end wall-clock result. This experiment does not settle
Q-19's 90-minute/270-minute target, Turkish cloning or voice consistency,
perceptual quality, V3's offline tokenizer, Qwen's watermark/dependency issues,
production runtime clearance or the Phase 0 exit. The next TTS work is to
prepare those remaining qualification cases; D-95 is not blanket authorization
for additional model runs.
