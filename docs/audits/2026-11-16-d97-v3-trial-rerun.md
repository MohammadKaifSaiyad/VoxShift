# D-97 Chatterbox Multilingual V3 trial rerun: passed

Recorded 2026-11-16. Scope: `docs/proposals/2026-11-15-v3-offline-trial.*`
(D-96, one rerun under D-97). Evidence: `scripts/spikes/kaggle_v3_trial/out/`
(`run2-submission.json`, `run2-runner-snapshot.py`, `run2/`). Run 1's failure is
in [`2026-11-15-d96-v3-trial.md`](2026-11-15-d96-v3-trial.md).

## Result

**Passed.** V3 loaded and generated fully offline for explicit `en` and `tr`
through the tr/en tokenizer overlay, on the audited runtime without Triton,
with the built-in voice. The single rerun D-97 allowed is consumed; no further
run is authorized. This selects no model and clears no production runtime.

| Item | Observation |
| --- | --- |
| Notebook | `mohammadkaifsaiyad/voxshift-v3-trial`, version 2, private, no inputs, machine `NvidiaTeslaT4` |
| Pushed source | SHA256 `92e62392…c06a5ee8`; pulled back and matched |
| Pushed / running / complete | 2026-11-16 05:36:36 / ≤ 05:36:45 / ≤ 05:42:13 UTC (no observable queue; run 1 queued about 102 minutes) |
| Runner elapsed | 286.070 s; GPU quota 29.95 h → 29.87 h |
| Explicit downloads | 6,271,674,636 bytes, equal to the planned figure; cap 8 GiB |
| Peak CUDA memory | 3.14 GiB allocated on a 15 GiB T4 |
| Scratch cleanup | reported complete |

| Stage | Seconds |
| --- | ---: |
| Setup to end of second audit | 165.995 |
| Model-free probe | 20.421 |
| Model fetch (five files, 3.2 GB) | 26.133 |
| Inference stage, of which model load 13.352 | 72.269 |

| Clip | Seed | Audio s | Generation s | RTF | Tokens | Perth raw score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en_line_000.wav` | 1001 | 2.24 | 2.46 | 1.10 | 31 | 1.0 |
| `en_line_001.wav` | 1002 | 2.28 | 2.42 | 1.06 | 29 | 1.0 |
| `en_line_002.wav` | 1003 | 1.88 | 2.13 | 1.13 | 26 | 1.0 |
| `tr_line_000.wav` | 2001 | 3.24 | 3.22 | 0.99 | 55 | 1.0 |
| `tr_line_001.wav` | 2002 | 3.52 | 3.41 | 0.97 | 56 | 1.0 |
| `tr_line_002.wav` | 2003 | 2.96 | 2.98 | 1.01 | 44 | 1.0 |

Totals: 16.12 s audio in 16.61 s, RTF 1.03 (English 1.09, Turkish 0.99). The
excluded warmup took 17.93 s for 2.92 s of audio. For comparison only, the D-95
Nano trial measured RTF 0.34 on the same runtime; V3 is about three times
slower per second of audio on these short clips.

## Checked locally on the returned evidence

- Worker and profile hashes in the results match the submission receipt.
- Exactly the five pinned model files; the four LFS files match their pinned
  SHA256, and the vocabulary matches its size and git blob SHA-1. Its computed
  SHA256, now recorded, is
  `69632f47220a788a52ce2661d096453c5655e9bf25289d89a8d832c46ee07dbf`.
- Overlay: installed tokenizer `e169f02f…` replaced by `e58b7573…`; the second
  install audit differs from the first in exactly one RECORD row (25,554 rows,
  95 distributions compared), confirmed by the returned
  `tokenizer-overlay/audit-difference.json`. The probe found no reference to the
  removed converter or language processors.
- V3 proof: selector `v3`, one safetensors load, `t3_mtl23ls_v3.safetensors`.
- Guards: zero blocked network calls, zero compiler attempts (two benign Triton
  absence checks), zero hub, Cangjie or pkuseg calls, no reference audio.
- Six WAVs: mono 16-bit 24 kHz, frame counts and SHA256 match the results, none
  silent, each labelled "AI-generated TTS test". Seeds and language IDs as
  planned. Real Perth class `perth…PerthImplicitWatermarker`.
- No fixture text appears in any returned JSON or log.
- `pip check` reports only the four known omissions.

Not re-verified line by line here: the 162 returned licence texts and the full
artifact list, which the runner checked against the pinned profile during the
run.

## Limits of this result

- **Watermark:** all six detector scores are 1.0, the same value the Nano clips
  gave. No threshold exists, so acceptance stays open for the owner; survival
  after tempo change, mixing and AAC is untested.
- **Quality:** the owner listened to all six clips on 2026-11-16 and judged them
  good ("looks good to me"). This is an informal judgement of six built-in-voice
  sentences; no formal quality gate, WER or accent measurement was applied.
- **Timing:** six short sentences. RTF near 1.0 says nothing reliable about
  long-form generation, and the whole-pipeline target (Q-19) is unmeasured.
- **Voice:** built-in voice only. Cloning, cross-language voice quality and
  consistency are untested.
- **Scope:** `s3gen_v3.*` is not exercised; Qwen is untouched; production
  dependency provenance and model selection (Q-18) remain open.
