# D-103 Qwen environment-only probe, run 5: passed

Recorded 2026-11-27. Scope: `docs/proposals/2026-11-27-qwen-environment-only-trial.*`
(D-99 to D-103). Evidence: `scripts/spikes/kaggle_qwen_probe/out/`
(`env-run5-submission.json`, `env-run5-runner-snapshot.py`, `env-run5/`,
`env-run5-verification.json`). Earlier runs: [1](2026-11-27-d99-qwen-environment-run1.md),
[2](2026-11-27-d100-qwen-environment-run2.md), [3](2026-11-27-d101-qwen-environment-run3.md),
[4](2026-11-27-d102-qwen-environment-run4.md).

## Result

**Passed.** The pinned 63-distribution Qwen candidate installs offline on one
Tesla T4 without Triton, matches its bound baseline, and imports the Qwen 12Hz
APIs and the real Perth class under the network, compiler, hub and model-load
guards; the fixed FP16 CUDA checks pass. No model was downloaded, no Qwen or
Perth model was constructed, and nothing was synthesized. D-103's run is
consumed; no further run is authorized.

| Item | Observation |
| --- | --- |
| Notebook | `mohammadkaifsaiyad/voxshift-qwen-environment`, version 5, private, no inputs, `NvidiaTeslaT4` |
| Pushed source | SHA256 `ccc8a8f0…1b4af89`; pulled back and matched; returned launcher and module hashes match the snapshot |
| Pushed / complete | 2026-11-27 11:32:54 / ≤ 11:53:14 UTC; about 18 minutes queued |
| Runner elapsed | 150.29 s (launcher 151.71 s); GPU quota 29.83 h → 29.79 h |
| Downloads | 3,031,977,435 bytes, as planned; interpreter and 63 wheels full-hash verified |
| Returned | 149 JSON/text files, 10,616,190 bytes; no binaries |
| Scratch cleanup | source, runtime scratch and probe directory removed |

| Stage | Seconds |
| --- | ---: |
| Offline install | 66.27 |
| Installed audit (63 distributions, 22,534 site files, 0 unrecorded) | 18.42 |
| Dependency check (only `torch → triton` missing) | 0.80 |
| Import and CUDA probe | 22.23 (probe's own 20.66) |

Probe counters: compiler, hub and model-load attempts 0; network blocked calls
0; `denied_calls` empty. Allowed absence checks: Triton 4, excluded optional
packages 5 (for example Transformers' `kernels` probe), NumPy's `lscpu` SVE
check 1, answered as absent and never executed. Imported: Torch, torchaudio,
Transformers, Accelerate, NumPy, librosa, soundfile, einops, SciPy, PyYAML,
pkg_resources, safetensors, `qwen_tts` (overlay, three packages plus the
watermark helper) and Perth's implicit watermarker module. CUDA: T4, compute
capability 7.5, CUDA 12.4, FP16 tensor and math-backend SDPA finite, 8.5 MB peak
allocation.

## Local verification

The submitted contract and runner validators, taken from the run snapshot, were
re-run on the returned files: the installed audit re-validates against the bound
baseline, the dependency report and probe report pass, the 21 supplementary
notices and the four GCC component hashes match the profile, and the launcher
and module hashes match the pushed source. See `env-run5-verification.json`.

## What it took

Five runs on one day, each failing one step later and each on our own code, not
the environment: an over-strict bytecode rule (run 1), a guard raising a
non-`ImportError` for Transformers' optional `kernels` import (run 2), an
unnamed denied call (run 3), its identification as NumPy's import-time `lscpu`
check (run 4), then a pass. Total GPU use 0.21 h. The probe now names every
denied call and returns its own report on failure.

## What this does not show

It does not load Qwen weights, the tokenizer assets or the processor, does not
verify Perth on Qwen's output or sample rate, and says nothing about voice
quality or speed. The Qwen Base models only clone, so any synthesis run needs an
eligible consented reference recording and its own scope. The two provenance
questions recorded under D-99 remain open for production review. No model is
selected and Phase 0 is not complete.
