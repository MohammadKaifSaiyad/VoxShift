# S4b — offline Turbo/Nano timing on the Mac

**Current status (D-90, 2026-10-31):** prepared but not run. The owner chose to
skip local model execution and assess Kaggle instead. The proposed local Nano
download/storage exception was not approved; the commands below are retained
for reference. See `docs/KAGGLE_WORKFLOW.md` for the current proposal.

Throwaway Phase 0 experiment for Q-43. This measures English generation with the
model's **built-in voice only**, using twelve fixed, self-authored neutral
sentences. It takes no reference audio and performs no voice cloning. It does
not decide the production TTS model or close the Phase 0 speed question.

No model, package, or tokenizer downloader is included. Prepare a reviewed
environment and a complete, pinned local Hugging Face snapshot separately,
following the owner's install/download approval and license requirements.

## Prerequisites and model identity

- The existing `scripts/spikes/mac_s4/.venv/bin/python` is Python 3.11 with
  `chatterbox-tts` 0.1.7. Its `ChatterboxTurboTTS.from_local(ckpt_dir, device)` can
  load Turbo. It **cannot load Nano**.
- Nano requires a reviewed environment whose actual loader source supports
  `from_local(ckpt_dir, device, nano=True)` and `t3_nano_v1.safetensors`.
  Preflight checks this without importing Chatterbox. Nano is never silently
  passed to the old Turbo loader.
- Both variants require their local voice encoder, MeanFlow decoder, tokenizer
  configuration, and `conds.pt` built-in conditioning. Optional dependencies
  `pykakasi`, `gradio`, and `spacy_pkuseg` are blocked before imports.
- Existing runtime dependencies must include torch, torchaudio, transformers,
  huggingface-hub, resemble-perth, soundfile, psutil, numpy, and s3tokenizer.
  `preflight` reports missing distribution metadata; it does not install anything.

Use a caller-reviewed JSON manifest with the following shape. **Replace every
placeholder with independently verified upstream values**. Computing hashes of
unknown local files alone does not establish their provenance or licensing.
The Nano example below uses the snapshot's slow-tokenizer files, not a fabricated
`tokenizer.json`. For Turbo, change the variant, repository, and T3 filename
together and use its actual tokenizer files.

```json
{
  "schema_version": 1,
  "variant": "nano",
  "model_id": "ResembleAI/chatterbox-nano",
  "revision": "<40 lowercase hex characters from the model repository>",
  "files": [
    {"path": "ve.safetensors", "sha256": "<64 lowercase hex characters>"},
    {"path": "t3_nano_v1.safetensors", "sha256": "<64 lowercase hex characters>"},
    {"path": "s3gen_meanflow.safetensors", "sha256": "<64 lowercase hex characters>"},
    {"path": "conds.pt", "sha256": "<64 lowercase hex characters>"},
    {"path": "vocab.json", "sha256": "<64 lowercase hex characters>"},
    {"path": "merges.txt", "sha256": "<64 lowercase hex characters>"},
    {"path": "tokenizer_config.json", "sha256": "<64 lowercase hex characters>"},
    {"path": "added_tokens.json", "sha256": "<64 lowercase hex characters>"},
    {"path": "special_tokens_map.json", "sha256": "<64 lowercase hex characters>"}
  ]
}
```

List every loadable file present, including all tokenizer JSON/TXT files. The
validator accepts `tokenizer.json` **or** a complete `vocab.json` + `merges.txt`
pair; `tokenizer_config.json` is always required. Paths must be flat, unique
filenames. Files with undeclared loadable
extensions, missing files, wrong variant/repository, movable revisions such as
`main`, or hash mismatches fail preflight before any ML import. HF cache file
symlinks are supported; their target bytes are hashed. Keep the manifest outside
the snapshot so it is not mistaken for tokenizer configuration.

The minimal Nano snapshot needs `s3gen_meanflow.safetensors`; the repository's
additional `s3gen.safetensors` is not used by this loader. Avoid fetching unused
weights. If extra loadable files are already present in a full local snapshot,
they must also have manifest hashes.

An optional, reviewed source overlay can preserve the existing environment:
place the exact pinned upstream `src/chatterbox` tree in an ignored runtime
directory such as `scripts/spikes/mac_s4b/.runtime/chatterbox`, then put the
`.runtime` directory on `PYTHONPATH` when invoking the existing Python. Preparing
that tree still follows the explicit download approval and source review gate;
this README does not install or fetch it. Preflight discovers the active
top-level package location without importing its `__init__.py`. Benchmarking
verifies that the imported loader's path and hash match the inspected source.
The base distribution version may still report `0.1.7`; the active source paths
and recorded Python source hashes identify the actual overlay code.

## Commands from the repository root

These Nano-first examples assume a reviewed Nano-capable environment, manifest,
and snapshot are already available. Use their real absolute paths. For Turbo,
use `--variant turbo`, its corresponding snapshot/manifest, and a compatible
environment (the existing S4a environment supports the Turbo loader).

```bash
PY=/absolute/path/to/reviewed-nano-env/bin/python
"$PY" scripts/spikes/mac_s4b/run_s4b.py preflight \
  --variant nano --snapshot /absolute/cache/snapshots/COMMIT_SHA \
  --manifest /absolute/manifests/nano.json
```

`preflight` uses only Python's standard library, reads/hashes local files, checks
the installed loader's AST and dependency metadata, and reports blockers as JSON.
It imports no torch/ML modules. With `--source /path/to/tts_turbo.py`, it can inspect
another code file without importing it; this override is unavailable to `bench`.
An uninstalled package remains a blocker even when source is provided.

To assess the disk gate for a **proposed** future fetch, add `--proposed-fetch`.
This requires at least 25 GiB free on the snapshot volume and downloads nothing.
A fully cached offline benchmark needs at least 2 GiB free on both the snapshot
and output volumes. A successful preflight does not establish that every hidden
dependency is cached: the real offline load may still fail.

After resolving every blocker, run CPU first, on AC power with the lid open and
other heavy applications closed. On macOS, prevent sleep for the whole process:

```bash
caffeinate -dimsu "$PY" scripts/spikes/mac_s4b/run_s4b.py bench \
  --variant nano --snapshot /absolute/cache/snapshots/COMMIT_SHA \
  --manifest /absolute/manifests/nano.json \
  --out scripts/spikes/mac_s4b/out/cpu_run1
```

For a separately authorized MPS run, choose `--device mps` and a new output
directory such as `out/mps_run1`. CPU is the default. MPS unavailability fails
clearly; it never silently falls back to CPU. Every output directory must be new,
so a retry cannot overwrite earlier evidence. The runner does not verify AC/lid
conditions; record any deviations when interpreting the result.

## Outputs, timing, and limits

- `results.json` records the pinned model identity, every manifest/file hash,
  installed Python package versions, Chatterbox Python source hashes, hardware,
  load time, and warning-category counts. It never records sentence text or raw
  exception/warning messages. Python and native library stdout/stderr are silenced.
- One warm-up is saved as a separate measurement and excluded from aggregate RTF.
  Each timed line records seed, character count, duration, synchronized generation
  time, RTF, current RSS, cumulative peak RSS, and MPS live/driver allocation when
  relevant. Memory is recorded immediately after generation and after cleanup.
  Cleanup, audio export, and watermark detection are outside generation timing.
- Outputs keep Chatterbox's Perth watermark. `line_*.wav` files are git-ignored.
  The existing watermarker's detector is called on each timed output. Raw finite
  scores are recorded; unavailable detectors are reported by exception type, with
  no fabricated pass/fail threshold. This does not test watermark survival through
  the eventual fit/mix/AAC pipeline.
- Hugging Face/Transformers offline flags and a socket guard are installed before
  ML imports. DNS, direct-IP TCP, `connect_ex`, and internet datagram/send methods
  are blocked. Blocked calls are counted without logging hosts. Any attempted
  network access invalidates the run, including an attempt the library catches.
  This in-process guard is not an OS firewall for arbitrary subprocesses.
- Partial JSON is checkpointed after each line. A failure records its exception
  type without a potentially text-bearing traceback. Exit status is nonzero for
  failed/blocked runs. RTF is total generation seconds divided by total generated
  audio seconds; the 90-minute estimate uses the earlier S4a assumption of
  55 minutes speech × 1.3 generation overhead, with a 270-minute whole-pipeline
  budget. It remains an estimate, not an end-to-end run.
- Built-in English voice timing does **not** establish Turkish-reference accent,
  voice similarity, actor switching, drift, intelligibility, watermark robustness,
  or a production model license audit. Nano and Turbo also have different model
  sizes and settings from the earlier multilingual baseline.

Run the standard-library safety tests without models or site packages:

```bash
python3 -S -m unittest discover -s tests/spikes -p 'test_mac_s4b.py' -v
```
