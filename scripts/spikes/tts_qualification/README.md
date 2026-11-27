# Phase 0 offline TTS source preparation

These stdlib helpers generate reviewed source overlays from the upstream files
already pinned in this directory. They do not install dependencies, download
models or run inference. They are experiments, not production providers.

- `v3_overlay.py` prepares the tr/en Chatterbox tokenizer used in the completed
  D-97 and D-98 private Kaggle trials. Preserve those recorded source identities.
- `qwen_overlay.py` prepares a 12Hz-only Qwen3-TTS subset for the two pinned Base
  snapshots and emits local snapshot validation and a real-Perth output wrapper.
  Qwen has not been run in an audited environment. Its generated receipt keeps
  `qualified_runtime`, `watermark_integrated` and `watermark_runtime_verified`
  false.

Read `PLAN.md`, Q-50 in `docs/OPEN_QUESTIONS.md`, and the current decisions before
changing or using either overlay. All D-95 through D-98 run approvals are consumed;
none authorizes a Qwen runtime build or inference trial.

## Model-free checks

From the repository root:

```bash
python3 -S -m unittest discover -s tests/spikes -p 'test_tts_*_overlay.py' -v
```

To inspect generated Qwen source without importing it or any ML library:

```bash
python3 -S - <<'PY'
import importlib.util
import tempfile
from pathlib import Path

source = Path('scripts/spikes/tts_qualification/qwen_overlay.py')
spec = importlib.util.spec_from_file_location('qwen_overlay', source)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
root = Path(tempfile.mkdtemp(prefix='voxshift-qwen-source-'))
out = root / 'overlay'
helper.prepare_overlay(out)
print(out)
PY
```

The destination must be new. The generator verifies the upstream source hashes
and catalog, retains the upstream license, marks modified files, checks generated
Python syntax and writes hashes in `OVERLAY_RECEIPT.json`. The generated package
is inspected as data during these checks; importing it would import ML libraries.

## Intended Qwen experiment boundary

A future approved worker must verify the generated overlay and environment
before importing either, stage the exact complete snapshot in private remote
scratch, deny network access during loading/inference, and call
`Qwen3TTSModel.from_pretrained` with an absolute local path and the pinned model
revision. Local Hugging Face `revision` arguments do not bind bytes by themselves;
the generated snapshot checks supply that binding. Do not replace the embedded
catalog or bypass those entry points.

The checks rehash the complete snapshot at successive load boundaries; that
overhead has not been measured. Use canonical paths without symlinks and keep
the staged files unchanged between validation and loading. These checks are not
protection against another process racing filesystem reads. The core loader's
config-object handoff is internal; external callers use the guarded public
loader, which rejects replacement configs and weights.

Voice-clone output intended for an experiment artifact must pass through
`qwen_tts.voxshift_watermark.generate_voice_clone_watermarked` with the exact
Perth implementation loaded by `load_real_watermarker`. Its return value is
`(marked_wavs, sample_rate, unrounded_detector_scores)`. Finite scores alone are
not watermark acceptance or calibrated confidence. A real run still needs to
verify sample-rate compatibility, the saved waveform, and later processing/mix
survival. Preserve AI-dubbed labels on any exported samples.

The upstream generation methods and internal speech-tokenizer decode remain
available and are not independently watermarked. Keeping their algorithms intact
does not authorize using their raw output as an experiment result. This is an
entry-point contract for a future worker, not a sandbox against arbitrary Python
code. No worker or production provider is built here.

The wrapper returns fixed diagnostics for malformed output and watermark-stage
failures. Upstream generation errors propagate, and caller arguments/model state
can retain private reference audio or text. Do not log exception messages,
traceback locals, generation kwargs, transcripts or reference contents. A future
worker must report sanitized error codes and reviewed metadata only.

## Remaining gates

Qwen needs its own resolved, hashed dependency set and complete package/native
component/notice audit. Removing the unused 25Hz, SoX, ONNX and Gradio paths does
not prove that the resulting environment loads successfully. Perth's undeclared
dependencies must be listed explicitly; existing Nano/V3 runtime exceptions do
not extend automatically to Qwen.

Before an inference trial, prepare a concrete proposal covering runtime artifacts,
any dependency exception, one-T4 settings, download/time/output limits, offline
guards and cleanup. Base models require an eligible voice reference with explicit
cloning consent; a transcript-free embedding path does not remove that gate.
Turkish-reference-to-English quality, voice consistency, performance and production
selection remain unverified. Local model execution/downloads remain deferred.
