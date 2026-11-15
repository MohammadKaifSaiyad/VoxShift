# Private Kaggle batch checkpoint experiment

Phase 0 only. See [PLAN.md](PLAN.md). Twelve self-authored English lines use the
same pinned Nano built-in voice as `../kaggle_smoke/`. The first notebook stops
after six completed items. A separate notebook imports that checkpoint and
generates the other six. No model executes or downloads on the Mac.

Verified on 2026-10-31: both private version-1 runs passed. The fresh session
reused the first six WAVs byte-for-byte and completed all twelve items, totaling
34.16 s audio. See `out/run1-start/audit.json`, `out/run1-resume/audit.json` and
`docs/spikes.md` for evidence and timings.

The input snapshot includes the source, model/source revisions, voice and
conditioning hash, config, overrides, text and deterministic actor seed. A
changed snapshot refuses resume. Every completed mono 24 kHz PCM16 WAV is hashed;
imports check the full archive before writing. Reports contain identities,
hashes and measurements, not dialogue. Speech is AI-generated and watermarked.

The built-in conditioning file is fetched and hash-checked in each session.
This tests conditioning identity and byte-preserving reuse, not perceptual
voice similarity or a production drift gate. The deliberate pause also does
not establish recovery after a platform hard kill: unsaved Kaggle outputs may
be lost. The future application still needs its DB-backed editable state,
review gates, full provider protocol and retention/purge design.

## Local checks

No installs are required:

```bash
python3 -S -m unittest discover -s tests/spikes -v
```

The package helper assembles only three reviewed source modules into the single
code file Kaggle accepts. It creates a private GPU notebook with no attached
datasets, competitions, model sources or secrets. The second run attaches only
the first run's synthetic output. Upload directories are separate from the
repository so existing media and credentials cannot be included accidentally.

## First half

Use the existing Kaggle CLI/account; check `kaggle quota --format json` first.
Run from the repository root, choosing a new output directory each time:

```bash
python3 -S scripts/spikes/kaggle_batch/package_run.py \
  --owner YOUR_KAGGLE_USERNAME --mode start --output /tmp/voxshift-batch-start
kaggle kernels push -p /tmp/voxshift-batch-start \
  --accelerator NvidiaTeslaT4 --timeout 1200
kaggle kernels status YOUR_KAGGLE_USERNAME/voxshift-batch-start
kaggle kernels pull YOUR_KAGGLE_USERNAME/voxshift-batch-start \
  -p /tmp/voxshift-batch-start-remote --metadata
kaggle kernels output YOUR_KAGGLE_USERNAME/voxshift-batch-start \
  -p scripts/spikes/kaggle_batch/out/start \
  --file-pattern '(^|/)(checkpoint[.]zip|results[.]json|worker[.]json|model-manifest[.]json)$'
```

Verify the pulled source checksum against the submission and ensure
`is_private=true` with empty source lists. Require `results.json` and
`worker.json` status `paused`, generated IDs `line_000` through `line_005`, no
reused IDs, and zero inference network attempts. Verify the downloaded ZIP
through `batch_protocol.import_checkpoint` with `run_batch.synthetic_job()`;
the protocol is stdlib-only. Its SHA256 must match both reports. Never rely on
a notebook's successful exit alone.

For example, validate a downloaded first-half checkpoint from the repository
root (adjust the output directory to your download):

```bash
python3 -S - <<'PY'
import hashlib, json, sys, tempfile
from pathlib import Path
sys.path[:0] = ['scripts/spikes/kaggle_smoke', 'scripts/spikes/kaggle_batch']
import run_smoke
sys.modules['smoke'] = run_smoke
import run_batch
folder = Path('scripts/spikes/kaggle_batch/out/start/voxshift-batch')
bundle = folder / 'checkpoint.zip'
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
report = json.loads((folder / 'results.json').read_text())
assert digest == report['checkpoint_sha256'] == report['worker']['checkpoint_sha256']
with tempfile.TemporaryDirectory() as temporary:
    checkpoint = run_batch.protocol.import_checkpoint(
        run_batch.synthetic_job(), bundle, Path(temporary) / 'audio')
assert len(checkpoint['results']) == 6
print(digest)
PY
```

## Fresh-session resume

After independently verifying the first checkpoint, supply its SHA256:

```bash
python3 -S scripts/spikes/kaggle_batch/package_run.py \
  --owner YOUR_KAGGLE_USERNAME --mode resume \
  --checkpoint-sha256 VERIFIED_CHECKPOINT_SHA256 \
  --output /tmp/voxshift-batch-resume
kaggle quota --format json
kaggle kernels push -p /tmp/voxshift-batch-resume \
  --accelerator NvidiaTeslaT4 --timeout 1200
```

The resume submission attaches `YOUR_KAGGLE_USERNAME/voxshift-batch-start`.
The entry point finds exactly one `checkpoint.zip` with the supplied checksum;
then the launcher and isolated worker each validate the job and WAVs before
reuse. Thus an updated upstream notebook cannot silently supply another result.

Fetch and verify as above using the resume slug and a separate destination.
Require `completed`, the original six IDs listed as reused, the remaining six
listed as generated, twelve verified WAVs, and unchanged hashes/metrics for
every reused row. Model/source/conditioning identities and the job hash must
agree across both sessions. Record setup and inference times separately and
check the live quota again after completion.

Both runs have a 20-minute cap and one visible GPU. Large files live in remote
scratch. Only generated audio and small reports/checkpoints are saved. The
bundle and WAVs are gitignored; no film, private references, or consent data
belong in this experiment. Source code remains a throwaway spike, not a
production model selection or a changed acceptance reference.
