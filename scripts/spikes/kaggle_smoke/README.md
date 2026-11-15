# Private Kaggle GPU smoke test

Throwaway Phase 0 test of D-90's remote-compute proposal. It runs official
Chatterbox Nano on one visible GPU, with a built-in voice and three self-authored
English sentences. No movie, voice reference, external dataset, HF secret, or
local model execution is required. The generated audio is synthetic.

This is the first compute and result-transfer check. It does not approve the
main application's remote architecture or satisfy the full dubbing acceptance
criteria. The real GPU run and its output must be reviewed separately from the
model-free tests.

## What runs remotely

1. Refuse execution outside a Linux Kaggle session; require an NVIDIA GPU before
   any setup/download. Record accelerator, driver, and scratch capacity.
2. Create an isolated Python 3.11 environment in `/tmp`, using uv. Install a
   pinned explicit runtime set, then install Chatterbox source with `--no-deps`
   at `5de7a54aa4e5e2baadb0182dde554908b48b85c2`. The three excluded packages
   (`pykakasi`, `gradio`, `spacy-pkuseg`) are not requested or imported.
3. Fetch nine explicit files from `ResembleAI/chatterbox-nano` at revision
   `71ccd1d0081b430592cea481f4307e764e07bc64`. Validate the upstream commit and
   ETag (LFS SHA256 or Git-blob SHA1), calculate local SHA256s, and cross-check
   the known weight/conditioning hashes from the upstream review. The unused
   `s3gen.safetensors` is not fetched. Model files stay in scratch.
4. Start a separate inference process, block optional modules and internet
   sockets before imports, then load `from_local(..., device="cuda", nano=True)`.
   Verify installed source identity and built-in conditioning. Exclude a warmup
   from synchronized generation timing, generate three WAVs, and measure raw
   Perth detector scores. Source hashes, versions, runtime/memory, and RTF go
   into JSON; source sentence text and raw exception messages do not.
5. Export a small checked result bundle to `/kaggle/working/voxshift-smoke/`.

The whole launcher has a 20-minute subprocess deadline. Timeout kills the worker
process group. Installation and model-worker stdout/stderr are discarded, so
notebook logs contain only a small status JSON. Failure JSON records stage,
exception types and (for worker exceptions) frame locations without message or
source-line text. GPU absence stops before package/model downloads. A minimum
12 GiB of scratch is required. This is a runtime/resource guard, not a quota
availability guarantee.

The runtime list reproduces the existing S4a package versions where applicable;
it is not a completed production dependency/license audit. The chosen source and
model cards declare MIT, and the Perth watermark is retained. Synthetic built-in
voice timing does not establish Turkish-reference accent, voice similarity,
intelligibility, or watermark survival through fitting/mixing/AAC.

## Submit and inspect

Use the existing authenticated Kaggle CLI. Render `kernel-metadata.template.json`
to `kernel-metadata.json`, replacing `KAGGLE_USERNAME` with the authenticated
owner's username. Keep `is_private=true`, GPU enabled, and every data-source list
empty. Do not attach `voxshift-s3-clips` or any other old film dataset.

From the repository root, with the Kaggle CLI available:

```bash
kaggle kernels push -p scripts/spikes/kaggle_smoke --accelerator NvidiaTeslaT4 --timeout 1200
kaggle kernels status USERNAME/voxshift-smoke
kaggle kernels output USERNAME/voxshift-smoke -p scripts/spikes/kaggle_smoke/out
```

The exact GPU choice is subject to the account's current allowance and service
availability. Stop other interactive GPU sessions before submission to avoid
spending quota twice. This script needs no secret attachment or editor-based
rerun because the selected Nano model is ungated. Keep the notebook private.

Inspect `out/voxshift-smoke/results.json`, `summary.md`, and `bundle.zip` after
the run. A successful notebook exit is not sufficient: require completed worker
status, three finite non-silent clips, zero hidden network attempts, expected
source/weight identities, and usable watermark measurements. Review unexpected
results before declaring a pass.

The ZIP contains only results, a summary, synthetic WAVs, and a manifest with
per-file sizes and SHA256s. Model/environment files are excluded. On the Mac,
validate the downloaded ZIP without importing ML:

```bash
python3 -c 'import importlib.util; from pathlib import Path; p = Path("scripts/spikes/kaggle_smoke/run_smoke.py"); s = importlib.util.spec_from_file_location("smoke", p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); m.validate_bundle("scripts/spikes/kaggle_smoke/out/voxshift-smoke/bundle.zip"); print("Bundle checksums OK")'
```

## Model-free checks

```bash
python3 -S -m unittest discover -s tests/spikes -p 'test_kaggle_smoke.py' -v
```

The checks cover private/no-input submission metadata, local execution refusal,
artifact integrity, the minimal model file list, excluded dependencies, network
blocking, timing validity, and exported bundle checksums/path boundaries. They
do not install anything or execute a model.
