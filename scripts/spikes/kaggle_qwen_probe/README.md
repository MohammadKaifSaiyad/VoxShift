# Q-50: static wheel review, then a separate environment probe

Phase 0 source preparation, reviewed November 23, 2026. The owner's continuation
authorized the exact CPU collection, submitted once as version 1 on November 23;
see `out/run1-submission.json`. The runnable component is a **CPU-only ZIP inspection** of
three pinned public wheels. It never installs or imports their code. The future
T4 probe is a disabled annex and is not included in the CPU notebook bundle.

**Result, November 24:** the single collection passed and all 2,263 returned
files verified (3,002,550 bytes; 2.406 seconds collector time). Its authorization
is consumed. See the [result and notice review](../../../docs/audits/2026-11-24-qwen-static-wheels.md).
Original/vendor notice mapping remains open; this is not runtime clearance.

**Environment stage, November 27:** the notice mapping is finished (two
provenance questions escalated) and the environment-only runner
(`run_environment.py`, `environment_contract.py`, `package_environment.py`) is
prepared against the draft profile
[`2026-11-27-qwen-environment-only-trial.json`](../../../docs/proposals/2026-11-27-qwen-environment-only-trial.json).
It refuses to run until a recorded owner decision sets its approval flags. Dry
packaging (never into the repository) is:

```bash
python3 -B -S scripts/spikes/kaggle_qwen_probe/package_environment.py \
  --owner <owner> --output <scratch-dir>/qwen-environment
```

Read the [proposal](../../../docs/proposals/2026-11-21-qwen-environment-probe.md)
and its JSON profile before use. The static execution flag and future runtime
policy flags are separate; only the static execution flag is true. Reading
archives as data needs no new GCC/Triton licensing exception. Installing or
importing the future Qwen runtime requires the changed-wheel review and a fresh
owner decision under SPEC §4.4.

## What is prepared

- `inspect_wheels.py`: bounded stdlib ZIP inspection, full artifact/METADATA
  pins, complete file RECORD checks, entry/hash inventory, notices and leading
  Python comment headers. It rejects unsafe paths, native payloads, startup
  hooks and exceeded bounds. Console entry-point declarations are recorded,
  never executed. Every result requires main-agent review.
- `run_static_audit.py`: exact three-artifact scope, fixed download/output/time
  limits, no redirects or retries, and sanitized errors. All downloaded/staged
  bytes stay under the launcher's private `/tmp` directory. Only validated
  bounded JSON/text is copied to saved output after successful collection.
- `package_static.py`: prepares a private CPU notebook with no attached inputs,
  pins source/profile hashes, verifies the reviewed source identities and runs
  the child with `python -S`. Child stdout/stderr is discarded; launcher receipts
  are bounded. Its timeout cleanup owns the worker's downloaded archives too.
- `probe.py`: separately prepared future import/FP16 math-SDPA worker, with
  offline/compiler/model-loading guards and a 120-second/64-KiB local contract.
  It refuses the current unapproved profile. Its future environment coordinator,
  full installed audit and runtime approval are still required. No Qwen or Perth
  model is constructed by this probe.
- `verify_static.py`: local stdlib verification of the exact returned file set,
  submission/profile identity, artifact/METADATA/RECORD assertions, every notice
  hash and size, limits and cleanup receipts. It grants no license or runtime
  clearance and cannot replay deleted remote archives.

## Local checks and dry packaging

These commands use stdlib tests and doubles only; they do not run ML or download
wheels/models:

```bash
python3 -S -m unittest discover -s tests/spikes -p 'test_qwen_*.py' -v
python3 -S -m unittest discover -s tests/spikes -p 'test_kaggle_qwen_probe.py' -v
```

Dry packaging requires a new destination and never submits a notebook:

```bash
python3 -S scripts/spikes/kaggle_qwen_probe/package_static.py \
  --owner mohammadkaifsaiyad \
  --output /private/tmp/voxshift-qwen-wheel-audit-review
```

Draft bundles are non-executable while `static_review.owner_approved` is false.
The current immutable profile records the single November 23 authorization;
consult the submission/result receipts before any action. Do not reuse it for
a second run or flip future runtime policy flags to enable CPU inspection.
The submitted source receipt is preserved; changing the profile changes the
source identity.

## Static collection contract

One private `voxshift-qwen-wheel-audit` CPU session, GPU/TPU disabled, no attached
datasets/models/notebooks/competitions. Before submission reconcile existing
remote identity/status and verify privacy, empty inputs, CPU allocation and the
600-second platform cap. A submission consumes the one recorded run; do not
automatically retry. Record queue, execution and transfer timing separately.

Download only Transformers 4.57.3, Accelerate 1.12.0 and Hugging Face Hub 0.36.0:
**12,940,492 bytes** total, inside a **16 MiB** archive-body cap. Worker deadline
is 500 seconds; outer child timeout is 550 seconds, reserving cleanup time within
the 600-second session. Require 1 GiB initial and 512 MiB remaining scratch.
Inspect at most 128 MiB expanded/8 MiB per member/20,000 members per wheel; the
inspector also bounds compression ratio and individual text/header sizes.

Return at most 32 MiB JSON/text, with 8 KiB reserved for the launcher and at most
16 MiB exported notice/header text. Normal results contain `run.json`, three
distribution JSON inventories, `notices/` and `launcher.json`. A failure may
return only the fixed failure and cleanup receipts. No wheel, package source
tree, native binary, weight, transcript, audio or secret belongs in saved output.

Verify returned source/profile/artifact hashes, file inventory, notice hashes,
limits and cleanup receipts locally. `collected_requires_review` is collection
success, not license clearance. Leading comments do not establish the absence
of later/embedded notices; unresolved source provenance requires more review.
Worker/launcher cleanup is observed scratch removal, not guaranteed platform
erasure after forced termination or retention.

Verify the downloaded collection against the immutable submitted profile and
trusted source receipt (outside the collection directory):

```bash
python3 -B -S scripts/spikes/kaggle_qwen_probe/verify_static.py \
  --results scripts/spikes/kaggle_qwen_probe/out/run1/voxshift-qwen-wheel-audit \
  --profile docs/proposals/2026-11-21-qwen-environment-probe.json \
  --source-receipt scripts/spikes/kaggle_qwen_probe/out/run1-source-receipt.json
```

## What stays blocked

The later 62-wheel runtime candidate is **2,999,247,705 bytes**; including its
unique pip bootstrap and pinned Python archive gives **3,031,977,435 bytes**.
Those are metadata/evidence identities, not a Qwen environment audit. The three
changed wheels now have verified contents and an initial notice review; original
license references and vendor notice mapping still need completion. The four trial-limited GCC components
and Torch's declared-but-omitted Triton need a new Qwen-specific owner decision;
D-95 through D-98 are consumed. Future package/native/notice/installed checks
must pass before target imports. No model download or inference is in either
prepared stage; a later cloning experiment also needs eligible reference consent.
