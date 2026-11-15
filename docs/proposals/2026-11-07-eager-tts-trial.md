# Q-51: four GCC components and an eager-only Nano trial

Prepared 2026-11-07; main-agent review completed 2026-11-10.

**Status: owner approved under D-95 on 2026-11-10.** The exact scoped amendment
is applied to SPEC §4.4. Runner/preflight qualification remains required before
this one authorized trial. The exact proposed artifacts,
component hashes, model files and limits are in
[`2026-11-07-eager-tts-trial.json`](2026-11-07-eager-tts-trial.json).
This is a Phase 0 experiment profile, not a production lock.

**Outcome:** the single approved trial completed November 11 and was verified
November 15. See the [result](../audits/2026-11-15-d95-eager-trial.md). The JSON
remains the immutable submitted approval/profile snapshot; its pre-run
qualification flags are not the current result. No repeat or expanded trial is
authorized by this successful outcome.

## Owner-approved decision

Extend the existing private remote GCC-runtime allowance to the **four exact
library files in the three exact upstream wheels** below, subject to their GCC
Runtime Library Exception 3.1 conditions and retained notices. Separately allow
one bounded **eager-only Nano qualification trial without Triton 3.2.0**, despite
Torch 2.6.0's Linux dependency declaration. Preserve D-94's private personal-use,
unchanged upstream-wheel, no binary redistribution and no driver-change limits.

D-95 was recorded before updating SPEC §4.4. Approval
covers this experiment after its implementation/preflight gates pass; it
does not select Nano, approve ordinary GPL runtime applications, clear Triton's
NVIDIA payloads, authorize a release or complete Phase 0.

| Upstream wheel | Additional component | Installed component SHA256 |
| --- | --- | --- |
| SciPy 1.17.1, CPython 3.11, Linux x86_64 | `scipy.libs/libgfortran-040039e1-0352e75f.so.5.0.0` | `c6090048eccc763522c12ef016f81da6b627cb3a044f55cf0479a839c41c0980` |
| Same SciPy wheel | `scipy.libs/libgfortran-8f1e9814.so.5.0.0` | `a95cc4ac4afad889f2d83088f46b5e6fa6cd5efd729db887e1e639147ec55b73` |
| scikit-learn 1.9.1, CPython 3.11, Linux x86_64 | `scikit_learn.libs/libgomp-e985bcbb.so.1.0.0` | `a43904e4fa297301d4640dc1bb3c8a3480b406f99e498eba9b1914b68aab604a` |
| Torch 2.6.0, CPython 3.11, Linux x86_64 | `torch/lib/libgomp-a34b3233.so.1` | `aa9c09dd9d3b8f42b355048284f2894f1b4023f676843a69084276e754914206` |

The JSON names each full wheel filename, URL and SHA256. SciPy's two files are
separate native identities; neither is silently covered by the existing NumPy
scope. Its delivered aggregate notice explicitly covers libgfortran with the
exception. scikit-learn's delivered COPYING likewise identifies libgomp and the
exception. `libquadmath` remains governed by the existing LGPL rule.

Torch's upstream wheel is installed **unchanged by VoxShift**. The upstream
packaging recipe itself renamed and repaired the bundled ELF library. The
[Torch provenance review](../audits/2026-11-07-q51-torch.md) links that recipe to
CentOS's GCC 4.8.5 library and the retained GCC source notices. This does not mean
the packaged file is byte-identical to the original RPM member.

The completed [private static comparison](../audits/2026-11-07-q51-static-comparison.md)
verified both complete archive hashes and both complete library hashes. ELF
identity, the GNU build ID, all four executable sections and `.rodata` match.
Only `.dynamic`, `.dynstr` and `.dynsym` have changed section contents; seven
other sections moved without changing content. These observations support the
documented metadata repair. Complete library bytes differ, no RPM signature was
verified, and the repair was not independently reproduced. This is provenance
evidence, not owner approval or clearance of every compiled dependency.

## Why omit Triton for this experiment

The [Triton review](../audits/2026-11-07-q51-triton.md) found NVIDIA compiler and
profiler payloads separately bundled inside its wheel, outside D-94's exact
NVIDIA-wheel allowance. Their hashes do not become covered merely because
Triton's top-level source is MIT. This proposal omits that one entire wheel;
it does not request permission to use those payloads.

The pinned Chatterbox Nano call paths use ordinary eager Torch operations and
have no explicit Triton/compiler call. Torch has absence-aware paths, but also
paths that require Triton. Compatibility without it is therefore a testable
hypothesis. No performance improvement or runtime success is claimed yet.

Torch's unchanged metadata requires `triton==3.2.0` on Linux x86_64. Record that
known conflict explicitly. Do not edit metadata or report a clean `pip check`.
Keep the prior `pykakasi`, `gradio` and `spacy-pkuseg` exclusions; stop on any
unexpected missing/conflicting dependency. An attempted compiler/Triton execution
must fail the trial, with no automatic install or backend substitution. The
reviewed runner must distinguish benign absence checks from execution attempts.

## Exact experiment and stop conditions

Use the November 6 verified **94 original artifacts minus Triton only**: 93
artifacts, comprising 92 wheels and the ANTLR 4.9.3 source archive. Their total
is **3,030,480,462 bytes**. Download each exact URL and verify its full SHA256;
use explicit offline `--no-deps` installation with no new resolution. Build only
the pinned ANTLR source and pinned Chatterbox source, offline without build
isolation, using the recorded build dependencies. Record newly built wheel and
installed-source hashes; their archive hashes are not assumed reproducible.

Chatterbox source stays at
`5de7a54aa4e5e2baadb0182dde554908b48b85c2`. Nano stays at
`ResembleAI/chatterbox-nano@71ccd1d0081b430592cea481f4307e764e07bc64`.
All nine model files have full SHA256 pins from the earlier smoke test, totaling
**1,942,099,748 bytes**. Runtime, model, source and unique pinned bootstrap
artifacts total **4,995,942,081 bytes**, excluding interpreter setup and metadata
traffic. The source archive checksum was computed in the earlier audit; it is
not a publisher-supplied checksum.

The trial order is deliberate:

1. After owner approval, finish main-agent code/diff/spec review and meaningful
   model-free tests. Confirm the static Torch result, fixed dependency inventory,
   retained notices and bounded interpreter setup before submission.
2. Reconcile a private notebook identity, live quota and the actual allocation.
   Use one visible Tesla T4, isolated Python 3.11.16 and no Mac ML environment.
   Record the host driver as an external prerequisite.
3. Rebuild and audit the fixed runtime, confirm exclusions, then run a model-free
   Torch/Chatterbox import, CUDA tensor and scaled-dot-product-attention probe.
   Hidden networking and compiler/Triton execution are blocked. A failure ends
   the trial **before model download**.
4. Only after that probe passes, fetch and verify the nine pinned model files.
   Run offline built-in-voice Nano with the existing original self-authored
   English fixture: warmup seed 1000, measured seeds 1001–1003. Preserve pinned
   source defaults and record effective generation settings. No reference voice,
   old film, transcript or consent-bearing media is uploaded.
5. Require finite, non-silent audio; run the real Perth detector on every
   measured clip and retain finite raw scores. Missing/unavailable/nonfinite
   measurements prevent acceptance. The previous three raw scores were all
   1.0; a finite score alone must not be labeled a watermark pass. Results
   inconsistent with that baseline leave watermark acceptance open for review.
   This proposal does not invent a production detector threshold or claim
   perceptual equivalence. Validate WAV structure, hashes, identity and the
   AI-generated test label locally.
6. Return bounded JSON/text notices and the three synthetic WAVs only. Remove
   source/runtime/model scratch, record observed cleanup and keep binaries out
   of saved outputs. Host retention is a separate issue. Record setup, queue,
   downloads, inference and transfers separately; the Q-19 whole-pipeline
   target is unchanged.

The outer session is capped at **1,200 seconds** and downloads at **6 GiB**.
Require at least 16 GiB free scratch initially and preserve 2 GiB
headroom; cap returned files at 32 MiB. No retry may silently expand these limits.
The prior audit recorded Python 3.11.16's executable hash but did not verify its
publisher archive or count uv-managed interpreter traffic. Before submission,
implement a bounded interpreter setup, with at most 512 MiB of interpreter
traffic counted within the 6 GiB aggregate cap. Record its exact artifact and
hash evidence and preserve the host-library limitation. No unbounded automatic
Python download is authorized by this profile; this is an implementation
requirement for the approved trial, not a request for another policy exception.

## Notice and clearance boundary

Retain the complete delivered notices, the pinned GCC notices and the recovered
ANTLR/Safetensors/Tokenizers notices identified by the source audit. The
[remaining vendor review](../audits/2026-11-07-q51-vendor-review.md) maps LGPL/MPL
components to the existing policy; a top-level package classifier alone is
insufficient. Runtime wheels and installed files must be reverified in the new
environment. The original audit evidence remains unchanged.

This proposed scope still leaves production compiled-dependency provenance,
release notices and interpreter/system-library coverage unfinished. A successful
English smoke would qualify only its exercised eager paths. It would not prove
Turkish cloning quality, V3 tokenizer behavior, Qwen watermark/offline compliance,
90-minute performance, crash recovery or production readiness.

## SPEC §4.4 addition applied under D-95

The existing policy and exclusions remain. The following bounded exception was added:

> For the Phase 0 eager-only Nano qualification trial described in
> `docs/proposals/2026-11-07-eager-tts-trial.md` and its accompanying JSON, extend
> the GCC runtime allowance only to the four exact SciPy 1.17.1, scikit-learn
> 1.9.1 and Torch 2.6.0 components identified there. Install the exact upstream
> wheels unchanged by VoxShift, retain the applicable delivered/source notices,
> and preserve the existing private-use, no-redistribution and no-driver-change
> conditions. For this trial only, omit the exact Triton 3.2.0 wheel despite
> Torch's declared Linux dependency; record the known dependency conflict without
> changing package metadata. Qualification must pass a model-free import/CUDA
> probe before downloading the model, then exercise only the pinned built-in-voice
> Nano smoke with hidden downloads and compiler/Triton execution blocked. Use
> one visible T4, the 1,200-second session and 6 GiB aggregate download limits,
> the listed artifact/notice checks and scratch cleanup. New or changed
> components and broader use require review. This experiment does not approve
> Triton's bundled NVIDIA payloads, production selection or release distribution.

## Preparation checks (2026-11-10)

Main-agent validation matched all 93 runtime entries to the prior verified
94-artifact inventory, with Triton as the only removal. All nine model files,
four additional native identities, retained notice hashes, source/fixture hashes,
bootstrap pins and byte totals match their evidence. Markdown links, JSON and
Python syntax checks and `git diff --check` passed. The complete local stdlib
spike suite passed 112 tests. These checks validate the prepared audit/profile;
the new TTS trial runner and inference have not run.

Owner approval was required because SPEC §4.4 explicitly escalates new runtime
components, and the Phase 0 plan reserves “licensing exceptions” and “dependency
exceptions” for the owner. D-94 does not already cover these four component
identities or authorize ignoring Torch's Triton requirement. The owner’s explicit approval supplies D-95; it does not approve broader scope.
