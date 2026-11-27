# Q-50: staged Qwen artifact review and environment probe

Prepared 2026-11-21; source review completed 2026-11-23. **CPU collection authorized
by the owner's continuation on November 23 and submitted once as version 1.**
See `scripts/spikes/kaggle_qwen_probe/out/run1-submission.json`. The scope is one
small **CPU static artifact collection**. The later 62-package
environment probe is a non-executable annex; it needs further review and a fresh
Qwen-specific owner decision. Neither stage loads a Qwen model or uses a voice
reference. No SPEC amendment is proposed for reading wheel archives as data.

**Result:** version 1 passed on November 23 and all returned evidence was
verified November 24; the single static authorization is consumed. Read the
[collection result and notice follow-up](../audits/2026-11-24-qwen-static-wheels.md).
The future environment annex remains unapproved and disabled.

The [exact profile](2026-11-21-qwen-environment-probe.json) separates
`static_review.owner_approved` (single CPU execution authorization) from root
`owner_approved` and policy flags (future runtime scope). Only the static
execution flag is true; all future runtime flags remain false. The JSON is the
immutable pre-submission snapshot; run status/evidence is recorded separately.
Completing static collection never enables installation,
imports or the GPU worker automatically.

## Immediate stage: collect three wheels as data

The [November 20 dependency investigation](../audits/2026-11-20-qwen-runtime-preparation.md)
identified three changed/new artifacts relative to the completed Chatterbox
environment. Their exact-version PyPI JSON and wheel METADATA were read; their
complete wheels and notices have **not** yet been inspected. A `py3-none-any`
tag or Apache classifier does not establish full contents or license clearance.

| Artifact | Bytes | Published SHA-256 |
| --- | ---: | --- |
| `transformers-4.57.3-py3-none-any.whl` | 11,993,463 | `c77d353a4851b1880191603d36acb313411d3577f6e2897814f333841f7003f4` |
| `accelerate-1.12.0-py3-none-any.whl` | 380,935 | `3e2091cd341423207e2f084a6654b1efcd250dc326f2a37d6dde446e07cabb11` |
| `huggingface_hub-0.36.0-py3-none-any.whl` | 566,094 | `7bcc9ad17d5b3f07b57c78e79d527102d08313caa278a641993acddcb894548d` |
| **Total** | **12,940,492** | **12.341 MiB; below the 16 MiB cap** |

Use one private `voxshift-qwen-wheel-audit` CPU notebook with its existing host
Python standard library. Fetch only the three pinned upstream URLs in the JSON.
Read ZIP members as data; do not install packages, add wheels to an import path,
execute entry points, run builds, enable a GPU/TPU or download any model.
No reference media, transcript, fixture or secret is an input.

Limits are fixed in `static_review.limits`:

- One session, no retry; 600 seconds outer / 500 seconds worker.
- At most 16 MiB received downloads, including incomplete transfers; expected
  wheel bytes are 12,940,492. No dependency/index/interpreter download.
- At most 32 MiB returned, reserving 8 KiB for the launcher; at most 16 MiB total
  exported notice/header text. Never return archives, native files or weights.
- At least 1 GiB initial scratch free and 512 MiB remaining; at most 128 MiB
  expanded per wheel, 8 MiB per member and 20,000 members per wheel.

The coordinator must verify whole-file sizes/hashes before inspection. The
inspector must reject unsafe paths, special members, duplicate entries, exceeded
expansion limits and inconsistent RECORD identities; collect a bounded entry/hash
inventory, metadata, complete discovered notices and source notice/header
excerpts. Record unexpected native/model-like/entry-point content for review
without executing it. Delete downloaded/scratch content before final output.
The package and launcher must carry the exact reviewed profile/source identities.

**Stop after collection.** The main agent reviews the complete artifact/notice
evidence and any flags before installation or import is considered. Missing,
ambiguous or conflicting terms remain gaps; successful ZIP checks do not grant
license clearance. Static inspection needs no GCC/Triton runtime exception.
Its execution flag records operational authorization, not a new policy decision.
The coordinator/inspector/packager have passed main-agent source review and
model-free checks. The profile pins their exact hashes; dry packaging is permitted
with either a draft or authorized static execution flag. The resulting notebook contains only
the static coordinator, stdlib inspector and profile, never the future probe.
See the [run boundary and verification instructions](../../scripts/spikes/kaggle_qwen_probe/README.md).

## Later environment-only probe: non-executable annex

This annex makes the next candidate reviewable without authorizing it. It is
the 62-distribution metadata projection, not a completed resolver or installed
audit. It retains 59 exact baseline wheels, replaces Transformers 5.2.0 with
4.57.3 and Hub 1.33.0 with 0.36.0, and adds Accelerate 1.12.0. All 62 exact URLs,
versions, filenames, sizes, hashes and metadata identities are in `runtime`.

| Proposed download group | Bytes |
| --- | ---: |
| 62 runtime wheels | 2,999,247,705 |
| pip 26.3 bootstrap | 1,950,951 |
| CPython 3.11.16 archive | 30,778,779 |
| **Total** | **3,031,977,435 (2.82375 GiB)** |
| Headroom under 4 GiB | 1,262,989,861 |

Setuptools 80.10.2 is needed by Perth and is already counted among the 62 wheels;
its bootstrap listing is the same artifact, not a second download. The expected
installed distribution set contains 63 names including pip. No uv, Chatterbox
archive, sdist or package build is proposed. Reuse neither cached bytes nor
installed packages without explicit identity verification.

The interpreter is the exact previously verified archive
`cpython-3.11.16+20260901-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz`,
SHA-256 `64427febea27864d136db46c8efe968eb6fa5ca2813ce1dca4bb95aec31cb2e4`.
Its executable must match
`1e761eb19d6f2594ab8dc64bd99ad4e1753589f3bf1ec199e4eef3aaa21e3930`.
The original pinned interpreter descriptor is retained, with the later D-98
full-archive evidence cited separately. Host driver/system libraries remain
outside the wheel evidence.

The source input is `QwenLM/Qwen3-TTS` at
`022e286b98fbec7e1e916cb940cdf532cd9f488e`. The generated overlay contains
14 files / 263,161 bytes, including upstream LICENSE and `OVERLAY_RECEIPT.json`.
`source.overlay.files` pins every generated file, and the profile also pins the
helper, original source hashes and model-catalog identity. Generating/hashing
this source is a model-free operation; the catalog does not authorize fetching
any listed weights. The Qwen helper hash at preparation is
`1feff5fc8938f28ede5b79661ddbd782f1c71858ac4b22b0f28291dc8bd6cc47`.

The future probe would have one visible Tesla T4, one session, 1,200 seconds,
4 GiB aggregate downloads and 32 MiB returned, with no retry. Its only runtime
work is importing the exact 12Hz source/processor/tokenizer APIs and real Perth
class, then fixed FP16 eager/SDPA CUDA operations. No model constructor,
`from_pretrained`, weight loading, Qwen downloads, reference upload, synthesis or
Perth construction is allowed. The existing Perth wheel includes its identified
checkpoint as inert package content; it must not be loaded, separately fetched
or returned. No output audio or transcript exists for this stage.

### What must precede that future probe

1. Complete the CPU collection and main review of actual changed-wheel contents,
   notices and identities. Record the reviewed evidence; do not turn metadata
   declarations into clearance. Finish and review a concrete environment
   coordinator/package/probe and its acceptance checks.
2. Obtain a separate Qwen-specific owner decision for this one environment
   session and the exact trial-limited exceptions. D-95–D-98 are consumed. The
   annex names, but does not approve, the same two SciPy libgfortran components,
   scikit-learn libgomp and Torch libgomp; their exact package/file/notice hashes
   are copied in `policy.additional_gcc_components` with all scope flags false.
   The thirteen NVIDIA wheels and NumPy components remain subject to D-94's
   terms and scope review. No driver changes or binary redistribution.
3. Explicitly decide the omission of `triton==3.2.0` despite Torch 2.6.0's Linux
   requirement. Its exact omitted artifact is recorded; preserve upstream
   dependency metadata and report the known conflict. The previous experimental
   omission does not transfer to Qwen. Installing Triton instead would be a new
   unreviewed payload, not an automatic fallback.
4. Only under that separately scoped approval, fetch/hash pinned artifacts,
   install reviewed wheels offline in a fresh environment and audit installed
   RECORD/native/notice and dependency identities before any target import.
   Fail every unexpected package, missing/conflicting dependency or changed
   component. Then verify the complete overlay set and run the bounded worker
   with network/compiler/Triton/hub-kernel paths denied. A new finding stops work;
   it does not silently extend the approval.

Those future installed checks can be required by a concrete approval profile;
they need not already have run to prepare that profile. This prevents a circular
requirement to execute an unapproved environment merely to request its audit.
There is no GCC/Triton decision to make for the immediate static CPU collection.

No cloning consent is needed for these no-reference/no-synthesis stages. A later
Qwen model/cloning comparison needs a separate model/inference scope and eligible
consent under D-84/D-86; Q-45/Q-47/Q-48 remain unaffected. The environment probe
cannot establish offline snapshot completeness, Qwen/Perth sample-rate behavior,
watermark survival, audio quality, speed, end-to-end budget or production choice.

## Preparation checks and remaining work

The proposal derives all artifact identities from existing metadata/receipts;
none was downloaded anew. Byte sums fit both proposed caps. Source generation is
stdlib-only and pins every output. All **429 stdlib spike tests** pass, including
54 new checks for this preparation. Main-agent review covered the profile,
static coordinator/inspector/packager, disabled probe, generated notebook source,
and a dry bundle with private CPU metadata and empty attached inputs. Tests use
synthetic ZIPs, dependency/import doubles and network doubles; no target package
was imported or installed.

The reviewed collector checks complete hashes before inspection, stages evidence
outside saved outputs, enforces limits before copying it, and gives the outer
launcher ownership of downloads for timeout cleanup. Redirects are rejected
before their response bodies can escape download accounting. Packaging rejects
stale source-review hashes. The actual changed-wheel evidence and later runtime
qualification did not exist at preparation. The November 23 continuation
authorized only the concrete CPU collection, and its private notebook identity
was reconciled before the single submission with a requested 600-second platform
cap. No SPEC or runtime-policy decision changed. Collection cannot enable the
future runtime probe; actual returned evidence and review are recorded separately.
