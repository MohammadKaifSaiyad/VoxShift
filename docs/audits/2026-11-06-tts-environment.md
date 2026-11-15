# Private TTS environment audit — 2026-11-06

**Evidence collection passed; runtime clearance is still open.** The corrected
private Kaggle audit verified the exact D-94 artifacts, installed-file records
and exported notices without importing ML or loading a TTS model. It also found
additional bundled components that D-94 does not automatically approve. Q-51
tracks those gaps; new inference in this environment remains paused.

## Run and verification

Notebook: [voxshift-env-audit, version 2](https://www.kaggle.com/code/mohammadkaifsaiyad/voxshift-env-audit)
(version number is recorded in the submission receipt; use the notebook's version
history). The source was independently pulled and matched to the local submission;
private visibility and all four empty input-source lists were verified.

| Measure | Result |
| --- | --- |
| Script elapsed, including setup and collection | 154.068 s; excludes Kaggle queue/launch and local transfer/review |
| Hardware | Two Tesla T4s allocated, 15,360 MiB each; only GPU 0 visible to children; no inference |
| Host driver | 580.178.04; no driver installation or modification |
| Isolated interpreter | Python 3.11.16 |
| Original dependency artifacts | 94, all full SHA256 matches; 3,283,638,098 bytes |
| Installed distributions | 96, including the audit installer and built Chatterbox source |
| Installed RECORD entries verified | 25,785; zero reported mismatches/errors |
| Files hashed in the environment | 6,050,091,852 bytes |
| Native files inventoried | 329; no unrecorded native files found in site-packages |
| Notice entries verified locally | 186; duplicate content references share exported text files |
| Returned JSON/text | 12,411,905 bytes under the dedicated output directory |
| D-94 comparison | All 14 original artifacts and all 17 previously reviewed notice hashes match |
| Excluded packages | `pykakasi`, `gradio`, `spacy-pkuseg` absent |
| Cleanup | Environment/cache/source scratch removal reported on normal exit |
| Rounded quota readings | 29.87 GPU hours before; 29.82 after |

The source remains Chatterbox commit
`5de7a54aa4e5e2baadb0182dde554908b48b85c2`; the same sixteen explicit dependency
pins as the Nano transport experiments were used. Transitive versions were
resolved on this run and are recorded, not adopted as a production lock.
`antlr4-python3-runtime` was built from a verified source distribution. The
Chatterbox archive, derived wheels and interpreter have computed hashes, clearly
distinguished from hashes matched against a publisher checksum.

Evidence is in
[`out/run2/audit.json`](../../scripts/spikes/kaggle_env_audit/out/run2/audit.json),
[`run.json`](../../scripts/spikes/kaggle_env_audit/out/run2/voxshift-env-audit/run.json),
[`environment.json`](../../scripts/spikes/kaggle_env_audit/out/run2/voxshift-env-audit/environment.json)
and the neighboring `licenses/` directory. The submission receipt records the
uploaded source and embedded module hashes. The old November 2 evidence remains
a historical range-read audit; its original full-wheel flags are not rewritten.

## Startup correction

Version 1 on November 4 failed before any package download: `nvidia-smi` returned
12, which NVIDIA documents as an NVML library lookup/load failure. The runner had
removed `LD_LIBRARY_PATH`. Preserving that host operational variable fixed GPU
preflight in version 2; secrets, `LD_PRELOAD` and `PYTHONPATH` remain excluded.
No driver was installed. [NVIDIA reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

The regression failed before the fix. All **95 stdlib spike tests** pass after
it, along with source syntax, JSON and whitespace checks. These tests exercise
spike boundaries, not an application or model-quality test suite.

## Additional component findings

Exact wheel, component and notice hashes are preserved in
[`2026-11-06-runtime-component-findings.json`](2026-11-06-runtime-component-findings.json).
The following are findings for review, not new policy exceptions.

| Package | Finding | Remaining work |
| --- | --- | --- |
| SciPy 1.17.1 | Two bundled `libgfortran` binaries; the delivered notice explicitly supplies GPL with GCC Runtime Library Exception 3.1. Its `libquadmath` notice is LGPL. | Review the additional GCC component identities and obtain the required scope decision; D-94's initial GCC artifact is NumPy only. |
| scikit-learn 1.9.1 | Bundled `libgomp-e985bcbb.so.1.0.0`; delivered COPYING maps it to GCC Runtime Library Exception 3.1. | Same scope review; retain its actual delivered exception notice. |
| Torch 2.6.0 | Bundled `libgomp-a34b3233.so.1`; the collected LICENSE/NOTICE do not explicitly map that binary to GCC's exception. | Establish release-build provenance and applicable notice/exception mapping before proposing clearance. A filename alone is insufficient. |
| Triton 3.2.0 | Includes CUPTI, `libnvperf`, checkpoint/sampling libraries, `ptxas`, `cuobjdump`, `nvdisasm` and `libdevice.10.bc`, with no installed license file detected. None of its CUPTI-library hashes matches the D-94 NVIDIA-package native hashes. | Audit the separately licensed NVIDIA payloads and their exact source/build mapping, then prepare the concrete scope decision or a qualified dependency alternative. Top-level MIT is insufficient. |

Triton's v3.2.0 tag resolves to
`9641643da6c52000c807b5eeed05edaec4402a67`. Its
[toolchain version file](https://github.com/triton-lang/triton/blob/9641643da6c52000c807b5eeed05edaec4402a67/cmake/nvidia-toolchain-version.json)
pins NVIDIA components at 12.4.99, and its
[build script](https://github.com/triton-lang/triton/blob/9641643da6c52000c807b5eeed05edaec4402a67/python/setup.py)
downloads/copies the toolchain archives. This is source-build evidence; matching
the packaged payloads to those original archives remains unfinished. D-94's
12.4.127 CUDA wheel review does not establish that mapping.

## Notice gaps and keyword flags

The installed audit found no license files for ANTLR Python runtime 4.9.3,
Safetensors 0.5.3, Tokenizers 0.22.2 and Triton 3.2.0. Their top-level upstream
licenses were subsequently retrieved at resolved release commits and hashed in
[`2026-11-06-supplemental-notices/manifest.json`](2026-11-06-supplemental-notices/manifest.json).
These supplementary texts do not replace the original installed evidence, prove
binary build provenance or clear bundled Rust/C++/NVIDIA dependencies.

Keyword flags are not license decisions. Packaging and Identify include catalogs
of license identifiers; Python-license notices mention GPL compatibility; MPL
text defines other license families. Torch's aggregate notice includes GPL text
for a dependency's **test** directory, and Pillow's aggregate notice describes
GPL build-system files excluded from its binaries. Those mentions alone do not
establish an ordinary GPL runtime dependency. Conversely, Setuptools includes an
actual vendored LGPLv3 Autocommand notice; its use must be mapped under the
existing unmodified/dynamic-use rule. SoundFile and Soxr also retain real LGPL
notices. Complete bundled-component mapping remains required.

## Limits and next work

This run audits installed package evidence. It does not establish ML imports,
offline inference, watermarking, voice quality, model selection or the
90-minute/270-minute target. No media, voice references, standalone TTS weights
or secrets were attached. Package-bundled assets remained in remote scratch;
only JSON and text notices were saved and downloaded.

The explicit download counter is 3,307,046,810 bytes with a 6 GiB cap. It excludes
pip resolver and uv-managed Python transfers; those had deadline and free-space
checks. Managed Python distribution provenance, system libraries and all
statically linked components are not fully established by this collector. The
API's file-list size fields were not used as final byte evidence; local file
sizes and hashes were checked after transfer.

The next bounded task is to close Q-51's provenance/terms gaps and prepare one
reviewable scope proposal where needed. Do not request a blanket exception for
unreviewed payloads. Then finish offline-loader qualification and the remaining
inference/input gates before new model comparisons. D-94, production model choice,
the main spec and Phase 0 approval are unchanged by these findings.

The private notebook and its text-only saved versions remain a separate remote
copy inventory. Successful scratch cleanup does not claim immediate platform
erasure. No old Q-46 material was deleted.
