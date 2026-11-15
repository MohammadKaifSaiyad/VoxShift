# Q-49 runtime terms review — 2026-11-02

**2026-11-06 follow-up:** the [private environment collection](2026-11-06-tts-environment.md)
verified all 14 original artifact hashes and matched all 17 notice hashes below.
Additional bundled components and provenance gaps remain under Q-51. This
historical range-read report and its original verification flags are retained.

**2026-11-03 resolution:** the owner approved the narrow exception as D-94, now
applied to SPEC §4.4. Q-49's policy question is closed. Full artifact and installed
environment verification remains required; the [bounded environment audit](../../scripts/spikes/kaggle_env_audit/PLAN.md)
is the next authorized work. The dated research below is preserved.

**Recommendation on 2026-11-02:** approve the narrow remote-execution policy amendment in
[the Q-49 proposal](../proposals/2026-11-02-runtime-license-policy.md). The inspected
terms support conditional installation/use of the required NVIDIA components,
and NumPy's Linux wheel explicitly identifies the GCC runtime exception. This is
enough to present a concrete policy choice; it is not a completed environment
audit or redistribution clearance. Q-49 was open at the time of this review and
was resolved by D-94 on 2026-11-03.

## Scope and evidence

The plan for this slice was to map all NVIDIA requirements of the existing
PyTorch pin, check the actual artifact notices against vendor documentation,
review the GCC exception separately, and prepare an exact policy amendment.
Bounded NVIDIA/GCC research tasks were delegated under the Phase 0 workflow.
The main agent read the artifact notices, checked the evidence, and reviewed the
proposal. No packages were installed or imported; no model, binary payload or
private input was downloaded and no Kaggle session was launched.

[Machine-readable evidence](2026-11-02-runtime-license-evidence.json) covers all
13 NVIDIA package pins in `torch==2.6.0`'s Linux x86_64 requirements plus the
NumPy 1.26.4 CPython 3.11/Linux x86_64 wheel. Public PyPI release JSON identifies
each exact wheel, its size and publisher checksum. Bounded HTTP range reads
retrieved ZIP directories/headers and license entries only: **287,248 bytes**
from the fourteen wheel URLs, yielding **17 license-text entries**. ZIP CRC checks
passed and license-entry SHA256s were computed. Identical CUDA notices are
recorded per artifact rather than inferred from a shared package prefix.

**The full wheel hashes remain unverified.** They are upstream checksums, not
measurements of installed packages. The retrieved license text is stronger
evidence than a classifier, but does not identify every installed native library
or prove which artifacts a previous Kaggle resolver chose. Actual environment
export, full hash verification and the remaining transitive audit come next.

## NVIDIA artifact map

All pins below have a `py3-none-manylinux2014_x86_64` wheel in the evidence file.
All thirteen release-level metadata records say proprietary; NCCL's delivered
notice is a material exception to that summary, discussed below.

| PyPI package | Exact version | Delivered notice group |
| --- | --- | --- |
| `nvidia-cuda-nvrtc-cu12` | 12.4.127 | CUDA SDK |
| `nvidia-cuda-runtime-cu12` | 12.4.127 | CUDA SDK |
| `nvidia-cuda-cupti-cu12` | 12.4.127 | CUDA SDK |
| `nvidia-cudnn-cu12` | 9.1.0.70 | cuDNN SDK and supplement |
| `nvidia-cublas-cu12` | 12.4.5.8 | CUDA SDK |
| `nvidia-cufft-cu12` | 11.2.1.3 | CUDA SDK |
| `nvidia-curand-cu12` | 10.3.5.147 | CUDA SDK |
| `nvidia-cusolver-cu12` | 11.6.1.9 | CUDA SDK |
| `nvidia-cusparse-cu12` | 12.3.1.170 | CUDA SDK |
| `nvidia-cusparselt-cu12` | 0.6.2 | cuSPARSELt SDK and supplement |
| `nvidia-nccl-cu12` | 2.21.5 | BSD-style notice; metadata/archive discrepancy |
| `nvidia-nvtx-cu12` | 12.4.127 | CUDA SDK |
| `nvidia-nvjitlink-cu12` | 12.4.127 | CUDA SDK |

The ten ordinary CUDA component pins match the official
[CUDA 12.4 Update 1 version table](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-component-versions).
Their delivered 59,262-byte notices all have SHA256
`ad6f5853fba0ca0d159d0f58d49ae49830c2f8c93f7a92648b9ce90adb4c6ccd`.
The text grants conditional installation/use, limits the CUDA supplement to
NVIDIA-GPU systems, preserves notices and treats redistribution separately.
The [archived web EULA](https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html)
is useful context, not a byte-identical substitute for the delivered text.

**cuDNN:** the exact wheel contains an 18,174-byte agreement/supplement, SHA256
`49cf79bdb35734b52fe6203013b3bd759f81e998cd32aa2c65c51db9a88c61d2`.
Both parts are dated January 28, 2020. The
[9.1.0 web agreement](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.1.0/reference/eula.html)
instead dates both parts February 22, 2022, and its redistribution list differs.
Both have conditional installation/use grants and NVIDIA-GPU scope. The proposal
preserves applicable terms and excludes redistribution; it does not claim the
web version is the wheel receipt or decide which text supersedes the other.

**cuSPARSELt:** the exact wheel's `cusparselt/LICENSE.txt` carries the October 12,
2020 agreement and supplement, granting conditional installation/use on NVIDIA
systems. The [official 0.6.2 manifest](https://developer.download.nvidia.com/compute/cusparselt/redist/redistrib_0.6.2.json)
maps that release to internal version 0.6.2.3 but links an unversioned license.
Use the extracted wheel notice/hash from the evidence file rather than assuming
the [current web license](https://docs.nvidia.com/cuda/cusparselt/license.html)
is immutable. Distribution has separate conditions.

**NCCL:** the wheel's 1,735-byte notice has SHA256
`f769fa2d363213f599366da46e2a8d650c86eaae845aec4d44b2f5fd01d4ec59`
and contains BSD-3-Clause-style source/binary use terms. PyPI labels it proprietary,
and the [2.21.5 archive publishes a binary SLA](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2215/sla/index.html)
with a supplement, renewable one-year term, audit provisions and distribution
conditions. Record all three; do not decide the binary's obligations from the
[source LICENSE alone](https://github.com/NVIDIA/nccl/blob/v2.21.5-1/LICENSE.txt).
For the proposed private trial, retain the delivered notice and comply with
applicable binary-SLA conditions as well. Both inspected grants permit conditional
use, so this discrepancy need not prevent that conservative execution proposal.
Redistribution and an unqualified single-SPDX clearance remain unresolved.

No inspected use grant introduces a mandatory license charge for this proposed
trial. This is not a promise about future versions, support subscriptions or
compute availability. A vendor container can have different terms; the proposal
does not introduce NGC images or grant redistribution rights. The Kaggle-managed
GPU driver remains an external prerequisite recorded by version; VoxShift does
not install, modify or redistribute it through this exception.

## NumPy's actual Linux wheel

Wheel: `numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`,
18,252,005 bytes. Its publisher SHA256 is
`666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5`.
The extracted `.dist-info/LICENSE.txt` is 47,721 bytes, with computed SHA256
`1107b0c831e918d4f1dbc28a33190c77215ef278d4a4c4009572088770d4334a`.
Three additional license entries are also recorded. The generic release-level
PyPI license field contains macOS paths and is not this Linux inventory.

| Bundled component named by the Linux notice | Declared terms | Policy treatment proposed |
| --- | --- | --- |
| OpenBLAS | BSD-3-Clause | Existing permissive policy; retain notices |
| LAPACK inside OpenBLAS | BSD-3-Clause-Attribution | Existing permissive policy; retain notices |
| `numpy.libs/libgfortran*.so` | Publisher shorthand GPL-3.0-with-GCC-exception; text gives GPLv3-or-later plus exception 3.1 | Narrow `GPL-3.0-or-later WITH GCC-exception-3.1` allowance |
| `numpy.libs/libquadmath*.so` | LGPL-2.1-or-later | Existing unmodified, dynamically used LGPL rule; not the GCC exception |

The [pinned NumPy Linux notice](https://github.com/numpy/numpy/blob/9815c16f449e12915ef35a8255329ba26dacd5c0/tools/wheels/LICENSE_linux.txt)
and [wheel-build script](https://github.com/numpy/numpy/blob/9815c16f449e12915ef35a8255329ba26dacd5c0/tools/wheels/cibw_before_build.sh)
support this interpretation. The exception's
[official conditions](https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html)
apply to runtime files bearing the copyright holder's exception notice and
qualifying combinations with independent modules/eligible compilation. It does
not relicense arbitrary GPL dependencies or waive notice/source obligations when
conveying libraries. `pykakasi` remains excluded. A direct upstream installation
for private execution is distinct from distributing a VoxShift binary bundle;
do not generalize that every transfer to a hosting service is non-conveying.

## Decision and remaining checks

The [approved proposal](../proposals/2026-11-02-runtime-license-policy.md) contains
the exact wording applied to SPEC §4.4 under D-94 on 2026-11-03. The decision settles
policy eligibility, allowing the next environment build/audit under these terms.
It does not certify the full TTS runtime, adopt Nano, settle Q-50, change the
270-minute target or complete Phase 0.

A bounded private remote environment audit must now record full
resolved packages, original wheel/source hashes, installed `RECORD`/native
library identities and retained notices; verify excluded packages are absent;
and qualify the selected inference path offline. Start with the existing pinned
TTS environment and synthetic input scope. Do not export runtime wheels or native
binaries in saved notebook outputs. Preserve runtime/source evidence in the
small non-dialogue audit report. Models and quality benchmarks follow their
remaining gates.

Verification: all 13 NVIDIA pins match the saved torch requirement declaration;
all 14 wheel URLs/publisher hashes match fetched release metadata; all 17 notice
byte counts and SHA256s were independently recomputed from the extracted text.
The evidence JSON, proposal links and handoff updates were reviewed. No full
wheel hash or installed-environment claim is made.
