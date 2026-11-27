# Q-50 CPU wheel collection — verified, notice follow-up remains

Run November 23, 2026; retrieval and main-agent review completed November 24.
**The static collection passed. Package/runtime clearance remains open.**
The owner's continuation authorized the already prepared CPU-only operation,
not a runtime-policy exception. Private Kaggle notebook
[`mohammadkaifsaiyad/voxshift-qwen-wheel-audit`](https://www.kaggle.com/code/mohammadkaifsaiyad/voxshift-qwen-wheel-audit)
ran version 1 once; that single authorization is consumed. No resubmission,
candidate package installation/import, model execution or voice input occurred.

## Verified evidence

The submitted source hash is
`00b8de5c75f453ffe58cd4c5f5e7895a5b2d18f670a03b9f6e9cfa067dd82f0e`;
the immutable profile hash is
`ab7be70fe439c429fa9eefd3204f40a4765ce806dac096560b0b76abb2b70ae0`.
Saved source, private visibility, CPU-only settings, empty attached inputs and
current version 1 matched before and after transfer. The platform timeout was
requested as 600 seconds through the API; its metadata endpoint does not expose
a timeout readback. The launcher independently bounds its child and cleanup.

| Wheel | Archive bytes | Inventoried members | Python notice headers | Python files without an exported leading notice |
| --- | ---: | ---: | ---: | ---: |
| Transformers 4.57.3 | 11,993,463 | 2,246 | 2,105 | 109 |
| Accelerate 1.12.0 | 380,935 | 90 | 84 | 0 |
| Hugging Face Hub 0.36.0 | 566,094 | 170 | 66 | 95 |
| **Total** | **12,940,492** | **2,506** | **2,255** | **204** |

The collector verified each complete archive hash/size, pinned METADATA and
every file's RECORD identity. It returned **2,263 JSON/text files, 3,002,550
bytes**, including three complete delivered LICENSE texts and 2,255 leading
Python notice excerpts (1,628,968 notice bytes). The local verifier checked the
exact file/directory set, every exported hash/size, report consistency, source
and profile bindings, budgets, success state and both scratch-cleanup receipts.
No binary, model or full package tree was returned. Console entry points and
Hub's fsspec plugin declaration were recorded without execution.

Evidence under `scripts/spikes/kaggle_qwen_probe/out/`:

- `run1-source-receipt.json`, `run1-submission.json`, `run1-remote-identity.json`:
  intended and observed run identity.
- `run1/voxshift-qwen-wheel-audit/`: original returned reports and notices.
- `run1-verification.json`: complete local hash inventory and verification.
- `run1-notice-review.json`: main-agent findings and remaining provenance work.
- `supplemental-source-notices/`: separately acquired public text evidence.

The reviewed collector's archive/RECORD checks and scratch removal are remote
assertions bound to the saved source. Deleted wheel bytes were not replayed on
the Mac. Scratch cleanup does not establish immediate erasure from platform
retention or backups. The saved notebook and its text evidence remain remote.

## Notice findings

All three delivered full LICENSE texts are Apache-2.0. Accelerate's 84 and Hub's
66 exported Python headers also declare Apache-2.0. Transformers' Python
excerpts include 2,098 Apache declarations, four MIT declarations, two
BSD-3-Clause declarations and one copyright-only header. Its three MobileViT
family files also link to Apple's original CVNets license; they must not be
described as Apache-only without addressing that reference.

The MIT files are Graphormer's collator, the two Idefics perceivers and
MobileBERT. The two BLIP text-model files declare BSD-3-Clause. Original copyright
and attribution text is retained. Supplemental official
[Graphormer MIT](https://github.com/microsoft/Graphormer/blob/main/LICENSE),
[BLIP BSD](https://github.com/salesforce/BLIP/blob/main/LICENSE.txt) and
[Flamingo MIT](https://github.com/lucidrains/flamingo-pytorch/blob/main/LICENSE)
texts were retained with content hashes. These current-branch snapshots support
notice review; they are not historical derivation proofs.

The Apple reference redirects to
[`apple-aiml-research/ml-cvnets`](https://github.com/apple-aiml-research/ml-cvnets/blob/main/LICENSE).
Its custom text permits use, reproduction, modification and redistribution
subject to its stated conditions, with notice, endorsement and patent-right
provisions, and points to an ACKNOWLEDGEMENTS file for separate components.
Both texts are retained. **The exact application of these original notices to
the three packaged derivatives still needs mapping.** This finding is not a
claim that Qwen imports CVNets, that all of CVNets' dependencies are installed,
or that a new owner exception is necessarily required. Do not grant blanket
clearance from the wheel's Apache classifier.

The initial collector exports leading Python comments only. To address its
non-Python gap, 25 small C/CUDA/Cython source files (234,457 bytes) were read as
public text from the official Transformers `v4.57.3` tag. Every complete text
hash matched its wheel-inventory member. Eight DETA files have Apache notices;
Graphormer's Cython file has an MIT notice; 16 MRA/RWKV/YOSO files have no in-file
license markers. Only notice excerpts and identities were retained, with no
execution. See the supplemental receipt for exact paths, URLs and hashes.

The 204 Python files without exported leading notices remain inventoried. A
missing individual header does not itself establish a license violation.
However, leading-comment inspection cannot establish the absence of notices
later in a file or in docstrings. Finish the original/vendor notice mapping
before changing the future runtime's `changed_artifact_review.complete` flag.

## Timing and platform observations

The collector took **2.406 seconds**. Platform logs recorded the launcher's
successful cleanup message at about 3.93 seconds, followed by Kaggle's notebook
conversion. These are CPU data-inspection timings, not TTS or T4 performance.
GPU and TPU were disabled; machine shape was `None`. The recorded host image is
`gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66`.
Exact host CPU/RAM and interpreter version were not collected. Host-generated
logs reference Python 3.13, which is not the proposed isolated Python 3.11 runtime.

Submission started `2026-11-23T11:46:30.523824Z`; COMPLETE was first observed
about 43.42 seconds later. Queue and setup were not separately bracketed.
The successful final transfer attempt took 196.563 seconds and finished at
`2026-11-24T06:56:48.426020Z`. Submission-to-local-retrieval was **19h10m17.902s**,
including unsuccessful listing/transfer attempts and an inactive overnight
handoff after automatic approval review hit a usage limit. It must not be
presented as compute time or silently excluded from workflow timing.

Retrieval exposed tooling issues: explicit `version_label=1` returned 404;
the file-size endpoint returned basenames while output URLs retained directories;
repeated listing hit 429; a 1,000-item page request returned 400; one transfer
timed out and cached links later expired. The successful path used paced
100-item listing, cached links and four persistent connections, resuming only
missing files. Local integrity checks are authoritative for saved sizes/hashes.
The metadata endpoint's `lastRunTime` also predates submission and is not used
for timing. No issue caused a second notebook submission.

## Remaining boundary

The static collection and initial notice review are complete. Open work is the
specific original/vendor notice mapping, a complete reviewed environment
coordinator and installed audit path, and a fresh scoped Qwen decision for the
four GCC components and omitted Triton. All future runtime approval flags remain
false. No production selection, model/offline loading, watermark, cloning,
Q-19 performance or Phase 0 acceptance is established.

All **437 stdlib spike tests** passed, including eight test-first returned-result
checks. Main-agent review covered the verifier, receipt integrity, notice
classification and exceptions. SPEC and policy decisions were unchanged.
