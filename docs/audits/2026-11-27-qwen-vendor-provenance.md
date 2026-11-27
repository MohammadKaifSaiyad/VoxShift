# Q-50 vendor-source notice mapping — 2026-11-27

The bounded follow-up mapped the previously flagged MIT/BSD sources and checked
the 204 Python members without a leading notice. It retained 18 complete upstream
license texts. This is additional source evidence, **not changed-wheel clearance,
runtime approval, or a production license report**. Two concrete provenance
questions remain: the original MRA/YOSO kernel grants and the applicability of
several explicitly credited Hub snippets. Apple is reviewed separately.

## Evidence and method

Inputs are the already verified November 23 CPU collection and November 24
supplemental-source receipt. No wheel was downloaded again, installed or imported.
No model, GPU job, package build, executable source or private media was used.
Only public source/license text and repository listings were read.

For Hub 0.36.0 and Transformers 4.57.3, all **196 nonempty** no-leading-header
Python texts read through the GitHub connector matched the wheel member SHA-256
and byte length: **2,376,463 bytes**. The remaining **eight members are empty** in
the authenticated wheel inventory; GitHub returned no source body for them. They
are recorded as empty inventory members, not successful upstream reads. Thus all
204 members are accounted for, without equating a missing header with missing
permission. A marker scan is a review aid, not proof of complete ancestry.

Nine additional Python texts (MRA/YOSO/RWKV model wrappers, Graphormer, both BLIP
files, both Idefics files and MobileBERT) also matched exact wheel bytes. The
existing 25-member non-Python receipt remains unchanged. Machine-readable
evidence, source URLs, file hashes and the bounded disposition list are in the
[companion JSON](2026-11-27-qwen-vendor-provenance.json) and
[`vendor-provenance/`](../../scripts/spikes/kaggle_qwen_probe/out/vendor-provenance/).

## Notices mapped

| Delivered sources | Evidence and retention action |
| --- | --- |
| Graphormer collator and Cython algorithm | Wheel headers say MIT and credit Microsoft. Retain the complete [Microsoft MIT grant at the 2021 license commit](https://github.com/microsoft/Graphormer/blob/dec51598/LICENSE) alongside the delivered notices. |
| Two BLIP text implementations | Delivered BSD-3-Clause declarations credit Salesforce/Hugging Face. Retain [Salesforce's complete 2022 grant](https://github.com/salesforce/BLIP/blob/d664364/LICENSE.txt), including its copyright and disclaimer. |
| Two Idefics perceiver implementations | Both explicitly name Flamingo-PyTorch but carry a Google/Hugging Face/lonePatient copyright block. Preserve that delivered block and additionally retain [Phil Wang's 2022 MIT notice](https://github.com/lucidrains/flamingo-pytorch/blob/27981f3/LICENSE). This addresses a notice-retention mismatch; it is not a finding that every source line's ancestry has been reconstructed. |
| MobileBERT | Its complete MIT text and named copyright holders are already in the exported wheel header. Preserve them. |
| Three RWKV C/CUDA sources | The HF wrapper credits Bo Peng and carries Apache-2.0; the official model documentation points to RWKV-LM. The original repository has a [September 2022 Apache grant](https://github.com/BlinkDL/RWKV-LM/blob/5163323/LICENSE). Retain it with the wrapper's copyright notices. No compiler execution is authorized. |
| `integrations/flex_attention.py` | An introductory docstring explicitly credits torchtune/BSD-3-Clause before a later Apache header, explaining why the leading-header collector missed it. Retain [torchtune's complete BSD grant](https://github.com/meta-pytorch/torchtune/blob/v0.6.1/LICENSE). |
| Four fast DETR-family image processors | Each credits two adapted panopticapi helpers and Alexander Kirillov. Retain [panopticapi's two-clause BSD text](https://github.com/cocodataset/panopticapi/blob/master/license.txt), including its final FreeBSD disclaimer. It is not MIT. |
| Hub filesystem, dataclass alias, hashing compatibility helper, redirect helper and LFS transfer examples | Explicit references map respectively to fsspec BSD-3-Clause, typeshed's Apache/MIT notice file, MLflow Apache-2.0, Requests Apache-2.0 and the Swift transfer agent's Apache-2.0 grant. Exact cited fsspec/typeshed commits are recorded. Preserve the complete retained notices; these references do not add those projects as installed dependencies. |
| Hub JavaScript-derived formatter and generated task types | References identify Hugging Face's JavaScript project, whose [MIT notice](https://github.com/huggingface/huggingface.js/blob/main/LICENSE) is retained. Generated schema/type references are distinguished from the explicit copied formatter. |
| I-JEPA/MetaCLIP helper references | The cited DINO/DINOv2 commits provide Apache-2.0; the cited OpenAI CLIP commit provides MIT. Complete texts are retained, without importing the upstream projects. |

The complete license files are hashed snapshots. URLs using a branch or release
tag are labeled accordingly; a content hash does not turn such a URL into a
historical commit pin. Earlier supplemental license files sometimes have an
extra terminal newline, so this review does not claim identical raw bytes to
those local copies. No original wheel or installed artifact was edited.

## Remaining bounded questions

1. **MRA/YOSO origin grant:** five MRA and eight YOSO C/CUDA members have no local
   license marker. The wheel's Apache license and adjacent HF model wrappers
   identify the University of Wisconsin-Madison/Hugging Face. Official model
   documentation links [MRA](https://github.com/mlpen/mra-attention) and
   [YOSO](https://github.com/mlpen/YOSO). The inspected root listings have no
   license file and GitHub's repository license metadata is null. This does not
   prove no grant exists elsewhere or that HF lacks rights; it also does not
   independently establish the original kernel grant. Retain the HF evidence
   and leave this precise provenance question open. No compilation or import of
   these optional model families was performed.
2. **Hub snippet applicability:** `repository.py` credits a two-line binary
   detector, `_safetensors.py` credits a multiplication idiom, `keras_mixin.py`
   references a recursive flatten helper, and `repocard_data.py` explicitly says
   its recursive removal helper was borrowed. Their linked answers are
   [binary detection](https://stackoverflow.com/a/7392391),
   [multiplication](https://stackoverflow.com/a/13840436),
   [flattening](https://stackoverflow.com/a/6027615), and
   [removing None](https://stackoverflow.com/a/20558778). Stack Overflow publishes
   [revision-dependent CC-BY-SA terms](https://stackoverflow.com/help/licensing).
   The record does not establish an additional permissive grant, exact copied
   revision or whether each small expression is copyrightable. The recursive
   helpers should not be dismissed as merely the same one-line idiom.
   `utils/sha.py` also credits a [Git object-hash gist](https://gist.github.com/msabramo/763200)
   with no displayed license; its protocol-format logic is identified precisely.
   These are targeted uncertainties, **not a finding that all of Hub is CC-BY-SA
   or that an infringement occurred**. A new owner exception alone cannot supply
   missing third-party rights.

Other marker hits are model-card license fields, internal HF reuse, generated
specification links, issue references or algorithm/API explanations. For example,
`_commit_api.py` cites an `isinstance`/binary-mode explanation and the download
helper cites an `umask` thread-safety discussion; a citation alone does not prove
incorporation of licensed expression. The retained per-file references make these
distinctions reviewable. This bounded review does not recursively audit every
project mentioned in a comment.

Keep `changed_artifact_review.complete`, runtime and production clearance false
until main-agent review resolves the applicable questions and records the notice
bundle in the future profile. The separate Qwen-specific GCC/Triton decision and
installed-environment audit are still required; this document grants neither.

## Checks

Verified all 204 inventory identities, all nine additional source identities,
the 18 retained license file lengths/hashes and the existing 25-source receipt's
member identities. JSON parses and `git diff --check` passed. No application or
model test is claimed for this documentation/evidence-only subtask.
