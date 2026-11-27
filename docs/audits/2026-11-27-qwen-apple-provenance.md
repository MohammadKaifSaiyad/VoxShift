# Q-50: Apple MobileViT original notices

Reviewed November 27, 2026. This is a source-only supplement to the
[three-wheel collection](2026-11-24-qwen-static-wheels.md), not execution approval
or production clearance. The accompanying JSON records file identities and
retained notices. No package was installed or imported, and no model was fetched.

## Exact files and history

All three complete source texts at Transformers commit
`47b0e478f324b54f177ea7998a0791870fdd0324` match their Transformers 4.57.3 wheel
members by byte count and SHA-256. Their exported leading notices also match the
authenticated collection. Each retains Apple/Hugging Face copyright, an Apache-2.0
header and the original Apple CVNets license URL.

| Wheel member under `transformers/models/` | Bytes | Introduction |
| --- | ---: | --- |
| `mobilevit/modeling_mobilevit.py` | 36,742 | [June 29, 2022, `fbc7598`](https://github.com/huggingface/transformers/commit/fbc7598babd06a49797db7142016f0029cdc41b2) |
| `mobilevit/modeling_tf_mobilevit.py` | 54,753 | [September 1, 2022, `954e18a`](https://github.com/huggingface/transformers/commit/954e18ab9713da83e1484f78a6f6e178b0d9fe2a) |
| `mobilevitv2/modeling_mobilevitv2.py` | 34,491 | [June 2, 2023, `07c5441`](https://github.com/huggingface/transformers/commit/07c54413ac24f891fc37920f6c61ad8b7b035dc3) |

The source receipt from November 26 includes the corresponding introduction-file
headers; these already carried the Apple link. A fresh November 27 read verifies
the complete release-file identities again, including Git blob identities.

GitHub's `LICENSE` path history returned three commits, with no next-page link:
the [2021 initial text](https://github.com/apple-aiml-research/ml-cvnets/blob/d38a116fe134a8cd5db18670764fdaafd39a5d4f/LICENSE),
the [May 2022 text](https://github.com/apple-aiml-research/ml-cvnets/blob/5f5dbc74e3fff47b07cf6b1c4c06941423bc08bc/LICENSE),
and the [July 2023 text](https://github.com/apple-aiml-research/ml-cvnets/blob/0c0f79822f0ae6670319b5befccb7be24adca16e/LICENSE).
Their grant and conditions are identical after normalizing only the copyright
year and trailing newline. The 2022 text is the observed original-license version
in effect before all three port introductions. This establishes a stable terms
mapping; it does not establish the precise CVNets source revision copied into
each port. The earlier unpinned November 24 license snapshot agrees with the
2023 text apart from trailing newlines.

## Original-license treatment

Apple's text grants use, reproduction, modification and redistribution under its
copyrights; it contains no commercial-use prohibition. It requires notice
retention for redistribution of the entire unmodified Apple software, limits
endorsement using Apple's identity, disclaims warranties/liability, and provides
no implied patent license. It also points to separately licensed subcomponents.
This is a custom permissive copyright grant, not evidence of a noncommercial
restriction. Retain its complete text alongside the delivered Apache notices;
do not treat the latter as replacing Apple's original terms. No new exception is
established merely by the custom wording. SPEC §4.4 allows permissive runtime
packages; main-agent review of the complete candidate remains required.
[Pinned Apple terms](https://github.com/apple-aiml-research/ml-cvnets/blob/5f5dbc74e3fff47b07cf6b1c4c06941423bc08bc/LICENSE).

The matching 2022 [ACKNOWLEDGEMENTS](https://github.com/apple-aiml-research/ml-cvnets/blob/5f5dbc74e3fff47b07cf6b1c4c06941423bc08bc/ACKNOWLEDGEMENTS)
is retained for context. Its seven named sections describe portions used by the
CVNets repository. They are not proof that all those projects, or every dependency
listed by current CVNets, are copied into these three Hugging Face files or
installed in the Qwen candidate. No CVNets import was found in the three inspected
files. This review follows their explicit original-license and helper references;
it does not claim a complete line-by-line ancestry audit.

## TensorFlow helper attribution

Each file's `make_divisible` docstring explicitly attributes the helper to
TensorFlow Models. The [referenced original source](https://github.com/tensorflow/models/blob/9f901e086a9e9b5f5f26a0e2ad0e3891e7871890/research/slim/nets/mobilenet/mobilenet.py)
carries `Copyright 2018 The TensorFlow Authors. All Rights Reserved.` and an
Apache-2.0 header. Its full source hash matches the separate later pinned source
read in the November 26 receipt. The attribution URL is present in all three
wheel files, but that TensorFlow copyright line is absent from their complete
text. Retain the original helper header and complete
[TensorFlow Models Apache license](https://github.com/tensorflow/models/blob/9f901e086a9e9b5f5f26a0e2ad0e3891e7871890/LICENSE)
in the supplementary notice bundle. This is a targeted notice-retention action,
not a finding that the whole Transformers wheel violates a license.

## Outcome and remaining action

The three Apple references and their explicit TensorFlow helper attribution are
mapped to pinned official text. Complete notices are saved under
`scripts/spikes/kaggle_qwen_probe/out/apple-provenance/`; the JSON distinguishes
notices intended for the future bundle from historical comparison evidence.
The main agent must incorporate and verify the selected notices with the complete
candidate audit. Other vendor findings, the installed-environment audit and the
Qwen-specific runtime decision remain outside this review. No policy change,
runtime clearance, binary redistribution or remote trial is approved here.

Checks: all three release files and collected headers match; retained license
texts match their Git blob SHA-1 identities; SHA-256/size inventory and
year/newline-only comparisons pass. Existing submitted profile and result files
were read, not changed.
