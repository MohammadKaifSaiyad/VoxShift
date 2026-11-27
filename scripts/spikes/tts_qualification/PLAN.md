# Phase 0: V3 and Qwen offline qualification preparation

Prepared 2026-11-15 after the single D-95 Nano trial passed. This task prepares
source overlays and model-free checks only. No model execution/download, local
dependency install, remote submission, new exception or production provider.

1. Read and pin the relevant Chatterbox and Qwen source paths at the previously
   audited commits. Retain source hashes and applicable notices. Do not silently
   migrate versions or treat the November 1 report as current policy.
2. Delegate V3's bounded tr/en-only offline tokenizer overlay and test-first
   checks. Preserve the pinned tokenizer's normal tr/en behavior, reject other
   language paths, and fail on altered source or missing local inputs.
3. Delegate Qwen's 12Hz dependency/offline-loader investigation and the smallest
   tested source overlay supported by those exact paths. Identify where the
   real Perth watermark must be applied and verified; no fake runtime provider.
4. Main-agent review of both changes, tests and SPEC compliance; integrate only
   reviewed Phase 0 helpers. Record what is statically proven and what still
   requires an isolated audited environment and actual model runs.
5. Update the handoff and Q-18/Q-50 with concrete remaining gates. Prepare further
   execution scope only when it is reviewable; D-95 does not authorize another
   run or extend the dependency exception to V3/Qwen. No commits in this task.

## Status, 2026-11-15

Steps 1–5 done; the task was resumed by Claude Code after the first agent stopped
at step 2 with tests written and helpers missing. `v3_overlay.py` and
`qwen_overlay.py` were written by bounded subagents against the existing tests
and reviewed by the main agent (generated output diffed against the pinned
sources). `python3 -m unittest discover -s tests/spikes`: 177 tests, OK.
Nothing was installed, downloaded, executed remotely or committed. Remaining
gates are recorded in Q-18 and Q-50; no further run is authorized.

Later the same day, at the owner's request: the Qwen overlay gained a fail-closed
real-Perth wrapper (`qwen_tts/voxshift_watermark.py`, doubles-only tests; receipt
keeps `watermark_integrated: false`), and a V3-only trial proposal was drafted
under Q-52 (`docs/proposals/2026-11-15-v3-offline-trial.*`, unapproved). Suite:
192 tests, OK.

## Q-50 follow-up plan, 2026-11-19

D-98 is complete. Continue Qwen source preparation only; no Qwen runtime build,
model/reference download, install, inference, remote submission or exception.

1. Delegate the bounded loader/watermark corrections in `qwen_overlay.py` and
   model-free tests: wire the pinned snapshot preflight into actual load entry
   points before model/processor loading; preserve 12Hz algorithms and reject
   unsupported snapshots/options. Request real unrounded Perth values explicitly
   and reject malformed/non-finite input. Mark modified Apache source files in
   their own headers and retain upstream notices. Do not grant a new project
   license or claim optional raw upstream APIs are safe experiment entry points.
2. Separately investigate the smallest explicit Qwen dependency candidate set
   using the pinned source and public package metadata. Record exact differences
   from the audited Chatterbox environment, especially Perth's undeclared imports.
   Metadata is preparation, not a resolved/installed audit or runtime approval.
3. Main agent reviews generated source diffs, test-first evidence, dependency
   findings and SPEC compliance. Dry-run source generation and full stdlib spike
   checks; preserve V3/D-98 source identities and results.
4. Document the supported experiment entry points and remaining real-environment,
   watermark/sample-rate, licensing and consent gates in Q-50 and the handoff.
   Prepare a remote proposal only after its full scope can be made concrete.
   No commits or model runs in this source-preparation task.

## Q-50 follow-up status, 2026-11-20

Steps 1–4 are complete for source/metadata preparation. Two bounded agents
handled the source/tests and dependency map; main-agent review inspected the
generated diff and metadata evidence, caught the internal config-path override
and mixed Mac/Linux marker fields, and reviewed their corrections. The source
changes were test-first: 33 targeted tests initially had nine failures and six
missing-helper errors; the later core-config regression also failed before its
fix. Final results: 38 Qwen tests and all 375 stdlib spike tests pass.

Dry generation verified all output hashes/syntax, four modified upstream files,
two new stdlib/watermark helpers and seven byte-identical upstream/license files.
All 208 preserved pinned-source, V3 runner/profile and result-file hashes match
the pre-task inventory. The generator still records runtime and watermark
qualification as false. Generation/tokenizer algorithms are unchanged.

The new README documents supported entry points, raw API/private-state limits,
repeated hashing overhead and stable-file assumptions. The metadata report is
`docs/audits/2026-11-20-qwen-runtime-preparation.md` with a JSON evidence companion:
62 candidate packages, 59 reused artifact identities, two replacements and one
addition. It is not a resolved/installed audit; declared Triton is still missing
and no Qwen omission is approved. Q-50 and the handoff retain those gates.

Next prepare a complete bounded artifact-audit/probe proposal, including final
source identities, runtime/bootstrap candidates and limits. Its approved remote
checks must pass before any separately scoped model download/inference; cloning
also requires an eligible consented reference. No new decision, SPEC change,
runtime build, model execution/download, remote submission or commit occurred.
