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
