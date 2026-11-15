# Phase 0: audit the remote TTS environment after D-94

Owner approved the concrete Q-49 exception on 2026-11-03. D-94 is recorded before
the SPEC amendment. This throwaway experiment builds the existing Chatterbox
environment in private Kaggle scratch, without standalone TTS weights, media,
references, secrets or inference. Package-bundled assets (including Perth) stay
in remote scratch. The Mac runs stdlib source/tests and submission/result checks.

Status on 2026-11-06: version 2 collection and local evidence checks passed.
Version 1's missing host driver library path was fixed with a failing regression
first. All 95 spike tests pass. The completed run found additional bundled
components/provenance gaps, now Q-51; runtime clearance and new inference remain
pending. Read `docs/audits/2026-11-06-tts-environment.md` before another run.

1. Synchronize the approved policy, questions and both agent handoffs. No new
   exception, production model choice or Phase 0 completion is implied.
2. Test-first: implement a stdlib metadata/RECORD/notice collector which reads
   an explicitly named isolated environment without importing installed ML.
   Record every distribution, native file hashes, retained license text and
   source/metadata identity. Flag unknown or restricted declarations for review;
   never equate substring classification with license clearance.
3. Test-first: implement a bounded Kaggle-only launcher using the sixteen
   explicit pins and Chatterbox source commit from the completed Nano spikes.
   Create isolated Python 3.11 scratch, suppress installation logs, preserve
   installation provenance and verify original artifact SHA256s. Match all
   D-94 NVIDIA/NumPy artifacts to their exact approved hashes. Install Chatterbox
   with `--no-deps`; reject excluded distributions. No model or ML import.
4. A private NVIDIA session (one visible T4, 1,200-second limit) records device,
   setup and audit time; this is package evidence, not an inference benchmark.
   Require 12 GiB free scratch and no input sources. Explicit artifact downloads
   have a 6 GiB cap; pip resolution and uv-managed Python transfer bytes are not
   counted by that cap. They remain bounded by the session deadline and scratch
   free-space checks. Record this limitation rather than claiming a total network
   byte bound. Reserve cleanup time inside Kaggle's 1,200-second limit.
   Only text/JSON audit outputs under a dedicated `/kaggle/working` directory
   may be saved. Remove scratch/cache/environment before exit, including failure.
5. Main-agent review of both implementations, red/green tests and spec compliance
   precedes submission. Recheck live quota and existing runs, verify notebook
   privacy/input lists and submitted source identity, fetch only small audit
   outputs, and independently validate records/notices/artifacts. Record gaps
   and actual findings; an audit completion does not mean all licenses pass.

Delegation: policy/docs, collector/tests, and launcher/tests are separate bounded
tasks. Subagents make no commits and escalate new artifact/license/dependency
exceptions. Main agent owns packaging, remote submission, returned-evidence review
and the final handoff. No production provider code is introduced.
