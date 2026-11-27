# Q-50: bounded Qwen environment audit/probe preparation

Prepared 2026-11-21. Phase 0 only. Preserve the completed Nano/V3 experiments and
the reviewed Qwen overlay. This task prepares concrete artifacts, source and
model-free checks; it does not approve a remote runtime or change SPEC.

1. Delegate the exact candidate runtime/bootstrap/profile and proposed limits,
   using the November 20 metadata map and existing audited evidence. Distinguish
   artifact inspection from executing changed packages; identify any review gate
   that must stop before installation/import. No inferred license clearance.
2. Delegate a small import/CUDA probe and its test-first local checks. Scope:
   exact 12Hz source imports and FP16 eager/SDPA operations only; no Qwen weights,
   reference media, synthesis or Perth model construction. Enforce offline and
   compiler/Triton guards; fixed diagnostic output only. No remote execution.
3. Main agent reviews both against SPEC §4.4, existing decisions and the actual
   source. Prepare the coordinator/package and meaningful test-first checks,
   or an explicit earlier static-artifact stage if changed-wheel review cannot
   safely be automated before import. Reuse only applicable verified mechanisms.
4. Finish the exact proposal, source identities, aggregate budgets, ordered
   checks, output/cleanup contract and model-free dry packaging. Run appropriate
   checks and review the complete diff. Request only the concrete owner decision
   still needed under SPEC §4.4; do not ask for approval while preparation remains.

No model download/execution, runtime install, remote submission, production code,
new policy decision or commit in this preparation task. No cloning input is
needed for this environment-only stage. Any inference scope remains separate.

## Preparation outcome, 2026-11-23

Steps 1–4 complete for preparation. Three bounded agents supplied the profile,
ZIP inspector and future probe; the main agent reviewed their source/tests and
SPEC boundary and wrote/tested the static coordinator and packager. Full changed
wheel contents/notices are still unavailable, so the immediate stage is a CPU
data-only collection. No GCC/Triton runtime exception is requested for it; future
installation/import remains a separate disabled annex requiring owner decision.

Test-first checks covered malformed/unsafe ZIPs and RECORDs, guards and duplicate
package identities, artifact/scope changes, private CPU packaging, bounded saved
outputs, scratch ownership/cleanup, stale reviewed source hashes and rejected
redirects. All 429 stdlib spike tests pass, including 54 new preparation checks.
Syntax, profile/source/evidence hashes, byte sums and dry packaging were checked.
No target-package import, installation, wheel/model download, remote submission,
policy decision, SPEC change or commit occurred.

The prepared source/profile is in `docs/proposals/2026-11-21-qwen-environment-probe.*`.
See this directory's README for the exact run boundary and local checks. Static
execution authorization and all future runtime approvals remain false. Next:
record authorization for the exact one-off CPU collection, reconcile the private
notebook and collect/review the three wheels. Then complete the future environment
coordinator/audit and the concrete runtime-exception decision before any import.

## CPU collection continuation, 2026-11-23

The owner said "contine" after the handoff identified collection and review of
the three pinned wheels as the next step. This authorizes that prepared CPU-only
operation; it does not approve any future runtime exception. Record the static
authorization, preserve a source receipt, reconcile the notebook identity and
submit once with the 600-second platform cap. Follow it to terminal status,
verify bounded returned files and review their contents/notices. A delegated
read-only preflight and main-agent review precede submission. Record failures
without retrying or broadening the scope. No commit or production code.

The delegated local verifier adds eight test-first checks and was reviewed by
the main agent. All 437 stdlib spike tests pass. Its scope is returned evidence
integrity; it does not grant license clearance or independently replay the
archive bytes removed on Kaggle. The submitted collector source remains unchanged.

## Collection outcome, 2026-11-24

Version 1 completed November 23. Retrieval resumed and finished November 24;
all 2,263 files, 3,002,550 bytes, three archive identities and notice hashes pass
local verification. The collector took 2.406 seconds. API/transfer failures and
the overnight approval-service usage interruption are recorded separately from
compute time. No second submission occurred; the one static authorization is
consumed. Main review identified mixed Apache/MIT/BSD notices and Apple's
original-license references, and matched 25 supplementary public source texts
to their wheel member hashes. Exact original/vendor notice mapping remains open.
See `docs/audits/2026-11-24-qwen-static-wheels.md`; future runtime flags stay false.

## Environment preparation continuation, 2026-11-24

1. Delegate bounded Apple original-notice and vendor-source provenance reviews.
   Use official, version/byte-bound evidence where available; distinguish
   absent notices from conflicting terms. Retain findings without granting new
   policy exceptions or treating unrelated upstream dependencies as installed.
2. Delegate a test-first environment-only coordinator adapted from reviewed
   isolation/download/bootstrap mechanisms. Main agent owns the installed audit
   contract and future packaging/profile. No model/inference stage, source build,
   local runtime import/install, remote submission or repeat static collection.
3. Main agent reviews source, returned evidence and terms mapping; reconcile
   changed-wheel/native/notice baselines into a new future-only draft profile.
   Preserve the submitted November 21 profile and all run1 results unchanged.
4. Finish checks, bounded packaging, concrete proposal and handoff. Runtime
   execution stays disabled while notice review, source preparation or the
   required Qwen-specific owner decision is missing. Ask for only an actual
   remaining decision after its implementation/scope is reviewable. No commits.

## Environment preparation outcome, 2026-11-27

Steps 1–4 are complete for preparation. Codex delivered the Apple and vendor
reviews and the runner/contract/packager, but was interrupted before writing the
future profile and the vendor companion JSON. Claude Code committed that work as
found, wrote both missing files, re-verified the notice evidence and reviewed the
coordinator's approval gate, install, audit, probe-validation and cleanup paths.
The draft `docs/proposals/2026-11-27-qwen-environment-only-trial.*` keeps the
November 21 candidate identity and stays non-executable; the November 21 profile
and run1 results are unchanged. All 474 stdlib spike tests pass; dry packaging
and the bundle's bound-input replay succeed. No remote run. Next: the owner's
Qwen-specific decision. Claude Code committed the work on the local
`phase-0-tts-qualification` branch (`c4ab86b`, `a97bdb1`); nothing is pushed.

## D-99 run 1, 2026-11-27

Submitted once; failed after 149.98 s on `verify_installed_tree`, which rejected
numpy 1.26.4's wheel-shipped, RECORD-verified `.pyc`. Download, offline install
and installed audit passed; no import. The runner now accepts only recorded,
verified bytecode and exports fixed failure codes; the profile pins it and is
unapproved again. Report: `docs/audits/2026-11-27-d99-qwen-environment-run1.md`.

## D-100 run 2, 2026-11-27

Install, installed audit, installed-tree scan (22,534 files) and dependency check
passed; the import probe exited 1 after 13.2 s. The guard raised `ProbeError` on
Transformers 4.57.3's optional `from kernels import` (inside `except ImportError`).
Excluded packages are now absent (`ModuleNotFoundError`, counted), and failed
probes return their fixed code. Report: `docs/audits/2026-11-27-d100-qwen-environment-run2.md`.

## D-101 run 3, 2026-11-27

Environment passed again. The returned probe report shows the `kernels` fix
working (`excluded_absence_checks: 1`) and one denied guarded call
(`compiler_execution_attempt`), entry and caller not recorded. The guard now
records both in bounded fixed-format diagnostics. Report:
`docs/audits/2026-11-27-d101-qwen-environment-run3.md`.

## D-102 run 4 (diagnostic), 2026-11-27

Named the denied call: `subprocess.Popen('lscpu')` from NumPy 1.26.4's
`numpy.testing._private.utils.check_support_sve`, run at import; NumPy catches
`OSError`. About 16.5 min queued. Proposed guard change (answer `lscpu` as not
found, collect all other denials) awaits an owner decision. Report:
`docs/audits/2026-11-27-d102-qwen-environment-run4.md`.

## D-103 run 5, 2026-11-27: passed

Environment, imports under all guards and FP16 CUDA checks passed; zero denied
calls; NumPy's `lscpu` check answered as absent. Verified locally with the
submitted validators (`out/env-run5-verification.json`). Report:
`docs/audits/2026-11-27-d103-qwen-environment-passed.md`. Approval consumed.
