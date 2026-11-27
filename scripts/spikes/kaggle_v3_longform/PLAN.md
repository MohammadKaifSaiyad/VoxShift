# D-98: sustained V3 timing on one T4

Resumed from Claude Code on 2026-11-18. D-98 already approves exactly one run
of `docs/proposals/2026-11-16-v3-longform-timing.*`. The owner has listened to
and accepted the earlier D-97 samples informally. Preserve that evidence.

1. Review the unfinished worker, coordinator and packager against the passing
   D-97 versions. Delegate bounded worker and runner/package work; no subagent
   commits or remote submissions. Fix behavior test-first with model-free tests.
2. Main agent reviews the complete changes, checks the approved profile and
   reused identities, runs the spike checks and packages once into a fresh
   submission directory. No local dependency install or model execution.
3. Reconcile notebook identity and live quota. If no D-98 run exists and all
   checks pass, submit the single private `voxshift-v3-longform` run with one
   visible T4, 1,200-second session and the unchanged download/output limits.
   Pull back source/privacy metadata and record identity and queue observations.
4. Follow to terminal status; fetch bounded evidence only. Independently verify
   profile/source/model/runtime identities, audit notices and overlay difference,
   guards, per-line/aggregate metrics, returned WAVs and cleanup. Record transfer
   timing separately. A 700-second generation-wall deadline yields a partial
   result; it never authorizes an extension or resubmission.
5. Record findings, limitations and remaining Phase 0 work in the audit report,
   spike log, decisions/status and handoffs. No production selection, cloning,
   Qwen execution or Phase 0 completion is implied.

## Status, November 19

Steps 1–5 complete. Main review and 364 stdlib checks passed (96 long-form).
Exactly one private version-1 run was submitted November 18, completed and
independently verified November 19. All eighty lines completed: 183.6 s audio,
197.676 s generation, RTF 1.0767, stable 3.139 GiB peak CUDA allocation. The
548.717-second runner and returned artifacts passed verification. Queue/launch
wait and next-day retrieval delay are recorded separately. The full report is
`docs/audits/2026-11-19-d98-v3-longform.md`; hash/status/transfer receipts are
under `out/`. The single D-98 approval is consumed. Seven samples await listening;
formal quality, cloning, production selection and Phase 0 completion remain open.
