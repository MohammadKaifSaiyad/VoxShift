# D-95 bounded eager Nano trial

Owner approval recorded 2026-11-10 before the SPEC §4.4 amendment. Execute the
exact proposal/profile in `docs/proposals/2026-11-07-eager-tts-trial.*` once.
No production code, local ML, binary export or broader exception.

1. Delegate bounded worker/guard and fixed-artifact orchestrator work; tests
   first, synthetic/model-free locally, no subagent commits or remote execution.
2. Main agent pins bounded Python setup from official metadata, packages the
   exact profile/collector/worker, reviews all changes against D-95 and runs
   appropriate local checks. No resolver or implicit interpreter download.
3. Reconcile private remote identity, live quota and source/privacy metadata;
   submit one one-visible-T4 run capped at 1,200 seconds and 6 GiB downloads.
4. Audit exact installed artifacts/notices; fail unexpected dependencies. Run
   offline import/CUDA/SDPA probe before model download, then the fixed Nano
   fixture with real Perth. Compiler/Triton use and hidden network fail.
5. Verify bounded returned JSON/notices/WAVs locally, preserve source/result
   identities and cleanup evidence, record timings and limitations. No automatic
   resubmission or scope expansion if the experiment fails.

## Outcome (2026-11-15)

Version 1 completed November 11 and its returned evidence was verified November
15. All five steps above are complete for this trial. Nano worked without
Triton; 7.08 s audio / 2.4141 s generation, 258.537 s remote elapsed. Full report:
`docs/audits/2026-11-15-d95-eager-trial.md`. The approved single run is consumed;
no repeat was submitted. Broader Phase 0 qualification remains separate.
