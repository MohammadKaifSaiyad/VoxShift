# D-96 bounded Chatterbox Multilingual V3 offline trial

Owner approval recorded 2026-11-15 (D-96, SPEC §4.4 addition applied). Execute
the exact proposal/profile in `docs/proposals/2026-11-15-v3-offline-trial.*`
once. No production code, local ML, binary export, cloning or broader exception.

**Not submitted.** Step 1 is done in this directory; steps 2–6 are pending.

1. Delegated, bounded: adapt the D-95 runner/worker/packager test-first with
   synthetic, model-free local checks; compute the Turkish fixture hash. No
   subagent commits, packaging for submission or remote execution. *(done;
   awaiting main-agent review)*
2. Main agent pins `fixture.turkish.text_set_sha256` in the profile, reviews
   code, diff against `kaggle_eager_trial/` and spec, runs the local checks and
   resolves anything reported back. No resolver, new artifact or limit change.
3. Reconcile private remote identity, live quota and source/privacy metadata;
   package and submit one one-visible-T4 run capped at 1,200 seconds and 8 GiB
   aggregate downloads (512 MiB interpreter sub-budget inside it).
4. Remote order: audit exact installed artifacts/notices; verify and replace
   the one tokenizer file and require the single expected RECORD difference;
   offline import/CUDA/SDPA/overlay-tokenizer probe before model download; fetch
   and verify the five V3 files; load with the explicit `v3` selector and prove
   the loaded T3 file; warmup plus three English and three Turkish built-in-voice
   lines with real Perth scores recorded. Compiler/Triton use, hidden network,
   hub/Cangjie/pkuseg calls and reference audio fail.
5. Verify bounded returned JSON/notices and the six WAVs locally, preserve
   source/result identities and cleanup evidence, record timings (setup, queue,
   model fetch, load, per-language inference, transfer) and limitations.
6. Owner listens to the Turkish clips and reviews the watermark scores. No
   automatic resubmission or scope/limit expansion if the experiment fails.

## Outcome (2026-11-15)

Run 1 was submitted and failed after 173.866 s with
`overlay_audit_unexpected_difference`, before any ML import or model download:
the audit comparison rejected a path recorded by twelve NVIDIA wheels. About 102
minutes queued. The comparison is fixed locally with a regression test; it has
not been rerun. The approved single run is consumed. Full report:
`docs/audits/2026-11-15-d96-v3-trial.md`.

## Rerun (2026-11-16, D-97)

Version 2 passed in 286.070 s and was verified locally: offline V3 through the
overlay, six built-in-voice en/tr clips, RTF 1.03, Perth 1.0 on each. Full
report: `docs/audits/2026-11-16-d97-v3-trial-rerun.md`. Both approved runs are
consumed; no repeat was submitted.
