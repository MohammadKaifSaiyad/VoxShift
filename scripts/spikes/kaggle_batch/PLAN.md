# Phase 0: resume a synthetic batch on Kaggle

Status: completed and main-agent verified on 2026-10-31. Both private notebook
runs passed; the fresh session preserved six completed outputs and generated
only six missing items. See `docs/spikes.md` and this spike's `out/run1-*/audit.json`.

The owner asked to move to the next step after D-91 passed. This experiment
tests the next part of the D-90 batch proposal; it does not adopt a production
model, change the release reference, or implement a production provider.

1. Build a stdlib job/checkpoint boundary, with failing tests first. Bind reuse
   to the complete input snapshot, pinned model/source, voice conditioning,
   generation configuration, overrides and seeds. Validate checksums and WAVs
   before import; reject changed inputs and unsafe archives.
2. Use the same pinned Nano source, weights, explicit dependencies and built-in
   voice as the successful smoke test. Generate twelve self-authored sentences.
   Stop after six completed items, saving a checkpoint after every item.
3. Download and independently verify that checkpoint. Start a second private
   Kaggle notebook using only the first notebook's synthetic output as input.
   Require the locally verified checkpoint SHA256 before reuse. Generate only
   the remaining items and verify that the first six WAV hashes are unchanged.
4. Review tests, full diff, returned evidence, source/privacy metadata and quota;
   record measured results and limitations in the handoff and spike log.

Both runs have a 1,200-second limit and use one visible GPU. Model weights and
environments stay in remote scratch. No film, actor references, credentials,
or local models are involved. Raw text is absent from logs and reports; only
the deliberately authored fixture in submitted source contains sentences.

The checkpoints are immutable per-item audio plus an atomically replaced export
bundle. This spike has no editable database. Its strict whole-job mismatch
rejection is deliberately narrower than the future DB-backed invalidation engine.

Success means six verified outputs survive a fresh notebook session and only
six missing items are generated, with the same conditioning identity and seeds.
It does not prove recovery from a platform hard kill (Kaggle may discard unsaved
session outputs), perceptual voice consistency, drift embeddings, cast review,
full dubbing, or long-video performance. Those remain separate Phase 0 work.

Implementation follows the existing Phase 0 delegation requirement: bounded
protocol and runner tasks, no subagent commits, then main-agent review and runs.
