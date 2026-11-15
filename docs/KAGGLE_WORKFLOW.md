# Kaggle workflow — adopted under D-93

Status: owner approved the Mac review + private Kaggle batch design after the
D-91/D-92 tests. D-93 closes Q-43; the matching spec/plan amendment was completed
on 2026-11-01. This is the adopted personal execution architecture, with only
Phase 0 spikes implemented so far. The main application is not yet built.

## First execution test

D-91 authorizes the private GPU smoke test in `scripts/spikes/kaggle_smoke/`.
Version 1 was submitted to
[`mohammadkaifsaiyad/voxshift-smoke`](https://www.kaggle.com/code/mohammadkaifsaiyad/voxshift-smoke)
with a 1,200-second run limit and completed successfully. Live quota reported
30 GPU hours available before submission; the post-run counter reported 0.06 h
used and 29.94 h remaining. Remote privacy, empty input-source
lists, and the uploaded source checksum were verified.

Tesla T4 generated three non-silent clips: **7.08 s audio / 2.129 s generation**
(RTF **0.3007**, about **3.33× realtime** after warm-up). Setup took 164.8 s,
model loading 7.3 s, and the complete run 209.1 s. Peak CUDA allocation was
1.83 GiB. All three raw watermark scores were 1.0 and inference attempted no
network access. The downloaded 267,471-byte bundle and its WAVs passed hashes,
format, and duration checks; model weights stayed on Kaggle.

Evidence: `scripts/spikes/kaggle_smoke/out/run1/voxshift-smoke/results.json`.
This establishes the small remote compute/result-transfer path. Full dubbing,
cast review across runs, long-job recovery, quality, quota sustainability, and
the release's end-to-end speed criterion still need validation.

## Saved-checkpoint resume test

D-92 passed in two separate private Kaggle notebooks. The first generated six
items and saved a checkpoint. The second checked its trusted ZIP hash, restored
the same pinned built-in conditioning, reused all six original WAVs unchanged
and generated the six missing items. There are now twelve verified clips,
34.16 s audio in total, with 9.803 s of measured generation and twelve raw
watermark scores of 1.0. Both sessions had zero inference network attempts.

The two scripts took 125.14 s and 117.42 s including setup; those figures exclude
queue/launch time and local transfers. The second notebook did wait in a queue.
Post-run quota was 29.87 GPU hours remaining. Reproduction and audit evidence
are under `scripts/spikes/kaggle_batch/`; `docs/spikes.md` records the detailed
measurements and limitations. All 56 stdlib spike checks pass.

This establishes reuse from saved outputs across fresh sessions. It does not
establish recovery of unsaved work after a platform kill, multi-actor voice
quality, restored drift embeddings, review round trips or full-video dubbing.

## Adopted split

| Location | Responsibility |
| --- | --- |
| Mac | Source editing, CPU unit tests, lightweight local API/UI, cast/translation review, job metadata, final playback |
| Private Kaggle notebook runs | Model downloads, isolated provider execution on available GPU, ML tests, audio processing and candidate output generation |
| Transfer boundary | Explicit input/result bundles with job id, source hashes, config, model revisions, overrides, and versioned artifacts |

No large model weights need to be installed on the Mac for this workflow. Keep
the first implementation manual: export a job bundle, attach it to a private
notebook, run, then import selected results. Add API-assisted submission/status
and download only after the batch path is verified.

At cast review, export the analysis result, review locally, and submit the
resulting cast overrides with the next batch. Translation review follows the
same pattern. Every new batch verifies job/source hashes and preserves voice
conditioning, seeds, and accepted-output embeddings across restarts. A fresh
notebook session must not silently assign a new voice to an actor.

## Platform limits checked on 2026-10-31

- Kaggle documents GPU availability queues, 12-hour CPU/GPU sessions, 20 GB of
  saved notebook output, and temporary scratch storage. Use saved versions and
  stage checkpoints; keep model caches in scratch and retain only needed outputs.
  Check the account's live quota before each run. [Notebook documentation](https://www.kaggle.com/docs/notebooks)
- Its terms limit use to personal, internal, non-commercial purposes and exclude
  use for third parties. This workflow serves the owner's personal R&D/use; a
  commercial or customer-facing product needs another compute arrangement.
  [Terms §3](https://www.kaggle.com/terms)
- The AUP prohibits resource abuse, including server farming and activity
  unrelated to ML/data science. Use bounded ML jobs; keep web hosting off Kaggle.
  [Acceptable Use Policy](https://www.kaggle.com/aup)

The owner adopted the batch design within these recorded limits. The
first authenticated run checked live quota, launch availability, hardware and
scratch capacity as recorded above. These observations are per run, not a
guarantee of hardware or capacity for the next submission.

## Data and first experiment

Keep the current D-81/D-84/D-85/D-86 rules: private notebooks, no account sharing,
no transcript/secret logging, no film-actor cloning without consent, and no CC
film uploads unless the film-specific Kaggle upload rights are established.
The existing `voxshift-s3-clips` dataset is not an approved input merely because
an old spike used it. Existing deletion work remains under Q-46.

The completed smoke test uses self-authored text and a built-in voice and records
the accelerator, memory/disk, package/source/model revisions, runtime, watermark
measurements and a verified result bundle. D-92 extends this to a controlled
pause and fresh-session resume, with the same data restrictions. No real film
footage or contributor recordings are needed for these transport experiments.

## Implementation still required

SPEC now defines the remote boundary (§6.7), local DB authority, validated
stage imports, review pauses, saved-checkpoint recovery, remote cleanup and the
combined reference. Implement them through the numbered phases after Phase 0
finishes and receives owner approval. Q-19 still needs the complete performance
measurement; Q-18 covers selected model identities, and Q-45/Q-48 cover usable
golden voices and remote inputs. A short Kaggle experiment fulfills none of
those remaining release gates by itself.

Keep the execution layer portable so the same provider jobs can later run on
local CUDA or a suitable hosted GPU without rebuilding the review UI or pipeline.

## Adopted Q-43 requirements

The owner approved the following package. D-93 and `SPEC.md` are authoritative;
this table summarizes the execution change and the preserved quality gates.

| Area | Adopted requirement |
| --- | --- |
| Execution | Local Mac API, worker/CLI, SQLite and review UI; explicit private Kaggle batches for personal ML work. No local model download is required for this workflow. Keep request/result bundles portable to a suitable Linux GPU host. |
| Authority and transfer | SQLite remains authoritative for editable cast, translations and overrides. Export a versioned snapshot with source, model, config, voice and override hashes. Validate the complete returned manifest before publishing artifacts or updating the database. Reject a stale snapshot after local edits; never trust a remote result to overwrite current edits. |
| Review pauses | Analysis returns before mandatory human cast review. Translation review, when requested, also returns to the Mac. Each next batch binds to the accepted edits. Stable per-actor conditioning, seeds and accepted-output embeddings are carried across runs. |
| Remote execution | One model process at a time, isolated Python 3.11 environments, pinned and licensed files, offline inference after explicit downloads. Save bounded batch outputs before session expiry; reuse only verified completed items. Session loss may require repeating work since the last saved/imported checkpoint. |
| Speed reference | Mac coordination plus a recorded single Tesla T4 for remote execution. Keep the 90-minute ≤ 270-minute target provisional until measured. Count setup, model downloads, queue time, uploads, downloads and processing; exclude only genuine human review in `PAUSED`. Also report each component separately. Do not describe the warm TTS RTF as end-to-end speed. |
| Resilience | Retain process-kill recovery tests. Add notebook/session-loss tests and reject tampered or stale imports. Saved checkpoints are the cross-session recovery boundary; the current successful controlled-pause test cannot satisfy the crash criterion by itself. |
| Cost and use | No paid API/SaaS is required. Kaggle is a quota-limited personal execution option, with no availability guarantee. Commercial use requires an appropriate compute host; model/package commercial-license requirements remain unchanged. |
| Data lifetime | Track every remote dataset/notebook/version associated with a job, explain the platform's retained copies, and report remote cleanup separately from local deletion. Do not claim immediate remote erasure. Existing footage/voice-consent restrictions remain in force. |

This amendment does not select Nano as the production TTS, approve film uploads,
relax quality or timing checks, or bypass the Phase 0 license/defaults/footage
exit files. The next Phase 0 work is the selected-model/license inventory and
remaining remote measurements, using only eligible inputs. Native Mac ML
comparisons remain deferred; the old S4b download proposal stays unapproved.
