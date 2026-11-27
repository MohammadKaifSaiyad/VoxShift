# Q-53: one longer Chatterbox Multilingual V3 timing run (English, built-in voice)

Prepared 2026-11-16.

**Status: owner approved under D-98 on 2026-11-16.** The scoped addition is
applied to SPEC §4.4. Runner preparation, main-agent review and preflight passed
on November 18 (364 stdlib tests). The single run was submitted as private
`voxshift-v3-longform` version 1. It passed November 18 and was independently
verified November 19: eighty lines, RTF 1.0767, stable 3.139 GiB peak CUDA
allocation. See [the full result](../audits/2026-11-19-d98-v3-longform.md).
The single approval is consumed; no second submission is authorized.
The exact profile is in
[`2026-11-16-v3-longform-timing.json`](2026-11-16-v3-longform-timing.json).
This is a Phase 0 experiment profile, not a production lock.

## Why this next

The D-97 rerun showed V3 working offline on the audited runtime, at RTF 1.03 on
six short clips. That is too small a sample to plan with: Q-19 needs to know
whether V3 holds that speed, and stays within memory, over a few hundred seconds
of continuous generation. This run answers that with **no new component, model
file, consent or media**, so it is the cheapest useful next step.

The two alternatives both wait on something else:

- **V3 voice cloning** needs a consented reference recording under D-84/D-86,
  and Q-45/Q-47/Q-48 are still open.
- **Qwen** needs its own environment and artifact audit (it pins a different
  Transformers version), a reference recording, and a first real run of its
  Perth wrapper (Q-50).

## Owner-approved decision

Re-extend the D-95/D-96 scope, **unchanged**, to one further bounded private
run: the same 93 runtime artifacts, four GCC components, Triton omission, five
V3 model files, tr/en tokenizer overlay, one visible T4, 1,200-second session,
8 GiB download cap and 32 MiB returned-output cap, under the same private-use,
no-redistribution and no-driver-change limits.

Only the fixture and the returned metrics differ from the D-97 run. Approval
does not select V3, authorize cloning, approve any Qwen run, authorize a repeat
or complete Phase 0.

## Fixture

- **Text:** `scripts/spikes/kaggle_v3_longform/fixture_en.txt`, eighty
  self-authored dialogue-style English sentences, 699 words, from one word to
  about twenty. Set hash
  `339a43a868baf7302594a9f129f62e0b80610576095482a6e21d2babd0fc3a73`.
  English is used because English is the dub's target language.
- **Voice:** built-in (`conds.pt`); no reference audio, no cloning.
- **Seeds:** 3000 plus the line index; one warmup with seed 1000, excluded.
- **Settings:** pinned source defaults, recorded.
- **Deadline:** generation stops cleanly after 700 seconds of generation wall
  time, reporting how many lines finished. Reaching it makes the result partial,
  not failed; the session is never extended.

Expected size, from the D-97 figures: roughly four to five minutes of audio and
about 300 seconds of generation, for a session near 600 seconds. These are
estimates, not commitments.

## What is measured and returned

Per line: audio seconds, generation seconds, RTF, token count, token-ID hash,
cumulative peak CUDA memory and a finite real-Perth detector score. Never text.

Aggregates: lines completed; total audio and generation time; overall, median
and 90th-percentile RTF; RTF of the first and last ten lines; peak memory after
the first and last line; seconds of audio per token (minimum, median, maximum)
as a crude flag for truncated or runaway clips; and how many Perth scores equal
1.0. No threshold is invented for any of these.

Returned: bounded JSON/text notices and **seven** sample WAVs (lines 0, 13, 26,
39, 52, 65 and 79), labelled "AI-generated TTS test". The other clips are
measured and discarded, which keeps the output under the 32 MiB cap.

A non-finite or silent clip, a missing Perth score, any hub, Cangjie, pkuseg,
network or compiler attempt, or any artifact or model identity mismatch fails
the run, as in D-96.

## Trial order

Steps 1–6 are those of the D-96 proposal: runner adapted test-first from the
D-97 runner and reviewed; identity and quota reconciled; artifacts verified and
installed offline; tokenizer swapped and the one-file audit difference
confirmed; model-free probe before any model download; five model files
verified and V3 loaded with the selector proof. Then the warmup and the eighty
lines, the measurements above, local validation of the returned files, and
scratch cleanup with separate timings.

## What a pass would and would not show

A pass would give V3's sustained speed and memory behaviour on one T4 over a
few hundred seconds, a first view of how often clips come out implausibly short
or long, and Perth scores on eighty more clips.

It would not show whole-pipeline time for a 90-minute film (Q-19 also counts
ASR, separation, translation, setup, queues and transfers), cloning quality,
voice consistency across sessions, checkpoint and resume for V3, watermark
survival through the mix, or anything about Qwen. Model selection (Q-18) stays
open.

## SPEC §4.4 addition applied under D-98

> For the single Phase 0 long-form Chatterbox Multilingual V3 timing run
> described in `docs/proposals/2026-11-16-v3-longform-timing.md` and its
> accompanying JSON, the D-96 allowance applies once more, unchanged: the same
> runtime artifacts, GCC components, Triton omission, model files, tokenizer
> overlay, limits and conditions. The run exercises only built-in-voice English
> synthesis of the pinned eighty-line fixture. New or changed components and
> broader use require review. This experiment does not approve voice cloning,
> production selection or release distribution.

## Preparation checks (2026-11-16)

The profile JSON was derived from the D-96 profile, changing only the fixture,
the gates that describe generation and returned files, and the status fields.
The fixture's line count, word count, uniqueness and hash were computed locally.
No network access, download, install or model execution was used.

The approved JSON remains the immutable pre-run profile; its
`runtime_qualified: false` field describes that snapshot. Qualification evidence
is recorded separately in the result report and receipts.
