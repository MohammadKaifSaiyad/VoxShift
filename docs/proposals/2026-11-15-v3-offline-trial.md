# Q-52: one bounded Chatterbox Multilingual V3 offline trial (tr/en, built-in voice)

Prepared 2026-11-15.

**Status: owner approved under D-96 on 2026-11-15.** The scoped addition is
applied to SPEC §4.4. The runner, Turkish fixture and main-agent review are
still required before this one authorized trial is submitted; nothing has been
submitted yet. The exact profile is in
[`2026-11-15-v3-offline-trial.json`](2026-11-15-v3-offline-trial.json).
This is a Phase 0 experiment profile, not a production lock.

**Outcome:** the single approved run was submitted November 15 and failed after
174 s on a runner audit-comparison bug, before any ML import or model download.
See the [result](../audits/2026-11-15-d96-v3-trial.md). D-97 (2026-11-16) approved exactly one rerun with
the same scope and profile; it [passed](../audits/2026-11-16-d97-v3-trial-rerun.md).
No further run is authorized.

## Why V3 next, and why not Qwen yet

V3 is the SPEC §5 default TTS candidate and has never been run: S4a was V2, and
the D-91/D-92/D-95 experiments were Nano. A V3 trial needs **no new runtime
artifact**: it uses the same pinned Chatterbox source and the same 93 artifacts
that the D-95 trial installed and audited. Its only new inputs are five model
files and the reviewed tr/en tokenizer overlay
(`scripts/spikes/tts_qualification/v3_overlay.py`).

Qwen is not in this trial. It stays required (Q-50) but has three unmet
prerequisites that this proposal does not try to settle:

1. **A separate, unaudited environment.** Qwen's source pins
   `transformers==4.57.3` and `accelerate==1.12.0`; the audited runtime carries
   Transformers 5.2.0. The exact wheel set, native components and notices need
   the same artifact audit Chatterbox's received before any run.
2. **A reference recording.** The Base models only clone; they have no built-in
   voice. A run needs either a consented recording under D-84/D-86 or an owner
   decision on a synthetic reference.
3. **An unverified watermark.** The Perth wrapper added to the Qwen overlay on
   2026-11-15 is model-free code; it has never executed against real Perth or
   real Qwen output.

## Owner-approved decision

Re-extend D-95's scope, **unchanged**, to one further bounded private trial:

- the same four GCC-exception components in the same SciPy 1.17.1, scikit-learn
  1.9.1 and Torch 2.6.0 wheels;
- the same omission of the Triton 3.2.0 wheel, with the known metadata conflict
  recorded and not edited;
- D-94's private personal-use, unchanged-upstream-wheel, no-redistribution and
  no-driver-change limits.

Two things differ from D-95 and are part of the decision:

- **One modified source file.** The installed
  `chatterbox/models/tokenizers/tokenizer.py` (MIT) is replaced by the generated
  overlay. The overlay states the modification in its header and the MIT
  LICENSE is retained. It is used only inside the private session and is not
  redistributed.
- **A higher download cap: 8 GiB instead of 6 GiB.** The V3 files total
  3,207,031,761 bytes against Nano's 1,942,099,748. Known runtime, model, source
  and bootstrap bytes come to 6,260,874,094, which with the 512 MiB interpreter
  sub-budget exceeds the old 6 GiB cap.

Approval does not select V3, authorize cloning, approve any Qwen run, clear
Triton's NVIDIA payloads, authorize a repeat run or complete Phase 0.

## Exact inputs

**Runtime.** The 93 artifacts (92 wheels and the ANTLR 4.9.3 source archive,
3,030,480,462 bytes), three bootstrap artifacts, interpreter gate and Chatterbox
source archive at `5de7a54aa4e5e2baadb0182dde554908b48b85c2` are exactly those
in the D-95 profile. The new JSON references that file by SHA256 rather than
copying the list. `triton`, `pykakasi`, `gradio` and `spacy-pkuseg` stay absent.

**Model.** `ResembleAI/chatterbox@5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`,
loaded with `ChatterboxMultilingualTTS.from_local(path, device="cuda", t3_model="v3")`.

| File | Bytes | Pinned identity |
| --- | ---: | --- |
| `t3_mtl23ls_v3.safetensors` | 2,143,989,928 | SHA256 `5abca8321ede76f8e61f1cc0d19aea6c946b28871017ce8726f8a69203f05953` |
| `s3gen.pt` | 1,057,165,844 | SHA256 `9b9ff07e60b20c136e2b1b3d7563a24604e8d2c4c267888d1ee929dd0151d2a3` |
| `ve.pt` | 5,698,626 | SHA256 `4b16d836bc598509860f6fa068165a8bb5e9ac84f05582dfcf278a5a372879f1` |
| `conds.pt` | 107,374 | SHA256 `6552d70568833628ba019c6b03459e77fe71ca197d5c560cef9411bee9d87f4e` |
| `grapheme_mtl_merged_expanded_v1.json` | 69,989 | git blob SHA-1 `d27fb3f2fd38ca39b7bbfbf83a13b3c617e551df` (not LFS) |

The four SHA256 values are upstream-claimed metadata from the November 1 audit,
not hashes of downloaded bytes; the trial verifies them. The vocabulary file has
no upstream SHA256, so it is checked by size and git blob SHA-1 and its computed
SHA256 is recorded. `Cangjie5_TC.json` is not fetched: the overlay removes its
only reader. The separately published `s3gen_v3.*` files are not used, because
the pinned loader reads `s3gen.pt`.

**Tokenizer overlay.** Before replacement the installed tokenizer must hash to
the pinned upstream value `e169f02f…861889`; the overlay must hash to
`e58b7573…2394c2`. Either mismatch fails the trial before model download.

**Fixture.** Built-in voice (`conds.pt`) only: no cloning, no reference
recording, no film or consent-bearing media. English uses the existing
self-authored D-91/D-95 sentences with seeds 1001–1003. Turkish uses three new
self-authored sentences, seeds 2001–2003, written on 2026-11-15; their set hash
is pinned in the JSON profile. One warmup, seed 1000. Text is never logged; only hashes, token
counts and token-ID sequence hashes are returned.

## Trial order and stop conditions

1. After an owner decision: adapt the D-95 runner test-first, author and hash
   the Turkish fixture, and complete main-agent code/diff/spec review.
2. Reconcile the private notebook identity, live quota and one visible Tesla T4.
3. Download and verify the 93 artifacts, install offline with no resolution,
   audit RECORD/native/notice files and confirm the exclusions.
4. Verify and replace the tokenizer file as above.
5. With hidden networking and compiler/Triton execution blocked, run the
   model-free import, CUDA and attention probe plus an overlay tokenizer import.
   A failure ends the trial **before model download**.
6. Fetch and verify the five model files. Load offline with the explicit V3
   selector; fail if the loaded T3 weights are not the pinned V3 file or if any
   Cangjie, pkuseg or hub call is attempted.
7. Generate the warmup and six measured clips.
8. Require finite, non-silent audio and a finite real-Perth detector score for
   every measured clip. V3 has no prior baseline; no threshold is invented, and
   any score other than 1.0 leaves watermark acceptance open for review.
9. Return bounded JSON/text notices and the six synthetic WAVs only, then
   validate them locally.
10. Remove scratch, report observed cleanup, and record setup, queue, model
    fetch, per-language inference and transfer timing separately.

Limits: one visible T4, private, **1,200-second** outer session, **8 GiB**
aggregate downloads including the 512 MiB interpreter sub-budget, at least
16 GiB free scratch initially with 2 GiB headroom, 32 MiB returned. No retry
may silently expand these. There is no fallback to the unpatched tokenizer, to
another model or to an automatic dependency install.

## What a pass would and would not show

A pass would show that V3 loads and generates fully offline for explicit `tr`
and `en` through the overlay on the audited runtime without Triton, give the
first V3 timing on a T4, and give the first Perth measurements on V3 output.

It would not show cloning quality, cross-language voice consistency, long-form
or whole-pipeline timing (Q-19), Turkish listening quality beyond the owner's
own judgement of three sentences, watermark survival after mixing and AAC, or
anything about Qwen. Production compiled-dependency provenance, release notices
and model selection (Q-18) stay open.

## SPEC §4.4 addition applied under D-96

> For the single Phase 0 Chatterbox Multilingual V3 offline trial described in
> `docs/proposals/2026-11-15-v3-offline-trial.md` and its accompanying JSON, the
> D-95 allowance for the four identified GCC components and the omission of the
> exact Triton 3.2.0 wheel applies again, unchanged, with the same private-use,
> no-redistribution and no-driver-change conditions. The trial replaces the one
> pinned Chatterbox tokenizer source file with the reviewed tr/en overlay,
> retaining the MIT notice and marking the modification. It must pass a
> model-free import/CUDA probe before downloading the five pinned V3 files, then
> exercise only built-in-voice English and Turkish synthesis with hidden
> downloads and compiler/Triton execution blocked. Use one visible T4, the
> 1,200-second session and 8 GiB aggregate download limits, the listed
> artifact/notice checks and scratch cleanup. New or changed components and
> broader use require review. This experiment does not approve voice cloning,
> production selection or release distribution.

## Preparation checks (2026-11-15)

The five model file identities and the repository revision were copied from the
November 1 candidate inventory, and their byte total recomputed (3,207,031,761;
the inventory's 3,208,951,924 less the 1,920,163-byte Cangjie table). The
runtime figures were read from the D-95 profile, not re-derived. The overlay
hashes are those produced by the reviewed generator from the pinned sources.
No network access, download, install or model execution was used to prepare
this draft.
