# D-96 Chatterbox Multilingual V3 offline trial (tr/en, built-in voice)

**Status: run 1 was submitted on 2026-11-15 and failed after 174 s on a runner
audit-comparison bug, before any ML import or model download** (see
`docs/audits/2026-11-15-d96-v3-trial.md`). The bug was fixed with a regression test and the one D-97 rerun passed on
2026-11-16 (`docs/audits/2026-11-16-d97-v3-trial-rerun.md`). Both approved runs
are consumed; the commands below document them, not authorization to repeat. One
owner-approved Phase 0 trial. The exact scope is in
`docs/proposals/2026-11-15-v3-offline-trial.md` and its JSON profile (D-96, SPEC
§4.4). This is not production provider code and selects no model.

The runner is adapted from the completed D-95 Nano runner in
`scripts/spikes/kaggle_eager_trial/`, which is left untouched as that run's
record. Structure, guards, audit steps and failure codes are kept wherever D-96
does not require a change. The 93 runtime artifacts, bootstrap artifacts,
interpreter gate, source manifest, supplemental notices and the environment
collector are reused byte-identically: read from their D-95 locations and pinned
by SHA256 in `package_run.py` (the values in the D-95 source receipt).

The coordinator downloads the fixed artifacts into private Kaggle scratch,
verifies hashes, builds the isolated Python 3.11.16 environment without Triton
and audits installed RECORD/native/notice evidence, exactly as in D-95. It then
checks that the installed `chatterbox/models/tokenizers/tokenizer.py` has the
pinned upstream hash, replaces it with the reviewed tr/en overlay and verifies
the overlay hash. A second RECORD audit must then report exactly that one
deliberate difference; any other difference stops the run. The MIT LICENSE and
an overlay receipt are returned with the notices; the overlay is not returned.

The first ML subprocess checks imports, finite CUDA/SDPA operations and, new
here, imports the overlay tokenizer and proves model-free that `MTLTokenizer` no
longer reaches the Chinese converter and that the `v3` selector names
`t3_mtl23ls_v3.safetensors`. Only a passing probe permits the five pinned
`ResembleAI/chatterbox@5bb1f6ee…` downloads. Four LFS files are verified by full
SHA256; the non-LFS vocabulary by byte size and git blob SHA-1, with its
computed SHA256 recorded. `Cangjie5_TC.json` and `s3gen_v3.*` are never fetched.

A fresh subprocess loads
`ChatterboxMultilingualTTS.from_local(path, device="cuda", t3_model="v3")`
offline. The loader's safetensors entry is wrapped so that only the pinned V3 T3
file from the verified folder can load, once; anything else is
`model_selector_mismatch`. Hub, Cangjie and pkuseg entry points are refused and
counted. It generates one warmup (seed 1000), three English lines (the D-91/D-95
fixture, seeds 1001–1003, `language_id="en"`) and three Turkish lines (seeds
2001–2003, `language_id="tr"`) with the built-in voice and pinned source
defaults. No reference audio, no cloning, no external media. Per clip it records
duration, generation time, token count and a SHA256 of the token-ID sequence,
never text. Fixture hashes are SHA256 of the UTF-8 lines joined by one newline.

Watermark: the real Perth class is required and every measured clip needs a
finite detector score. V3 has no baseline, so no score is judged: each is
recorded as `finite_recorded` with `raw_score` and `equals_one`. Any score other
than 1.0 leaves watermark acceptance open for owner review.

Guards are as in D-95: Python network guards block hidden downloads and Torch
compiler entry guards keep the path eager. These are execution checks, not an
operating-system sandbox. Source/model/runtime archives stay in `/tmp` and are
deleted on normal completion. Only bounded JSON, text notices and six synthetic
WAVs labelled "AI-generated TTS test" belong in saved outputs; forced session
loss does not establish immediate remote erasure.

Limits: one visible Tesla T4, 1,200-second session, **8 GiB** aggregate
downloads including the unchanged 512 MiB interpreter sub-budget (planned
explicit downloads total 6,271,674,636 bytes; model 3,207,031,761), 16 GiB
initial free scratch, 2 GiB remaining headroom and 32 MiB returned output.
Timings are recorded separately for setup, probe, model fetch, load and
per-language inference; queue and transfer time are observed outside the run.

Local checks use only standard-library synthetic fixtures; no network, install,
download or model execution:

```bash
python3 -B -S -m unittest discover -s tests/spikes -p 'test_kaggle_v3*.py' -v
python3 -B -m unittest discover -s tests/spikes
```

## Packaging and submission (as done for run 1)

Packaging refuses to run unless the profile says `owner_approved: true`,
`owner_decision: "D-96"` and `fixture.turkish.text_set_sha256` is pinned to
`3bbaae835ba086d154f65d23a2dea029cfe21606ab97b32b3c4dfb7f8ab511f9`. The profile
has carried that value since 2026-11-15. It also regenerates the overlay from the pinned
sources and requires the embedded text, the generator output and the profile
hash to agree, then embeds ten reviewed text sources.

After the pin, main-agent review of this directory, and reconciliation of the
notebook identity and live quota:

```bash
python3 -B -S scripts/spikes/kaggle_v3_trial/package_run.py \
  --owner mohammadkaifsaiyad \
  --output scripts/spikes/kaggle_v3_trial/submissions/run1
kaggle kernels push -p scripts/spikes/kaggle_v3_trial/submissions/run1 \
  --accelerator NvidiaTeslaT4 --timeout 1200
```

The planned private notebook is `mohammadkaifsaiyad/voxshift-v3-trial`, with no
inputs or secrets attached. `submissions/` is git-ignored.

## Verification after the run

Pull source and metadata independently; verify source hash, privacy,
accelerator flags and empty inputs. Follow the run to terminal status, then
fetch only JSON/text/WAV evidence. Verify source/module/profile identities, all
archive and installed-component hashes, notice texts, dependency conflicts, the
overlay receipt and its single RECORD difference, the five model identities and
the recorded vocabulary SHA256, the V3 selector proof (`loaded_t3_file`,
`safetensors_loads`), zero network/compiler/hub/Cangjie/pkuseg counts, seeds and
language IDs, real-Perth scores, the six WAVs (structure, hash, non-silence,
label) and cleanup before accepting results. Preserve timings including
queue/transfer observations. Turkish listening quality is the owner's judgement.

**One run only.** No automatic resubmission or limit expansion follows a
failure, and there is no fallback to the unpatched tokenizer, another model or
an automatic dependency install. A pass shows only that V3 loads and generates
offline for explicit `tr` and `en` through the overlay on the audited runtime
without Triton. Cloning, voice consistency, long-form or whole-pipeline timing
(Q-19), watermark acceptance, Qwen, model selection (Q-18) and Phase 0 exit
remain separate.
