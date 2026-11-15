# D-95 eager-only Nano qualification

One owner-approved Phase 0 trial, now completed. Version 1 ran November 11 and
was verified November 15; see `docs/audits/2026-11-15-d95-eager-trial.md`.
The commands below document that run, not authorization to repeat it. The exact scope is in
`docs/proposals/2026-11-07-eager-tts-trial.md` and its JSON profile; D-95 is
recorded before the SPEC §4.4 amendment. This is not production provider code.

The coordinator downloads the fixed artifacts into private Kaggle scratch,
verifies hashes, builds an isolated Python 3.11.16 environment without Triton,
and collects installed RECORD/native/notice evidence. Its first ML subprocess
checks imports and finite CUDA/SDPA operations without model weights. Only a
passing probe permits the nine pinned Nano model downloads. A fresh subprocess
then generates the earlier built-in-voice warmup and three self-authored lines,
with the same seeds and real Perth measurements. No external media or cloning.

Both workers enforce the exact source hashes and distribution inventory. Python
network guards block hidden downloads; Torch compiler entry guards keep the
tested path eager. These are execution checks, not a general operating-system
sandbox. Source/model/runtime archives remain in `/tmp` and are deleted on
normal completion. Only bounded JSON, notices and three synthetic WAVs belong in
saved outputs; forced session loss does not establish immediate remote erasure.

Limits: one visible Tesla T4, 1,200-second session, 6 GiB aggregate downloads,
16 GiB initial free scratch, 2 GiB remaining headroom and 32 MiB returned output.
The interpreter uses a pinned 30,778,779-byte official archive whose release and
uv metadata digests agree; both archive and earlier-audited executable hashes
must match before execution. `python-metadata-evidence.json` records the sources.
The optional uv bootstrap candidate is unused; pinned pip installs the fixed
set offline. Original package metadata remains unchanged. `pip check` is
expected to report the three prior TTS omissions and Torch's Triton requirement;
any other missing/conflicting requirement stops the run.

Local checks use only standard-library synthetic fixtures:

```bash
python3 -S -m unittest discover -s tests/spikes -p 'test_kaggle_eager*.py' -v
python3 -S scripts/spikes/kaggle_eager_trial/package_run.py \
  --owner mohammadkaifsaiyad \
  --output scripts/spikes/kaggle_eager_trial/submissions/run1
```

Packaging validates the approved scope and embeds seven reviewed text sources.
Reconcile the notebook identity and live quota before submission. The planned
private notebook is `mohammadkaifsaiyad/voxshift-eager-trial`, with no inputs or
secrets attached. After all checks and main-agent review:

```bash
kaggle kernels push -p scripts/spikes/kaggle_eager_trial/submissions/run1 \
  --accelerator NvidiaTeslaT4 --timeout 1200
```

Pull source and metadata independently; verify source hash, privacy, accelerator
flags and empty inputs. Follow the run to terminal status, then fetch only
JSON/text/WAV evidence. Verify source/module/profile identities, all archive and
installed-component hashes, notice texts, dependency conflicts, guards, real
Perth baseline results, WAV structure/hash/non-silence and cleanup before
accepting results. Preserve timings including queue/transfer observations.

No automatic resubmission or limit expansion follows a failure. A passing
English smoke qualifies only the exercised eager paths; production selection,
Turkish cloning, V3/Qwen and the 90-minute pipeline target remain separate.
