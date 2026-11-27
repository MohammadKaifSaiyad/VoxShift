# D-98 V3 sustained timing experiment

**Completed and verified November 19:** all eighty lines, RTF 1.0767, stable
3.139 GiB peak allocation. The single approval is consumed. The commands below
document the completed run; they do not authorize another. See the
[full result](../../../docs/audits/2026-11-19-d98-v3-longform.md).

This continues Claude Code's passing D-97 offline V3 trial and the owner's
informal listening review. D-98 already approves one further private run of
the eighty-line English fixture. See the [approved proposal](../../../docs/proposals/2026-11-16-v3-longform-timing.md)
and [execution plan](PLAN.md). This directory is a Phase 0 spike.

The coordinator, worker and packager are adapted from `../kaggle_v3_trial/`.
They preserve the same 93 runtime artifacts, Python 3.11.16 interpreter, five
model files, tr/en tokenizer overlay, built-in voice and offline guards. The
runtime is audited before and after the one-file tokenizer replacement. A
model-free CUDA/import probe precedes model downloads. The explicit V3 selector
and loaded T3 file are checked before generation. No reference audio is used.

After the excluded warmup, lines run in fixture order with seeds 3000–3079.
Per-line measurements include generation time, audio duration, RTF, token
count/hash, CUDA memory and finite Perth detector scores. The 700-second limit
counts wall time across the measured loop, including tokenization, scoring and
file handling. No new line starts at or after the limit; an in-flight line
finishes within the outer session limit. A deadline stop is reported as partial.
The separate 1,200-second session cap remains enforced by the launcher/platform.

Only lines 0, 13, 26, 39, 52, 65 and 79 are saved as labelled sample WAVs, if
completed; other clips are measured and discarded. Aggregate RTF is total
generation time divided by total audio duration; median/p90 use per-line RTF,
with nearest-rank p90. First/last-ten figures are arithmetic means of per-line
RTF. These are TTS measurements, not the full Q-19 pipeline target.

Perth's `get_watermark` defaults to rounded results. D-97's values labelled
`raw_score` used that default. D-98 explicitly requests unrounded scores and
records a derived rounded value separately; it does not invent an acceptance
threshold. Neither reading is a calibrated confidence or proof of watermark
survival after mixing/encoding.

Limits remain one visible Tesla T4, 8 GiB aggregate downloads (including the
512 MiB interpreter sub-budget), 16 GiB initial scratch, 2 GiB remaining
scratch, and 32 MiB returned output. Nothing installs or runs ML on the Mac.
Remote source/runtime/model scratch is removed on normal exit, with a receipt;
saved notebook versions and forced termination remain separate cleanup concerns.

## Local checks and packaging

```bash
python3 -B -S -m unittest discover -s tests/spikes -p 'test_kaggle_v3_longform*.py' -v
python3 -B -S -m unittest discover -s tests/spikes -q
python3 -B -S scripts/spikes/kaggle_v3_longform/package_run.py \
  --owner mohammadkaifsaiyad \
  --output scripts/spikes/kaggle_v3_longform/submissions/run1
```

Packaging validates the approval, reused source hashes, fixture and overlay,
then embeds eleven text sources into `run.py` with a source receipt and private
metadata. It submits nothing. Before the single authorized submission, reconcile
the account's notebook inventory and live quota; verify source/privacy metadata
after upload. Never resubmit solely because a status check is unavailable.

The profile's D-97 report hash refers to the report in commit `db08b92`, before
commit `c24c11b` added the owner's listening result. The historical hash was
checked against that Git object on November 18; runtime/model/overlay/fixture
pins are unchanged. The profile also retains an inherited mention of a Turkish
fixture in its first gate; the approved fixture and actual checks are English.
These historical wording issues do not change the immutable approved JSON.

## Result verification

Follow the run to terminal status and fetch only its bounded outputs. Verify
submission/source/module hashes, all runtime and model identities, installed
RECORD/native/notice evidence, the single tokenizer audit difference, zero guard
hits, V3 selector proof, ordered seeds, finite metrics and independently computed
aggregates. Verify every returned WAV's hash, structure, sample count and
non-silence, and scan returned text/logs for fixture content. Record queue,
setup, generation, transfer and cleanup observations separately.

A successful result does not select V3, qualify Qwen, measure voice cloning or
cross-session consistency, finish whole-pipeline timing, or complete Phase 0.
