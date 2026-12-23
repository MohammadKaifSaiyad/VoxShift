# VoxShift

VoxShift is a local-first app that dubs a video from one language into another
(default Turkish to English). It keeps the original video and background audio and is
designed to give each speaker a consistent voice. The Mac owns the database, the review
UI and all output files; heavy ML work is meant to run in bounded private batches on a
remote GPU host, never on this machine.

## Status

Phase 1, personal-use demo (D-104, D-105). The default pipeline is the **demo slice**: it
ingests a video, extracts the audio, sends only the 16 kHz mono audio to one private Kaggle
GPU run (transcription, translation and English speech), then fits, mixes and renders on the
Mac. The result is an MP4 with the original video and two audio tracks: a rough English dub
(default) and the original Turkish. Licence and legal exit items from Phase 0 are deferred
under D-104. See `docs/SPEC.md` for the full design.

## Prerequisites

- FFmpeg (with ffprobe), via Homebrew or similar
- [uv](https://docs.astral.sh/uv/)
- Node 22
- Optional: yt-dlp plus Deno, only for YouTube links
- For the demo slice: a Kaggle account with phone verification (needed for GPU runs) and
  an API token (see below)

Run `uv run dubber doctor` to check the environment.

## Kaggle setup (demo slice)

- **CLI.** Nothing to install. VoxShift runs the pinned official CLI through `uvx`
  (`kaggle==2.2.5`, plus `six`, which that release needs but does not declare). The first
  call downloads it into uv's cache. Its "outdated `kaggle` version" warning is expected:
  the version stays pinned (D-108).
- **Token.** Create an API token on kaggle.com (Settings, API) and put it in `~/.kaggle`
  (`kaggle.json`, or the newer `access_token` file), or set `KAGGLE_API_TOKEN`.
  `KAGGLE_CONFIG_DIR` points elsewhere if you keep it in another folder. VoxShift never
  reads or prints the token itself; `dubber doctor` only says whether it is present.
- **Username.** Detected from the CLI's configuration (`kaggle config view`). If
  `dubber doctor` says it is not found, set `KAGGLE_USERNAME`.
- `uv run dubber doctor` should then show `[ok]` for `kaggle cli`, `kaggle token present`,
  `kaggle username` and `gpu budget left`.

## Slice or pass-through

`PIPELINE=slice` (the default) dubs through Kaggle. `PIPELINE=passthrough` needs no Kaggle
and no network: it renders the same two-track MP4 with the original audio on both tracks.
Use it offline or to check the rest of the app:

```
PIPELINE=passthrough uv run dubber run --input path/to/video.mp4 --confirm-consent
```

The mode is fixed when a job is created and is part of the job's identity, so the same video
can have one slice job and one pass-through job. Retrying a job keeps its mode.

## Kaggle GPU budget

Every Kaggle run counts against a total budget of **10 GPU-hours** (D-107), over all jobs.
A run is charged the runner's own time when it succeeds, and its submit-to-finish time,
capped by its timeout, when it fails. That includes Kaggle's queue and any time the Mac sleeps
before it notices, so keep the Mac awake while a run is pending (for example
`caffeinate -i uv run dubber run ...`; closing the lid still sleeps). VoxShift refuses to
start a run that could exceed what is left (it reserves the run's full timeout: 45 minutes
for a 5-minute video, 3.5 hours for 60 minutes), with a message naming the budget, the hours
used and what this run needs. A run that stopped without VoxShift seeing its end (a cancelled
job, for example) is charged its full timeout until a cleanup sweep sees it stopped; the
message then says to run `dubber batch status`, which sweeps first. Raise
`KAGGLE_GPU_BUDGET_HOURS` only with the owner's approval.

```
uv run dubber batch status --job ID   # total GPU hours, this job's Kaggle runs, cleanup pending
```

`dubber doctor` also shows the hours left. In the first real runs (2026-12-22, see
`docs/spikes.md`), a 5-minute video took 47 minutes end to end: 35 minutes in Kaggle's GPU
queue, a 10-minute Kaggle session (6 of them installing the pinned environment) and under a
minute on the Mac.

The uploaded audio is a private Kaggle dataset, and the run is a private kernel. Both are
deleted after the result is imported (D-106). Otherwise they stay on Kaggle for a while:
- **The job failed** (a set-up problem, Kaggle not answering or the run not starting for
  24 hours, repeated network errors, or Ctrl-C of `dubber run`) while its Kaggle run may still
  be going. The run is kept, with its full timeout reserved: Retry, or the same `dubber run`
  command, picks it up again and reuses the upload.
- **The job was cancelled, or its Kaggle run failed or was replaced.** A local Cancel cannot
  stop the kernel, so its copies are deleted only once Kaggle shows it stopped (or no longer
  knows it, 10 minutes after the push), and a failed run's log is saved first (given up after
  three hourly tries or a day). Until it is seen stopped the run is charged its full timeout.
- **Kaggle cannot delete them.** The delete is tried again at most once an hour.

Whenever no run is using them, `batch status` and the job page list their URLs under
"cleanup pending". The cleanup sweep runs when `dubber worker` starts and then hourly
between jobs, at the start of every `dubber run`, in `dubber batch status`, and when a job's
Kaggle step starts (for that job). You can also delete them by hand on kaggle.com.

## What "rough dub" means

The English track is titled "English (rough dub)". It is a first, unreviewed pass:
faster-whisper large-v3 transcribes, opus-mt translates line by line, and Chatterbox reads
every line in its one built-in voice (D-84), so all speakers sound the same. Lines are sped
up (at most 1.25×, or 1.5× for very short lines) or cut to fit their slot, and the original
audio is ducked under them. Lines the transcriber marked as unreliable, or that failed to
translate or synthesize, keep the original Turkish. There is no speaker matching, lip sync
or review step yet. The second track is always the untouched original.

## Setup

```
uv sync
npm --prefix apps/frontend ci
npm --prefix apps/frontend run build
```

## Run

In two terminals:

```
uv run dubber worker
uv run dubber api
```

Then open the address `dubber api` prints (http://127.0.0.1:8000 by default), upload a video and tick the consent box. Use `127.0.0.1`, not `localhost`.

If another program already uses port 8000 (a Docker container, for example), `dubber api` refuses to start and says so. Pick a free port, `API_PORT=8010 uv run dubber api`, and open http://127.0.0.1:8010. The worker needs no change. (The frontend dev server, `npm run dev`, still proxies to 8000.)

Run one worker at a time, and don't start `dubber run` on a video the worker is already processing. Two processes running the same job at once is not fully guarded yet (Q-55).

CLI alternative, no server needed:

```
uv run dubber run --input path/to/video.mp4 --confirm-consent
```

It prints the path of the finished file. Other commands: `dubber jobs list`,
`dubber jobs show ID`, `dubber batch status --job ID`, `dubber doctor`.

### Running again after a fix

- **A failed job:** run the same `dubber run --input ... --confirm-consent` command again, or
  press Retry in the UI, or `uv run dubber jobs rerun ID` and then start the worker. The job
  continues from the stage that failed.
- **A finished job:** add `--again` to the same `dubber run` command, or use
  `dubber jobs rerun ID`.

Stages whose inputs and code are unchanged are reused, not run again. A change to the Kaggle
runner (`providers/kaggle_slice/`) changes its code identity, so the next run sends a new
Kaggle job and uses more of the GPU budget. A Kaggle run that is still queued or running is
picked up again, never pushed twice. If a Kaggle run fails, its log is saved in the job's
`runs/GENERATING_TTS/<attempt>/stderr.log`; it holds stage names, counts, durations and
error types, never transcript text.

## Where outputs live

`data/jobs/<id>/output/` (the database is `data/voxshift.db`). Both are git-ignored.
Each job folder also keeps the source and audio intermediates (about 2.9 GB for a 60-minute video).

## Tests

```
uv run pytest -m "not models and not long"   # default suite
uv run pytest -m long                        # needs media/o1b-cTUM_ig_5m.mp4
uv run ruff check .
uv run mypy core/dubber/src apps/api/src
python3 -m unittest discover -s tests/spikes
npm --prefix apps/frontend test -- --run
```

## Consent and rights

Process only videos you have the rights and consent to use. In pass-through mode nothing
is uploaded anywhere. In slice mode only the job's 16 kHz mono audio goes to a private
Kaggle dataset, never the video, and it is deleted after the result is imported (D-106).
Kaggle's terms require that you have the rights to what you upload. The API binds to
127.0.0.1 only and has no authentication, so do not expose it to a network.
