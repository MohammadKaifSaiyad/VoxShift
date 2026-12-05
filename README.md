# VoxShift

VoxShift is a local-first app that dubs a video from one language into another
(default Turkish to English). It keeps the original video and background audio and is
designed to give each speaker a consistent voice. The Mac owns the database, the review
UI and all output files; heavy ML work is meant to run in bounded private batches on a
remote GPU host, never on this machine.

## Status

Phase 1, personal-use demo (D-104). The pipeline is a pass-through: it ingests a video,
extracts audio and renders an MP4 with the original video plus two audio tracks (English
as default, original Turkish second). It is not yet dubbed. Licence and legal exit items
from Phase 0 are deferred under D-104. See `docs/SPEC.md` for the full design.

## Prerequisites

- FFmpeg (with ffprobe), via Homebrew or similar
- [uv](https://docs.astral.sh/uv/)
- Node 22
- Optional: yt-dlp plus Deno, only for YouTube links

Run `uv run dubber doctor` to check the environment.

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
`dubber jobs show ID`, `dubber doctor`.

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

Process only videos you have the rights and consent to use. Nothing is uploaded
anywhere: the API binds to 127.0.0.1 only and has no authentication, so do not expose
it to a network.
