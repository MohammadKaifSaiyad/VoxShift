"""Fake yt-dlp driven by env vars (FAKE_YTDLP_MODE/VERSION/SOURCE/LOG). Tests only."""

import json
import os
import shutil
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    log = os.environ.get("FAKE_YTDLP_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(argv) + "\n")
    mode = os.environ.get("FAKE_YTDLP_MODE", "ok")
    if "--version" in argv:
        print(os.environ.get("FAKE_YTDLP_VERSION", "2026.11.20"))
        return 0
    if mode == "private":
        print(
            "ERROR: [youtube] fakeid: Private video. Sign in if you've been granted access to this video",
            file=sys.stderr,
        )
        return 1
    if mode == "http503":
        print("ERROR: unable to download video data: HTTP Error 503: Service Unavailable", file=sys.stderr)
        return 1
    if "--dump-single-json" in argv:
        duration = 7500 if mode == "long" else 10
        print(json.dumps({"id": "fakeid", "title": "Fake", "duration": duration, "extractor": "youtube"}))
        return 0
    if "-o" in argv:
        template = argv[argv.index("-o") + 1]
        dest = Path(template.replace("%(id)s", "fakeid").replace("%(ext)s", "mp4"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(os.environ["FAKE_YTDLP_SOURCE"], dest)
        print(dest)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
