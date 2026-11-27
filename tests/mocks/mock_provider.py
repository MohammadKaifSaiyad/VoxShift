"""Mock provider subprocess. Behaviour comes from request.json `config`."""

import json
import os
import signal
import sys
import time
from pathlib import Path


def _event(run_dir: Path, **fields: object) -> None:
    with (run_dir / "events.ndjson").open("a", encoding="utf-8") as f:
        f.write(json.dumps(fields) + "\n")


def main() -> None:
    run_dir = Path(sys.argv[1])
    request = json.loads((run_dir / "request.json").read_text(encoding="utf-8"))
    config = request["config"]
    mode = config.get("mode", "ok")
    _event(run_dir, kind="start", pid=os.getpid(), pgid=os.getpgid(0))
    _event(
        run_dir,
        kind="env",
        hf_token_present="HF_TOKEN" in os.environ,
        hf_hub_offline=os.environ.get("HF_HUB_OFFLINE"),
    )
    if mode == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "sleep":
        time.sleep(float(config.get("sleep_s", 60)))
    if mode == "error":
        result: dict[str, object] = {
            "schema_version": 1,
            "status": "error",
            "error_type": config["error_type"],
            "error_message": "mock failure",
        }
    else:
        result = {"schema_version": 1, "status": "ok", "outputs": {"out": "out.txt"}}
    _event(run_dir, kind="done")
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
