"""MT step (TTS venv): opus-mt-tr-en at the pinned revision, in batches -> mt_out.json.

Input `mt_in.json`: {texts, repo, revision, batch_size, max_length}. Output `mt_out.json`: {texts, errors},
one output per input; a batch that fails gets "" for its lines (the orchestrator then marks them
`translation_failed`) and an error record without the message. If every batch fails, the step fails.
ML libraries are imported inside main().
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from step_common import ItemsFailed, error_fields, read_json, step_main, write_json


def translate_batches(
    texts: list[str],
    size: int,
    run_batch: Callable[[list[str]], list[str]],
    on_error: Callable[[], None] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """One output line per input ("" for a failed batch) and one record per failed batch; raises
    ItemsFailed when every batch of a non-empty input failed."""
    out = [""] * len(texts)
    errors: list[dict[str, Any]] = []
    batches = 0
    for i in range(0, len(texts), size):
        batches += 1
        chunk = texts[i : i + size]
        try:
            lines = run_batch(chunk)
            if len(lines) != len(chunk):
                raise ValueError("wrong number of lines")
            for j, line in enumerate(lines):
                out[i + j] = " ".join(line.split())
        except Exception as exc:  # this batch only; recorded as type and frames
            errors.append({"first": i, "count": len(chunk), **error_fields(exc)})
            if on_error is not None:
                on_error()
    if batches and len(errors) == batches:
        raise ItemsFailed(errors[0])
    return out, errors


def main(work: Path) -> None:
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    cfg = read_json(work / "mt_in.json")
    tok = MarianTokenizer.from_pretrained(cfg["repo"], revision=cfg["revision"])
    model = MarianMTModel.from_pretrained(cfg["repo"], revision=cfg["revision"]).to("cuda").eval()
    max_length = int(cfg["max_length"])

    def run_batch(chunk: list[str]) -> list[str]:
        batch = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        with torch.inference_mode():
            gen = model.generate(**batch.to("cuda"), max_length=max_length)
        lines: list[str] = tok.batch_decode(gen, skip_special_tokens=True)
        return lines

    out, errors = translate_batches(cfg["texts"], int(cfg["batch_size"]), run_batch, torch.cuda.empty_cache)
    write_json(work / "mt_out.json", {"texts": out, "errors": errors})


if __name__ == "__main__":
    step_main("mt", main)
