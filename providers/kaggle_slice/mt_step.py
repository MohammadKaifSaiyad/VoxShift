"""MT step (TTS venv): opus-mt-tr-en at the pinned revision, in batches -> mt_out.json.

Input `mt_in.json`: {texts, repo, revision, batch_size, max_length}. Output `mt_out.json`: {texts, errors},
one output per input; a batch that fails gets "" for its lines (the orchestrator then marks them
`translation_failed`) and an error record without the message. ML libraries are imported inside main().
"""

from pathlib import Path

from step_common import error_fields, read_json, step_main, write_json


def main(work: Path) -> None:
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    cfg = read_json(work / "mt_in.json")
    tok = MarianTokenizer.from_pretrained(cfg["repo"], revision=cfg["revision"])
    model = MarianMTModel.from_pretrained(cfg["repo"], revision=cfg["revision"]).to("cuda").eval()
    texts: list[str] = cfg["texts"]
    size, max_length = int(cfg["batch_size"]), int(cfg["max_length"])
    out = [""] * len(texts)
    errors = []
    for i in range(0, len(texts), size):
        chunk = texts[i : i + size]
        try:
            batch = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            with torch.inference_mode():
                gen = model.generate(**batch.to("cuda"), max_length=max_length)
            for j, line in enumerate(tok.batch_decode(gen, skip_special_tokens=True)):
                out[i + j] = " ".join(line.split())
        except Exception as exc:  # this batch only; recorded as type and frames
            errors.append({"first": i, "count": len(chunk), **error_fields(exc)})
            torch.cuda.empty_cache()
    write_json(work / "mt_out.json", {"texts": out, "errors": errors})


if __name__ == "__main__":
    step_main("mt", main)
