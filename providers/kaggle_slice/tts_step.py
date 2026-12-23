"""TTS step (TTS venv): Chatterbox Multilingual 0.1.7, built-in voice (D-84), English -> WAVs + tts_out.json.

Input `tts_in.json`: {items: [{idx, text, out}], repo, revision, cfg_weight, exaggeration, seed, sample_rate,
trim_pad_s}. Each item is seeded with `seed + idx`, trimmed to `trim_pad_s` of silence on each side and
written as mono PCM16 at `sample_rate`. Output `tts_out.json`: {items: [{idx, gen_dur} | {idx, error_type,
frames}], sample_rate}. A failing item is recorded without its message and the step goes on; if every
item fails, the step fails. ML libraries are imported inside main() only; the Perth watermark is left as is.
"""

import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from step_common import ItemsFailed, error_fields, read_json, step_main, write_json

# The files ChatterboxMultilingualTTS.from_local() reads in 0.1.7 (V2 T3 weights; conds.pt is the
# built-in voice). from_pretrained() also fetches Cangjie5_TC.json, which only Chinese text needs.
ALLOW = ["ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt"]
REL_DB = -35.0  # a 10 ms frame counts as sound when its peak is within 35 dB of the clip's peak
FRAME_S = 0.01


def trim_bounds(
    frame_peaks: Sequence[float], *, frame: int, n_samples: int, pad: int, rel_db: float = REL_DB
) -> tuple[int, int]:
    """Sample range [start, end) from the first to the last loud frame, padded and clipped to the clip;
    (0, 0) when nothing is loud."""
    peak = max(frame_peaks, default=0.0)
    if peak <= 0.0:
        return 0, 0
    threshold = peak * 10 ** (rel_db / 20)
    loud = [i for i, p in enumerate(frame_peaks) if p > threshold]
    if not loud:
        return 0, 0
    return max(0, loud[0] * frame - pad), min(n_samples, (loud[-1] + 1) * frame + pad)


def _trim(samples: Any, sr: int, pad_s: float) -> Any:
    frame = max(1, int(FRAME_S * sr))
    n = len(samples) // frame
    if n == 0:
        return samples
    peaks = abs(samples[: n * frame]).reshape(n, frame).max(axis=1).tolist()
    start, end = trim_bounds(peaks, frame=frame, n_samples=len(samples), pad=int(pad_s * sr))
    return samples[start:end]


def _write_pcm16(path: Path, samples: Any, sr: int) -> None:
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def synthesize_items(
    items: list[dict[str, Any]],
    synth: Callable[[dict[str, Any]], float],
    on_error: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """One row per item, {idx, gen_dur} or {idx, error_type, frames} (that segment becomes `tts_failed`);
    raises ItemsFailed when every item of a non-empty batch failed."""
    rows: list[dict[str, Any]] = []
    for item in items:
        idx = int(item["idx"])
        try:
            rows.append({"idx": idx, "gen_dur": synth(item)})
        except Exception as exc:  # this item only; recorded as type and frames
            rows.append({"idx": idx, **error_fields(exc)})
            if on_error is not None:
                on_error()
    failed = [row for row in rows if "error_type" in row]
    if rows and len(failed) == len(rows):
        raise ItemsFailed(failed[0])
    return rows


def _skip_chinese_setup() -> None:
    """English only. At load, 0.1.7's MTLTokenizer fetches Cangjie5_TC.json from the repo's main branch
    (unpinned) and pkuseg's model from GitHub, both used for Chinese text only. Skip both: an empty mapping
    and no segmenter are what 0.1.7 itself falls back to when they are unavailable."""
    from chatterbox.models.tokenizers import tokenizer as tokenizer_module

    converter = getattr(tokenizer_module, "ChineseCangjieConverter", None)
    if converter is not None:
        converter._load_cangjie_mapping = lambda self, model_dir=None: None
        converter._init_segmenter = lambda self: None


def main(work: Path) -> None:
    import numpy as np
    import torch
    import torchaudio
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from huggingface_hub import snapshot_download

    cfg = read_json(work / "tts_in.json")
    sr_out = int(cfg["sample_rate"])
    path = snapshot_download(repo_id=cfg["repo"], revision=cfg["revision"], allow_patterns=ALLOW)
    _skip_chinese_setup()
    model = ChatterboxMultilingualTTS.from_local(path, "cuda")

    def synth(item: dict[str, Any]) -> float:
        # seed + idx per item (ruled accepted): a segment's voice does not depend on the rest of the batch
        torch.manual_seed(int(cfg["seed"]) + int(item["idx"]))
        wav = model.generate(
            item["text"],
            language_id="en",
            cfg_weight=float(cfg["cfg_weight"]),
            exaggeration=float(cfg["exaggeration"]),
        )
        audio = wav.squeeze(0).float().cpu()
        if model.sr != sr_out:
            audio = torchaudio.functional.resample(audio, model.sr, sr_out)
        raw = audio.numpy().astype(np.float32)
        if not np.isfinite(raw).all():
            raise ValueError("non-finite audio")
        samples = _trim(raw, sr_out, float(cfg["trim_pad_s"]))
        if samples.size == 0:
            raise ValueError("silent audio")
        _write_pcm16(Path(item["out"]), samples, sr_out)
        return float(samples.size / sr_out)

    results = synthesize_items(cfg["items"], synth, torch.cuda.empty_cache)
    write_json(work / "tts_out.json", {"items": results, "sample_rate": sr_out})


if __name__ == "__main__":
    step_main("tts", main)
