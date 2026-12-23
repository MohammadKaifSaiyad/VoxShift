"""ASR step (ASR venv): faster-whisper at the pinned revision on the 16 kHz source -> asr_segments.json.

Input `asr_in.json`: {wav, repo, revision, beam_size}. Output `asr_segments.json`: {segments: [{start, end,
text, no_speech_prob, avg_logprob, compression_ratio}]}. ML libraries are imported inside main() only.
"""

from pathlib import Path

from step_common import read_json, step_main, write_json

# The files faster-whisper's own download_model() fetches.
ALLOW = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]


def main(work: Path) -> None:
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    cfg = read_json(work / "asr_in.json")
    path = snapshot_download(repo_id=cfg["repo"], revision=cfg["revision"], allow_patterns=ALLOW)
    model = WhisperModel(path, device="cuda", compute_type="float16")
    segments, _info = model.transcribe(
        cfg["wav"],
        language="tr",
        beam_size=int(cfg["beam_size"]),
        temperature=0.0,
        condition_on_previous_text=False,
        vad_filter=True,
    )
    out = [
        {
            "start": float(s.start),
            "end": float(s.end),
            "text": s.text.strip(),
            "no_speech_prob": float(s.no_speech_prob),
            "avg_logprob": float(s.avg_logprob),
            "compression_ratio": float(s.compression_ratio),
        }
        for s in segments  # a generator: decoding happens here
    ]
    write_json(work / "asr_segments.json", {"segments": out})


if __name__ == "__main__":
    step_main("asr", main)
