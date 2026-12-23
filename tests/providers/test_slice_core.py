"""Remote runner core (stdlib only) and the slice result fixture."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
import slice_core
from dubber.batch import manifest as m
from dubber.batch import validate_and_stage
from dubber.config import Settings
from slice_core import Seg
from slice_fixtures import SECRET_SENTENCES, make_batch, make_slice_result
from sqlalchemy.orm import Session, sessionmaker


def seg(text: str = "merhaba dünya nasılsın bugün", start: float = 0.0, end: float = 2.0, **kw: float) -> Seg:
    return Seg(
        idx=0,
        start=start,
        end=end,
        text=text,
        no_speech_prob=kw.get("nsp", 0.0),
        avg_logprob=kw.get("lp", -0.2),
        compression_ratio=kw.get("cr", 1.2),
        flags=[],
    )


def test_literals_match_manifest() -> None:
    assert slice_core.IDENTITY_FIELDS == m.IDENTITY_FIELDS
    assert slice_core.RESULT_JSON == m.RESULT_JSON
    assert slice_core.RESULT_MANIFEST == m.RESULT_MANIFEST
    assert slice_core.SCHEMA_VERSION == m.SCHEMA_VERSION


def test_turkish_casefold() -> None:
    assert slice_core.turkish_casefold("İSTANBUL Işık") == "istanbul ışık"
    assert slice_core.turkish_casefold("  Merhaba,   dünya! ") == "merhaba dünya"


def test_filter_flags_each_rule() -> None:
    bl = slice_core.load_blacklist("# comment\nAltyazı M.K.\n\n")
    cases = {
        "nospeech": seg(nsp=0.7, lp=-1.5),
        "ratio": seg(cr=2.5),
        "blacklist": seg("Altyazı M.K."),
        "ngram": seg("bir iki üç bir iki üç bir iki üç"),
        "clean": seg(nsp=0.7, lp=-0.5),  # high no_speech alone is not enough
    }
    out = slice_core.filter_segments(list(cases.values()), bl)
    reasons = {k: s.skip_reason for k, s in zip(cases, out, strict=True)}
    assert reasons == {
        "nospeech": "hallucination",
        "ratio": "hallucination",
        "blacklist": "hallucination",
        "ngram": "hallucination",
        "clean": None,
    }


def test_blacklist_matches_after_casefold() -> None:
    bl = slice_core.load_blacklist("İzlediğiniz İçin Teşekkürler\n# x\n")
    assert bl == {"izlediğiniz için teşekkürler"}
    [s] = slice_core.filter_segments([seg("IZLEDIĞINIZ için TEŞEKKÜRLER!")], bl)
    assert s.skip_reason is None  # I vs ı differ in Turkish casefold: not the same phrase
    [s] = slice_core.filter_segments([seg("İzlediğiniz için teşekkürler.")], bl)
    assert s.skip_reason == "hallucination"


def test_merge_and_too_short() -> None:
    a = seg("merhaba dünya", 0.0, 3.0)
    b = seg("nasılsın bugün", 3.1, 6.0)  # gap 0.1: merged
    c = seg("uzak bir cümle burada", 9.0, 12.0)  # gap 3.0: separate
    d = seg("kısa", 12.5, 12.7)  # too short
    e = seg("bozuk metin burada", 13.0, 15.0)
    e.skip_reason = "hallucination"
    out = slice_core.merge_segments([a, b, c, d, e])
    assert [(s.idx, s.start, s.end, s.text, s.skip_reason) for s in out] == [
        (0, 0.0, 6.0, "merhaba dünya nasılsın bugün", None),
        (1, 9.0, 12.0, "uzak bir cümle burada", None),
        (2, 12.5, 12.7, "kısa", "too_short"),
        (3, 13.0, 15.0, "bozuk metin burada", "hallucination"),
    ]
    long1, long2 = seg("bir iki", 0.0, 7.0), seg("üç dört", 7.0, 14.0)
    assert len(slice_core.merge_segments([long1, long2])) == 2  # max_len 10 s


@pytest.mark.parametrize(
    "tgt",
    ["", "  ", "merhaba dünya", "Güzel bir gün", "- hello there", "• hello", "Translation: hi", "Here is it"],
)
def test_valid_translation_rejects(tgt: str) -> None:
    assert not slice_core.valid_translation("Merhaba dünya", tgt)


def test_valid_translation_accepts() -> None:
    assert slice_core.valid_translation("Merhaba dünya", "Hello world")


@pytest.mark.parametrize("tgt", ["There is a cat.", "Where is it?", "Somewhere is the key."])
def test_valid_translation_accepts_here_is_inside_words(tgt: str) -> None:
    assert slice_core.valid_translation("Kedi var", tgt)


@pytest.mark.parametrize(
    "tgt",
    ["Here is the translation: hi", "Translation: Hello", "here's the text", "Sure. Translation: Hello"],
)
def test_valid_translation_rejects_commentary(tgt: str) -> None:
    assert not slice_core.valid_translation("Kedi var", tgt)


def _dataset(tmp_path: Path, *, extracted: bool = False) -> Path:
    ds = tmp_path / ("ds_x" if extracted else "ds_z")
    ds.mkdir()
    wav = b"RIFF" + b"\x01" * 200
    sha = hashlib.sha256(wav).hexdigest()
    entry = {
        "name": "source_16k_mono",
        "rel_path": "inputs/source_16k_mono",
        "bytes": len(wav),
        "sha256": sha,
    }
    (ds / "request.json").write_text(json.dumps({"job_id": "j", "inputs": [entry]}))
    (ds / "input-manifest.json").write_text(json.dumps({"entries": [entry]}))
    if extracted:
        (ds / "inputs").mkdir()
        (ds / "inputs" / "source_16k_mono").write_bytes(wav)
    else:
        with zipfile.ZipFile(ds / "input.zip", "w", zipfile.ZIP_STORED) as z:
            z.writestr("inputs/source_16k_mono", wav)
    return ds


@pytest.mark.parametrize("extracted", [False, True])
def test_verify_inputs_ok(tmp_path: Path, extracted: bool) -> None:
    ds = _dataset(tmp_path, extracted=extracted)
    request, wav = slice_core.verify_inputs(ds, tmp_path / "work")
    assert request["job_id"] == "j"
    assert wav.read_bytes().startswith(b"RIFF")


@pytest.mark.parametrize("extracted", [False, True])
def test_verify_inputs_detects_tamper(tmp_path: Path, extracted: bool) -> None:
    ds = _dataset(tmp_path, extracted=extracted)
    target = ds / "inputs" / "source_16k_mono" if extracted else ds / "input.zip"
    raw = target.read_bytes()
    target.write_bytes(raw.replace(b"\x01" * 50, b"\x02" * 50))
    with pytest.raises(ValueError, match="Input verification failed"):
        slice_core.verify_inputs(ds, tmp_path / "work")


def _kaggle_layout(tmp_path: Path) -> Path:
    """What Kaggle really mounts (first real run, 2026-12-22): it unpacks an uploaded `input.zip` into a
    folder named after the archive and keeps no zip, so the audio is at input/inputs/source_16k_mono."""
    ds = _dataset(tmp_path)
    with zipfile.ZipFile(ds / "input.zip") as z:
        z.extractall(ds / "input")
    (ds / "input.zip").unlink()
    return ds


def test_verify_inputs_accepts_zip_unpacked_into_folder_named_after_it(tmp_path: Path) -> None:
    ds = _kaggle_layout(tmp_path)
    request, wav = slice_core.verify_inputs(ds, tmp_path / "work")
    assert request["job_id"] == "j"
    assert wav.read_bytes().startswith(b"RIFF")


def test_verify_inputs_detects_tamper_in_unpacked_folder(tmp_path: Path) -> None:
    ds = _kaggle_layout(tmp_path)
    target = ds / "input" / "inputs" / "source_16k_mono"
    target.write_bytes(target.read_bytes().replace(b"\x01" * 50, b"\x02" * 50))
    with pytest.raises(ValueError, match="Input verification failed"):
        slice_core.verify_inputs(ds, tmp_path / "work")


def test_dataset_layout_lists_safe_names_and_sizes_only(tmp_path: Path) -> None:
    ds = _kaggle_layout(tmp_path)
    (ds / "input" / "Bu cümle asla loglanmamalı.txt").write_bytes(b"x")
    deep = ds / "a" / "b" / "c" / "d"
    deep.mkdir(parents=True)
    (deep / "too_deep.bin").write_bytes(b"x")
    lines = slice_core.dataset_layout(ds)
    assert "request.json (" in " ".join(lines)
    assert "input/" in lines
    assert any(line.startswith("input/inputs/source_16k_mono (") for line in lines)
    assert any(line.startswith("input/<name> (") for line in lines)  # an unexpected name is masked
    assert not any("cümle" in line or "too_deep" in line for line in lines)
    for i in range(60):
        (ds / f"extra_{i:02d}").write_bytes(b"")
    assert len(slice_core.dataset_layout(ds)) <= 41  # capped, with a final "... more" line


@pytest.mark.parametrize("rel", ["../x", "other/x", "inputs/../x", "/abs/x"])
def test_verify_inputs_rejects_escaping_rel_path(tmp_path: Path, rel: str) -> None:
    ds = _dataset(tmp_path)
    manifest = json.loads((ds / "input-manifest.json").read_text())
    manifest["entries"][0]["rel_path"] = rel
    (ds / "input-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Input verification failed"):
        slice_core.verify_inputs(ds, tmp_path / "work")


@pytest.mark.parametrize("which", ["request.json", "input-manifest.json"])
@pytest.mark.parametrize("raw", [b"{not json", b"\xff\xfe\x00", b"[]", b'"x"'])
def test_verify_inputs_malformed_files_give_fixed_message(tmp_path: Path, which: str, raw: bytes) -> None:
    ds = _dataset(tmp_path)
    (ds / which).write_bytes(raw)
    with pytest.raises(ValueError, match="^Input verification failed: the uploaded dataset"):
        slice_core.verify_inputs(ds, tmp_path / "work")


def test_write_result_imports_cleanly(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    out = make_slice_result(bdir, tmp_path / "result.zip")
    with zipfile.ZipFile(out) as zf:
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
        assert not any(i.filename.endswith("/") for i in zf.infolist())
    staged = validate_and_stage(settings, bdir, out, tmp_path / "stage")
    kinds = sorted(o.kind for o in staged.outputs)
    assert kinds == ["report", "transcript", "translations"] + ["tts_segment"] * 3
    names = {o.name for o in staged.outputs}
    assert {"transcription", "translations", "report", "tts_000000", "tts_000001", "tts_000002"} == names
    wav = next(o for o in staged.outputs if o.name == "tts_000001")
    assert wav.path.name == "segment_000001.wav"


def test_make_slice_result_custom(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    out = make_slice_result(bdir, tmp_path / "r.zip", segments=[(0.0, 1.0, "a b", "c d")], tts_dur=0.5)
    staged = validate_and_stage(settings, bdir, out, tmp_path / "stage")
    assert sum(o.kind == "tts_segment" for o in staged.outputs) == 1


def test_report_has_no_text(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    bdir, _ = make_batch(db, settings, tmp_path)
    out = make_slice_result(
        bdir, tmp_path / "r.zip", segments=[(0.0, 2.0, SECRET_SENTENCES[0], SECRET_SENTENCES[1])]
    )
    with zipfile.ZipFile(out) as zf:
        report = zf.read("outputs/report.json").decode()
        trans = zf.read("outputs/transcription.json").decode()
        tl = zf.read("outputs/translations.json").decode()
    for sentence in SECRET_SENTENCES:
        assert sentence not in report
    assert json.loads(trans)["segments"][0]["text"] == SECRET_SENTENCES[0]
    assert SECRET_SENTENCES[1] in tl
