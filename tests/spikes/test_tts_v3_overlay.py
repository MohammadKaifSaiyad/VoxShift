"""Model-free checks; upstream code is executed only as selected AST methods."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unicodedata import normalize


ROOT = Path(__file__).resolve().parents[2]
SPIKE = ROOT / "scripts/spikes/tts_qualification"
SOURCES = SPIKE / "upstream/chatterbox"
METHODS = {"__init__", "check_vocabset_sot_eot", "preprocess_text", "text_to_tokens", "encode", "decode"}


def load_helper():
    spec = importlib.util.spec_from_file_location("v3_overlay", SPIKE / "v3_overlay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_class(source, name, methods, namespace):
    tree = ast.parse(source)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    if len(classes) != 1:
        raise AssertionError("Expected one pinned class")
    node = classes[0]
    node.body = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name in methods]
    if {item.name for item in node.body} != methods:
        raise AssertionError("Unexpected method set")
    module = ast.Module(body=[node], type_ignores=[])
    if any(isinstance(item, (ast.Import, ast.ImportFrom)) for item in ast.walk(module)):
        raise AssertionError("Extracted methods must not import dependencies")
    exec(compile(ast.fix_missing_locations(module), "<selected-pinned-methods>", "exec"), namespace)
    return namespace[name]


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def unsqueeze(self, dim):
        return (dim, self.values)


def tokenizer_class(source, events):
    class FakeTokenizer:
        @classmethod
        def from_file(cls, path):
            events.append(("vocab", str(path)))
            return cls()

        def get_vocab(self):
            return {"[START]": 1, "[STOP]": 2}

        def encode(self, text):
            events.append(("encode", text))
            return SimpleNamespace(ids=[1, 7, 2])

    def fake_hub_download(**kwargs):
        events.append(("hub_download", kwargs))
        raise RuntimeError("Network disabled by this test")

    def optional_processor(*args, **kwargs):
        events.append(("optional_processor",))
        raise AssertionError("Unsupported optional processor reached")

    namespace = {
        "Path": Path, "Tokenizer": FakeTokenizer, "normalize": normalize,
        "SOT": "[START]", "EOT": "[STOP]", "UNK": "[UNK]", "SPACE": "[SPACE]",
        "REPO_ID": "ResembleAI/chatterbox", "hf_hub_download": fake_hub_download,
        "logger": SimpleNamespace(warning=lambda *args: None), "json": json,
        "torch": SimpleNamespace(IntTensor=FakeTensor, Tensor=FakeTensor),
        "hiragana_normalize": optional_processor, "add_hebrew_diacritics": optional_processor,
        "korean_normalize": optional_processor, "add_russian_stress": optional_processor,
    }
    chinese = extract_class(source, "ChineseCangjieConverter", {"__init__", "_load_cangjie_mapping"}, namespace)
    # Segmenter dependency is not imported: only record that upstream requests it.
    chinese._init_segmenter = lambda self: events.append(("segmenter_init",))
    return extract_class(source, "MTLTokenizer", METHODS, namespace)


class V3OverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helper = load_helper()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = self.root / "source"
        shutil.copytree(SOURCES, self.sources)
        self.output = self.root / "overlay"
        self.vocab = self.root / "vocab.json"
        self.vocab.write_text("{}", encoding="utf-8")
        self.original = (self.sources / "tokenizer.py.txt").read_text(encoding="utf-8")

    def build(self):
        path = self.helper.prepare_overlay(self.sources, self.output)
        return path.read_text(encoding="utf-8")

    def test_pinned_sources_match_existing_independent_manifest(self):
        earlier = json.loads((ROOT / "scripts/spikes/kaggle_eager_trial/source-manifest.json").read_text())
        for name, key in [("tokenizer.py.txt", "models/tokenizers/tokenizer.py"), ("mtl_tts.py.txt", "mtl_tts.py")]:
            self.assertEqual(hashlib.sha256((self.sources / name).read_bytes()).hexdigest(), earlier[key])

    def test_original_constructor_reaches_hidden_network_and_segmenter(self):
        events = []
        tokenizer_class(self.original, events)(str(self.vocab))
        self.assertEqual([event[0] for event in events], ["vocab", "hub_download", "segmenter_init"])
        self.assertEqual(events[1][1]["filename"], "Cangjie5_TC.json")

    def test_overlay_constructor_has_no_chinese_or_network_initialization(self):
        events = []
        cls = tokenizer_class(self.build(), events)
        cls(str(self.vocab))
        self.assertEqual(events, [("vocab", str(self.vocab))])

    def test_tr_en_preprocessing_and_tokenizer_input_match_original(self):
        original_events, overlay_events = [], []
        original = tokenizer_class(self.original, original_events)(str(self.vocab))
        overlay = tokenizer_class(self.build(), overlay_events)(str(self.vocab))
        for text in ["İSTANBUL I ı Şeker", "English CAFÉ 123!", "A\u0301\tB\nC"]:
            for lang in ("tr", "en"):
                for lowercase in (False, True):
                    for nfkd in (False, True):
                        with self.subTest(language=lang, lowercase=lowercase, nfkd=nfkd):
                            args = dict(language_id=lang, lowercase=lowercase, nfkd_normalize=nfkd)
                            self.assertEqual(overlay.preprocess_text(text, **args), original.preprocess_text(text, **args))
                            for method in ("encode", "text_to_tokens"):
                                original_events.clear()
                                overlay_events.clear()
                                self.assertEqual(getattr(overlay, method)(text, **args), getattr(original, method)(text, **args))
                                self.assertEqual(overlay_events, original_events)
        # Preserve upstream's generic lower/NFKD behavior; this is not a Turkish casing fix.
        self.assertEqual(overlay.preprocess_text("İI", language_id="tr"), "i\u0307i")

    def test_unknown_or_missing_language_fails_before_any_processor(self):
        events = []
        obj = tokenizer_class(self.build(), events)(str(self.vocab))
        for language in (None, "", "TR", "EN", "zh", "ja", "he", "ko", "ru", "de", "tr-TR", 1, ["tr"]):
            for method in ("preprocess_text", "encode", "text_to_tokens"):
                with self.subTest(language=language, method=method):
                    events.clear()
                    with self.assertRaisesRegex(ValueError, "explicit.*tr.*en"):
                        getattr(obj, method)("text", language_id=language)
                    self.assertEqual(events, [])

    def test_language_guard_precedes_delegation(self):
        events = []
        obj = tokenizer_class(self.build(), events)(str(self.vocab))
        def fail(*args, **kwargs):
            self.fail("Delegation happened before language validation")
        obj.preprocess_text = fail
        with self.assertRaises(ValueError):
            obj.encode("text", language_id=None)
        obj.encode = fail
        with self.assertRaises(ValueError):
            obj.text_to_tokens("text", language_id=None)

    def test_missing_relative_or_directory_vocab_is_rejected_before_loading(self):
        events = []
        cls = tokenizer_class(self.build(), events)
        for path in (self.root / "missing.json", "repo/vocab.json", self.root, None):
            with self.subTest(path=str(path)):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    cls(path)
                self.assertEqual(events, [])

    def test_modified_source_or_notice_rejected_even_with_rehashed_manifest(self):
        for filename in ("tokenizer.py.txt", "mtl_tts.py.txt", "LICENSE"):
            with self.subTest(filename=filename):
                data = (self.sources / filename).read_bytes()
                try:
                    (self.sources / filename).write_bytes(data + b"\n")
                    with self.assertRaisesRegex(ValueError, "hash|manifest"):
                        self.helper.prepare_overlay(self.sources, self.output)
                    manifest = json.loads((self.sources / "manifest.json").read_text())
                    manifest["files"][filename]["sha256"] = hashlib.sha256(data + b"\n").hexdigest()
                    (self.sources / "manifest.json").write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, "manifest"):
                        self.helper.prepare_overlay(self.sources, self.output)
                finally:
                    (self.sources / filename).write_bytes(data)
                    shutil.copyfile(SOURCES / "manifest.json", self.sources / "manifest.json")
                self.assertFalse(self.output.exists())

    def test_source_set_must_be_exact(self):
        (self.sources / "extra.py").write_text("")
        with self.assertRaisesRegex(ValueError, "source set"):
            self.helper.prepare_overlay(self.sources, self.output)
        (self.sources / "extra.py").unlink()
        (self.sources / "mtl_tts.py.txt").unlink()
        with self.assertRaisesRegex(ValueError, "source set"):
            self.helper.prepare_overlay(self.sources, self.output)
        self.assertFalse(self.output.exists())

    def test_symlink_source_is_rejected(self):
        link = self.root / "linked-source"
        link.symlink_to(self.sources, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.helper.prepare_overlay(link, self.output)
        (self.sources / "tokenizer.py.txt").unlink()
        (self.sources / "tokenizer.py.txt").symlink_to(SOURCES / "tokenizer.py.txt")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.helper.prepare_overlay(self.sources, self.output)

    def test_existing_output_or_source_destination_is_rejected_without_changes(self):
        before = {p.name: p.read_bytes() for p in self.sources.iterdir()}
        with self.assertRaises((FileExistsError, ValueError)):
            self.helper.prepare_overlay(self.sources, self.sources)
        with self.assertRaises(ValueError):
            self.helper.prepare_overlay(self.sources, self.sources / "overlay")
        self.build()
        output_before = {str(p.relative_to(self.output)): p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        with self.assertRaises(FileExistsError):
            self.helper.prepare_overlay(self.sources, self.output)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.sources.iterdir()})
        self.assertEqual(output_before, {str(p.relative_to(self.output)): p.read_bytes() for p in self.output.rglob("*") if p.is_file()})

    def test_already_patched_source_rejected(self):
        patched = self.build()
        (self.sources / "tokenizer.py.txt").write_text(patched)
        with self.assertRaisesRegex(ValueError, "hash"):
            self.helper.prepare_overlay(self.sources, self.root / "second-overlay")

    def test_output_receipt_notice_and_syntax(self):
        text = self.build()
        ast.parse(text)
        receipt = json.loads((self.output / "V3_OVERLAY.json").read_text())
        self.assertEqual(receipt["revision"], "5de7a54aa4e5e2baadb0182dde554908b48b85c2")
        self.assertEqual(receipt["tokenizer_sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(receipt["languages"], ["tr", "en"])
        self.assertEqual(receipt["qualified_runtime"], False)
        self.assertEqual((self.output / "LICENSE").read_bytes(), (self.sources / "LICENSE").read_bytes())
        cls = next(node for node in ast.parse(text).body if isinstance(node, ast.ClassDef) and node.name == "MTLTokenizer")
        names = {node.id for node in ast.walk(cls) if isinstance(node, ast.Name)}
        self.assertTrue(names.isdisjoint({"ChineseCangjieConverter", "hiragana_normalize", "add_hebrew_diacritics", "korean_normalize", "add_russian_stress"}))

    def test_pinned_v3_loader_uses_explicit_selector_and_s3gen_pt(self):
        tree = ast.parse((self.sources / "mtl_tts.py.txt").read_text())
        assignments = {node.targets[0].id: node.value for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        aliases = ast.literal_eval(assignments["MULTILINGUAL_T3_MODELS"])
        self.assertEqual(aliases["v3"], "t3_mtl23ls_v3.safetensors")
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ChatterboxMultilingualTTS")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "from_local")
        strings = {node.value for node in ast.walk(method) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        self.assertIn("s3gen.pt", strings)
        self.assertNotIn("s3gen_v3.pt", strings)
        self.assertNotIn("s3gen_v3.safetensors", strings)


if __name__ == "__main__":
    unittest.main()
